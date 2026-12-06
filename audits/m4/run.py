"""Execute the same research graph used by cpai research and record bounded comparisons."""

import json
import os
import platform
import resource
import signal
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import file_digest
from pathlib import Path
from time import monotonic

from cpai.agent import assets, generation
from cpai.agent.generation import LocalGenerator, MockGenerator
from cpai.agent.harness import TIME_CAP, run_agent
from cpai.agent.research import SCOPED_GENERATION, SCOPED_MANIFEST, local_disclosure_search
from cpai.agent.routing import plan_research
from cpai.agent.verification import eligible_quotes
from cpai.budget import BudgetLedger
from cpai.data.models import DataError, digest
from cpai.retrieval import postgres
from cpai.retrieval.search import RRF_CONSTANT, normalize_query
from cpai.sec.acquire import Cache
from cpai.sec.corpus import SecStore

from .dataset import Dataset
from .grade import grade, quote_span
from .prepare import DEV, ROOT, write_once
from .source import Sources, matches

SERVING = "38c65082c0e50a30a8a631902b8157b7c2d54e6e856729aa77a0c723688f7680"
CORPUS = "c672d5276428e63a7fb0b3189a414773f42ebd00ff246fd217b3681e6e636150"
CONFIG = {
    "seed": 42,
    "temperature": 0,
    "llama_threads": 4,
    "concurrency": 1,
    "retries": 0,
    "candidate_depth_per_lane": 100,
    "rrf_constant": RRF_CONSTANT,
    "context_chunks_per_filing": 10,
    "reranker": None,
    "retrieval_profile": "scoped-fixed",
    "rank_tie_order": "RRF then lane ranks then chunk ID",
    "case_seconds": TIME_CAP,
    "input_reservation_cap": generation.INPUT_CAP,
    "output_reservation_cap": generation.OUTPUT_CAP,
}


def source_hash():
    paths = sorted(Path("src/cpai").rglob("*.py")) + sorted(Path("audits/m4").glob("*.py"))
    paths += [Path("uv.lock"), Path("migrations/010_cpai_scoped_retrieval.sql")]
    return digest(
        b"".join(path.as_posix().encode() + b"\0" + path.read_bytes() + b"\0" for path in paths)
    )


def fingerprint():
    return {
        "code_sha256": source_hash(),
        "weights_sha256": assets.MODEL_SHA256,
        "runtime_archive_sha256": assets.ARCHIVE_SHA256,
        "local_model_revision": assets.REVISION,
        "prompt_sha256": digest((generation.SYSTEM + "\n" + generation.GRAMMAR).encode()),
        "corpus": CORPUS,
        "active_generation": SERVING,
        "retrieval_generation": SCOPED_GENERATION,
        "retrieval_manifest": SCOPED_MANIFEST,
        "configuration": CONFIG,
    }


def alarm(_signal, _frame):
    raise TimeoutError


@dataclass
class SearchLog:
    search: object
    cache: dict
    rows: list
    calls: Counter

    def __call__(self, text, filing, cutoff):
        key = (text, filing.accession, cutoff)
        if key in self.cache:
            self.calls["cache_hits"] += 1
        else:
            result = self.search(text, filing, cutoff)
            if any(row["generation"] != SCOPED_GENERATION for row in result):
                raise RuntimeError("unexpected retrieval generation")
            self.calls["database_searches"] += 1
            self.cache[key] = result
        result = self.cache[key]
        self.rows.extend(result)
        return result


def evaluate(case, sources, search, mode, generator):
    started = monotonic()
    run = None
    invalid = False
    try:
        normalize_query(case.question)
    except DataError:
        invalid = True
    error = None
    if not invalid:
        signal.setitimer(signal.ITIMER_REAL, TIME_CAP)
        try:
            run = run_agent(
                case.question,
                sources.store,
                sources.snapshot,
                search,
                generator,
                mode="local" if mode == "agent-local" else "mock",
                retrieval_profile="scoped-fixed",
                as_of=case.as_of,
                availability=case.availability,
                vintage=case.vintage,
            )
        except (ValueError, OSError, TimeoutError) as exc:
            error = (
                "deadline_exceeded" if isinstance(exc, TimeoutError) else "execution_unavailable"
            )
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
    elapsed = (monotonic() - started) * 1000
    rows = search.rows if isinstance(search, SearchLog) else []
    row = grade(case, run, rows, sources, invalid=invalid)
    if run and run.result and rows:
        plan = plan_research(
            case.question,
            sources.snapshot.acquisition,
            as_of=case.as_of,
            availability=case.availability,
            vintage=case.vintage,
        )
        candidates = eligible_quotes(plan, sources.snapshot, run.result)
        row["candidate_groups"] = [
            sum(
                any(matches(g, (quote_span(x.claim),)) for x in candidates) for g in case.narrative
            ),
            len(case.narrative),
        ]
        row["candidate_inventory"] = [
            {
                "accession": c.claim.citation.accession,
                "item": c.claim.citation.item,
                "block_id": c.claim.citation.block_id,
                "start": c.claim.citation.start,
                "end": c.claim.citation.end,
            }
            for c in candidates
        ]
    return {**row, "mode": mode, "elapsed_ms": elapsed, "error": error}


def retrieval(case, sources, search):
    if case.expected != "answer":
        return None
    started = monotonic()
    signal.setitimer(signal.ITIMER_REAL, TIME_CAP)
    try:
        plan = plan_research(
            case.question,
            sources.snapshot.acquisition,
            as_of=case.as_of,
            availability=case.availability,
            vintage=case.vintage,
        )
        cutoff = min(case.as_of, sources.snapshot.acquisition.coverage_through)
        for filing in plan.filings:
            if sources.eligible(case, filing.accession):
                search(plan.disclosure or case.question, filing, cutoff)
        status = "evidence_only" if search.rows else "no_evidence"
    except (ValueError, OSError, TimeoutError):
        status = "failed"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    row = grade(case, None, search.rows, sources)
    return {
        **row,
        "mode": "retrieval-only",
        "status": status,
        "elapsed_ms": (monotonic() - started) * 1000,
        "ranking": [(r["accession"], r["chunk_id"], r["rrf_score"]) for r in search.rows],
    }


def measure(out, dataset_path=DEV, scope=None, *, comparisons=True):
    start = monotonic()
    started = datetime.now(UTC)
    pinned = fingerprint()
    signal.signal(signal.SIGALRM, alarm)
    body = dataset_path.read_bytes()
    dataset = Dataset.model_validate_json(body)
    store = SecStore(Cache())
    snapshot = store.active()
    if dataset.corpus != snapshot.id or snapshot.id != CORPUS:
        raise ValueError("wrong cpai corpus")
    active = postgres.active() if scope else None
    if active and (active.id != SERVING or active.corpus != CORPUS):
        raise RuntimeError("unexpected serving generation")
    sources = Sources(store, snapshot)
    local = LocalGenerator(scope) if scope else None
    before = BudgetLedger(Path(".local/cpai-m3/budget")).snapshot() if scope else None
    search = local_disclosure_search(store, snapshot, "scoped-fixed") if scope else None
    mock = MockGenerator()
    calls = Counter()
    run_order = (
        sorted(dataset.cases, key=lambda c: not bool(c.narrative)) if local else dataset.cases
    )
    empty = lambda *_: ()  # noqa: E731
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (out / "cases.jsonl").open("x", buffering=1) as result:
        for i, case in enumerate(run_order, 1):
            cached = {}
            if local:
                row = evaluate(
                    case, sources, SearchLog(search, cached, [], calls), "agent-local", local
                )
                result.write(json.dumps(row, sort_keys=True) + "\n")
                if comparisons:
                    row = evaluate(
                        case, sources, SearchLog(search, cached, [], calls), "agent-mock", mock
                    )
                    result.write(json.dumps(row, sort_keys=True) + "\n")
                    retrieved = retrieval(case, sources, SearchLog(search, cached, [], calls))
                    if retrieved:
                        result.write(json.dumps(retrieved, sort_keys=True) + "\n")
            if comparisons:
                row = evaluate(case, sources, empty, "structured-only", mock)
                result.write(json.dumps(row, sort_keys=True) + "\n")
            if i % 10 == 0:
                print(f"cpai M4: recorded {i}/{len(run_order)} cases", flush=True)
    if store.active().id != CORPUS or (active and postgres.active() != active):
        raise RuntimeError("benchmark changed an active pointer")
    if fingerprint() != pinned:
        raise RuntimeError("benchmark software changed during measurement")
    ledger = BudgetLedger(Path(".local/cpai-m3/budget")).snapshot() if scope else None
    with (out / "cases.jsonl").open("rb") as stream:
        rows_digest = file_digest(stream, "sha256").hexdigest()
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    meta = {
        **pinned,
        "dataset_sha256": digest(body),
        "split": dataset.split,
        "cases": len(dataset.cases),
        "results_sha256": rows_digest,
        "comparisons": comparisons,
        "started_at": started.isoformat(),
        "seconds": monotonic() - start,
        "local_runtime": bool(scope),
        "python": platform.python_version(),
        "platform": platform.system(),
        "architecture": platform.machine(),
        "hardware": (
            "Apple M5, 16 GB unified memory"
            if platform.system() == "Darwin" and platform.machine() == "arm64"
            else None
        ),
        "bge_profile": active.profile if active else None,
        "cash_usd": 0,
        "credits_usd": 0,
        "search_cache": dict(calls),
        "rss_bytes": {"worker": max_rss, "child": children}
        if sys.platform == "darwin"
        else {"worker": max_rss * 1024, "child": children * 1024},
        "generation_ledger_state_deltas": {
            k: n - before.attempts.get(k, 0) for k, n in ledger.attempts.items()
        }
        if ledger
        else {},
        "actual_generation_token_counts": None,
        "mode_latency_notes": (
            "Serial. Complete agent uses real retrieval, mock and retrieval "
            "comparisons can reuse the same per-case searches."
        ),
    }
    write_once(out / "run.json", (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode())


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:] != ["offline"]:
        raise SystemExit("Use python -m audits.m4.run offline for the structured-only run")
    measure(ROOT / "offline")
