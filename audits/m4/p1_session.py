"""Bounded local generation trial. Uses development inputs and sealed serving assets."""

import json
import os
import re
import resource
import signal
import subprocess
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from time import monotonic, time

from cpai.agent import generation as gen
from cpai.agent.assets import QWEN_7B_REVISION, QWEN_7B_ROOT
from cpai.agent.harness import TIME_CAP, run_agent
from cpai.agent.research import local_disclosure_search
from cpai.agent.routing import plan_research
from cpai.agent.verification import eligible_quotes
from cpai.budget import Approval, Tokens
from cpai.data.models import digest
from cpai.retrieval import postgres
from cpai.retrieval.evaluation import EvidenceGroup
from cpai.sec.acquire import Cache
from cpai.sec.corpus import SecStore

from .dataset import Case, Dataset
from .grade import grade, quote_span
from .p0_session import DATASET_SHA, DEV, NARRATIVE
from .run import CORPUS, SERVING, SearchLog, alarm
from .session import PID, POSTGRES, SOCKET, disk_bytes, interrupt
from .source import Sources, matches

RUN = "cpai-p1-1"
OUT = Path(".local/cpai-p1") / RUN
WALL = 900
DISK = 256 * 1024**2
AS_OF = date(2026, 11, 30)
NEW = (
    (
        "p1-hd",
        "What responsible sourcing standards does Home Depot require from its suppliers "
        "according to its FY2024 risk factors?",
        "0000354950-25-000085",
        "59bfc1136b658850d1c4e181b8f2a485906d89095fe095586eec8ac8b9b5c043",
        202,
        267,
    ),
    (
        "p1-nvda",
        "How does NVIDIA explain the effect of export controls on its supply chain in "
        "its FY2025 risk factors?",
        "0001045810-25-000023",
        "36debca16e19c12fef7ff2a95bdcb01db7afc15c1beec704b8970a3a86a03ce7",
        0,
        72,
    ),
)
REPRESENTATIVES = {
    "comparison": ("Compare Apple and Microsoft FY2024 revenue and net income", AS_OF),
    "point-in-time": ("Compare Costco FY2023 and FY2024 net income", date(2024, 11, 1)),
}


def models(capture=None):
    return {
        "deterministic": gen.DeterministicGenerator(),
        "qwen-1.5b": gen.ProfessionalGenerator(f"{RUN}-small", capture=capture),
        "qwen-7b": gen.Qwen7BGenerator(f"{RUN}-large", capture=capture),
    }


def free_memory_percent():
    report = subprocess.check_output(["/usr/bin/memory_pressure", "-Q"], timeout=3)
    match = re.search(rb"System-wide memory free percentage: (\d+)%", report)
    return int(match[1]) if match else 0


def load_cases(sources):
    body = DEV.read_bytes()
    if digest(body) != DATASET_SHA:
        raise ValueError("development input changed")
    frozen = {case.id: case for case in Dataset.model_validate_json(body).cases}
    new = {}
    for identifier, question, accession, block, start, end in NEW:
        ref = sources.refs[accession]
        node = next(b for b in sources.store.document(ref).blocks if b.id == block)
        anchor = sources.anchor(accession, node, start, end)
        if not sources.resolve(anchor):
            raise ValueError("development evidence did not resolve")
        new[identifier] = Case(
            id=identifier,
            category="factual",
            facets=("narrative",),
            family=identifier,
            question=question,
            as_of=AS_OF,
            expected="answer",
            route="disclosure",
            narrative=(EvidenceGroup(equivalents=((anchor,),)),),
        )
    return {**frozen, **new}, new


def worker():
    signal.signal(signal.SIGALRM, alarm)
    if not SOCKET.is_socket() or postgres.active().id != SERVING:
        raise RuntimeError("expected pinned private retrieval")
    store = SecStore(Cache())
    snapshot = store.active()
    if snapshot.id != CORPUS:
        raise RuntimeError("corpus changed")
    sources = Sources(store, snapshot)
    cases, new = load_cases(sources)
    (OUT / "source-checked-dev.json").write_text(
        Dataset(split="dev", corpus=snapshot.id, cases=tuple(new.values())).model_dump_json()
    )
    primary = local_disclosure_search(store, snapshot, "scoped-fixed")
    targeted = local_disclosure_search(store, snapshot, "scoped-fixed", recovery=True)
    cache, recovery_cache, packed = {}, {}, {}
    draft = {}

    def capture(raw, stats):
        draft["raw"] = raw.decode(errors="replace")
        draft["runtime"] = stats

    with (
        (OUT / "executions.jsonl").open("x") as results,
        (OUT / "raw-drafts.jsonl").open("x") as raw_drafts,
    ):
        for arm, model in models(capture).items():
            case_ids = (*NARRATIVE, *new)
            if arm == "deterministic":
                case_ids += ("d074", "d09", *REPRESENTATIVES)
            for key in case_ids:
                draft.clear()
                memory_free = free_memory_percent() if arm != "deterministic" else None
                if arm == "qwen-7b" and memory_free < 39:
                    raise RuntimeError("insufficient memory headroom for 7B")
                case = cases.get(key)
                question, cutoff = (case.question, case.as_of) if case else REPRESENTATIVES[key]
                availability = (
                    case.availability
                    if case
                    else "acceptance_approximation"
                    if key == "point-in-time"
                    else "observed"
                )
                vintage = case.vintage if case else "original"
                rows = []
                search = SearchLog(primary, cache, rows, Counter())
                recover = SearchLog(targeted, recovery_cache, rows, Counter())
                signal.setitimer(signal.ITIMER_REAL, TIME_CAP)
                try:
                    run = run_agent(
                        question,
                        store,
                        snapshot,
                        search,
                        model,
                        mode="mock" if arm == "deterministic" else "local",
                        retrieval_profile="scoped-fixed",
                        as_of=cutoff,
                        availability=availability,
                        vintage=vintage,
                        recovery_search=recover,
                    )
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                event = next((e for e in run.trace.events if e.stage == "candidate_pack"), None)
                ids = event.evidence_ids if event else ()
                if packed.setdefault(key, ids) != ids and run.trace.status != "failed":
                    raise RuntimeError("the same case received a different evidence pack")
                candidate_rows = []
                if run.result and case and case.narrative:
                    plan = plan_research(
                        question,
                        snapshot.acquisition,
                        as_of=cutoff,
                        availability=availability,
                        vintage=vintage,
                    )
                    candidate_rows = eligible_quotes(plan, snapshot, run.result)
                candidate_groups = (
                    [
                        sum(
                            any(matches(group, (quote_span(c.claim),)) for c in candidate_rows)
                            for group in case.narrative
                        ),
                        len(case.narrative),
                    ]
                    if case and case.narrative
                    else None
                )
                result = {
                    "id": key,
                    "arm": arm,
                    "question": question,
                    "candidate_groups": candidate_groups,
                    "response": run.response(),
                    "trace": run.trace.model_dump(mode="json"),
                    "grade": grade(case, run, rows, sources) if case else None,
                    "runtime": draft.get("runtime"),
                    "memory_free_percent_before": memory_free,
                }
                results.write(json.dumps(result) + "\n")
                results.flush()
                if arm != "deterministic":
                    raw_drafts.write(
                        json.dumps(
                            {
                                "id": key,
                                "arm": arm,
                                "raw": draft.get("raw"),
                                "inputs": [c.claim.model_dump(mode="json") for c in candidate_rows],
                                "reason": run.trace.reason,
                            }
                        )
                        + "\n"
                    )
                    raw_drafts.flush()
                print(key, arm, run.trace.status, run.trace.elapsed_ms, flush=True)
    if postgres.active().id != SERVING or store.active().id != CORPUS:
        raise RuntimeError("postflight pins changed")
    (OUT / "resource.json").write_text(
        json.dumps(
            {
                "worker_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
        )
        + "\n"
    )


def session():
    grant = Path(".local/approvals/cpai-p1-1-owner.json")
    record = json.loads(grant.read_bytes())
    expires = record.pop("expires_at", 0)
    if record != {"approved": True, "run": RUN, "max_calls": 16, "cost_usd": 0} or (
        type(expires) is not int or expires < int(time()) + WALL
    ):
        raise ValueError("fresh bounded owner grant required")
    if PID.exists() or SOCKET.exists() or not Path(".local/cpai-pg/provisioned").is_file():
        raise RuntimeError("expected a stopped provisioned cluster")
    receipt = json.loads((QWEN_7B_ROOT / "acquisition.json").read_bytes())
    if receipt.get("revision") != QWEN_7B_REVISION:
        raise ValueError("expected verified 7B acquisition receipt")
    os.umask(0o077)
    OUT.mkdir(mode=0o700, parents=True)
    now, started, base = int(time()), monotonic(), disk_bytes()
    for model in tuple(models().values())[1:]:
        policy = Approval(
            scope_id=model.scope_id,
            approval_ref="cpai-p1-1-owner",
            status="approved",
            provider="llama-cpp",
            revision=model.revision,
            task="generate",
            scope_digest=model.scope_digest,
            price_id=model.price.price_id,
            effective_at=now,
            expires_at=now + WALL - TIME_CAP,
            max_per_call=Tokens(
                input=gen.SYNTHESIS_INPUT_CAP, output=gen.SYNTHESIS_OUTPUT_CAP, reasoning=0
            ),
            max_total=Tokens(
                input=8 * gen.SYNTHESIS_INPUT_CAP, output=8 * gen.SYNTHESIS_OUTPUT_CAP, reasoning=0
            ),
            max_requests=8,
            max_retries=0,
            max_concurrent=1,
            wall_seconds=TIME_CAP,
            batch_limit=0,
        )
        with (grant.parent / f"{model.scope_id}.json").open("x") as file:
            file.write(f"[{policy.model_dump_json()}]\n")
    proc, code = None, 1
    env = {
        "PATH": os.defpath,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": ".local/cpai-m2/site-packages",
        "UV_OFFLINE": "true",
        "HF_HUB_OFFLINE": "1",
        "LANGSMITH_TRACING": "false",
        "LANGCHAIN_TRACING_V2": "false",
        "LANGGRAPH_TELEMETRY_ENABLED": "false",
        "TOKENIZERS_PARALLELISM": "false",
    }
    try:
        subprocess.run([*POSTGRES, "start"], check=True, timeout=30, env=env)
        with (OUT / "session.log").open("x") as log:
            proc = subprocess.Popen(
                [sys.executable, "-m", "audits.m4.p1_session", "_worker"],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            while True:
                try:
                    code = proc.wait(timeout=4)
                    break
                except subprocess.TimeoutExpired:
                    if monotonic() - started > WALL - 35 or disk_bytes() - base > DISK:
                        raise RuntimeError("pilot reached session cap") from None
    finally:
        if proc and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        if PID.exists():
            subprocess.run([*POSTGRES, "stop"], check=True, timeout=25, env=env)
        stopped = not PID.exists() and not SOCKET.exists()
        report = dict(
            seconds=monotonic() - started,
            incremental_bytes=disk_bytes() - base,
            stopped=stopped,
            cost_usd=0,
            exit_code=code,
        )
        (OUT / "session.json").write_text(json.dumps(report) + "\n")
        print(json.dumps(report), flush=True)
    if code or not stopped:
        raise SystemExit(1)


if __name__ == "__main__":
    if sys.argv[1:] == ["_worker"]:
        worker()
    elif sys.argv[1:] == [RUN]:
        signal.signal(signal.SIGINT, interrupt)
        signal.signal(signal.SIGTERM, interrupt)
        session()
    else:
        raise SystemExit("Requires the separately approved cpai-p1-1 window.")
