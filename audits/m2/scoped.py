"""Compare broad and partitioned candidates on the frozen development split."""

import json
import re
import resource
import sys
import time
from itertools import zip_longest

from cpai.retrieval import postgres as db
from cpai.retrieval.lexical import lexical_query
from cpai.retrieval.model import BgeEncoder
from cpai.retrieval.reranker import MiniLM
from cpai.retrieval.search import RERANK_DEPTH, normalize_query
from cpai.retrieval.store import ChunkStore
from cpai.sec.acquire import Cache
from cpai.sec.corpus import SecStore

from .benchmark import EVAL, FIXED_MANIFEST, SERVING, read_dataset
from .recovery import body_lookup, fuse, query_sql, read_only, summary
from .recovery_metrics import KS, METRICS_VERSION, Projection, exclusions

DEV = "c34136b8f0ee66b44f6a5ccd68fcfeab675dc645d75f8607106eec5c3f6e6495"
FIXED = "0d5ff7dc37c184055a94f5836e9846dcdb524fffba04d733445102dd753e3fe0"
DEPTH = 100
# Scope is read from the question and its preexisting filters. Dates are the
# explicitly requested IBM quarter ends, resolved below against filing metadata.
BRANCHES = {
    "d05": ({"fy": 2023}, {"fy": 2025}),
    "d06": ({"end": "2023-09-30"}, {"end": "2025-06-30"}),
    "d07": ({"ticker": "ORCL"}, {"ticker": "NVDA"}),
    "d08": ({"ticker": "AMD"}, {"ticker": "INTC"}),
}


def interleave(lanes):
    return [key for row in zip_longest(*lanes) for key in row if key is not None][:DEPTH]


def scoped_filters(case, filings, tickers, coverage):
    for branch in BRANCHES.get(case.id, ()):
        scope = case.filters.model_dump()
        scope.update({key: value for key, value in branch.items() if key != "end"})
        if "end" in branch:
            candidate = db.Filters.model_validate(scope)
            matching = [
                filing.accession
                for filing in filings
                if filing.reported.end.isoformat() == branch["end"]
                and not exclusions(filing, tickers[filing.cik], candidate, coverage)
            ]
            if len(matching) != 1:
                raise ValueError("requested filing date failed to resolve uniquely")
            scope["accession"] = matching[0]
        yield case.model_copy(update={"filters": db.Filters.model_validate(scope)})


def lanes(case, vector, inputs, gold, coverage):
    raw = read_only(query_sql(FIXED, vector, vector, case, inputs, gold, coverage))
    results = raw["ranks"] or {}
    ranks = {
        label: [key for key, pos in results.get(label, ()) if pos <= DEPTH]
        for label in ("dense", "focus")
    }
    ranks["hybrid"] = fuse(ranks["dense"], ranks["focus"])[:DEPTH]
    return (
        ranks,
        {
            label: {key: pos for key, pos in results.get(label, ()) if key in gold}
            for label in ("dense", "focus")
        },
        raw["eligible_chunks"],
    )


def rerank_pools(scorer, text, pools):
    cap = RERANK_DEPTH // len(pools)
    heads = [pool[:cap] for pool in pools]
    keys = [key for head in heads for key in head]
    bodies = body_lookup(FIXED, keys)
    scores = dict(zip(keys, scorer.score(text, [bodies[key] for key in keys]), strict=True))
    return interleave(
        [
            sorted(head, key=lambda key: -scores[key]) + pool[cap:]
            for head, pool in zip(heads, pools, strict=True)
        ]
    )


def run(run_id):
    started = time.perf_counter()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,31}", run_id):
        raise ValueError("invalid run ID")
    data, dataset_digest = read_dataset("dev")
    if dataset_digest != DEV:
        raise ValueError("scope plan is tied to the original source-verified dev split")
    output = EVAL / "dev" / run_id
    output.mkdir(mode=0o700, exist_ok=False)
    snapshot = SecStore(Cache()).active()
    encoder = BgeEncoder()
    scorer = MiniLM()
    serving = db.active()
    if (serving.id, serving.corpus, serving.profile) != (SERVING, data.corpus, encoder.profile):
        raise ValueError("serving corpus or encoder mismatch")
    fixed = read_only(f"""SELECT to_jsonb(g) FROM cpai.retrieval_generation g
        WHERE sealed AND id = {db._key(FIXED)};""")
    store = ChunkStore()
    manifest = store.manifest(FIXED_MANIFEST)
    if (
        snapshot.id != data.corpus
        or fixed["corpus"] != data.corpus
        or fixed["manifest"] != manifest.id
        or fixed["profile"] != encoder.profile
        or manifest.tokenizer != encoder.tokenizer.fingerprint
    ):
        raise ValueError("sealed experiment inputs disagree")

    coverage = snapshot.acquisition.coverage_through
    filings = snapshot.acquisition.filings
    tickers = {issuer.cik: issuer.ticker for issuer in snapshot.acquisition.issuers}
    documents = {ref.accession: ref for ref in manifest.documents}
    cached = {}
    rows = []
    with (output / "rankings.jsonl").open("x") as log:
        for case in data.cases:
            case_start = time.perf_counter()
            if not case.groups:
                continue
            eligible = {
                f.accession
                for f in filings
                if not exclusions(f, tickers[f.cik], case.filters, coverage)
            }
            accessions = {
                a.accession
                for group in case.groups
                for a in (*group.supporting, *(a for alt in group.equivalents for a in alt))
            }
            for accession in accessions - cached.keys():
                cached[accession] = store.load(documents[accession]).chunks
            projection = Projection(case, [c for a in accessions for c in cached[a]], eligible)
            gold = set(projection.fragments)
            text = normalize_query(case.text)
            vector = encoder.encode([text], is_query=True)[0]
            inputs = {"focus": lexical_query(text, "focus")}
            broad_start = time.perf_counter()
            broad, broad_gold, broad_count = lanes(case, vector, inputs, gold, coverage)
            broad_ms = (time.perf_counter() - broad_start) * 1000
            broad["minilm"] = rerank_pools(scorer, text, [broad["hybrid"]])
            branch_results = []
            scoped_start = time.perf_counter()
            used = set()
            for child in scoped_filters(case, filings, tickers, coverage):
                accessions = {
                    f.accession
                    for f in filings
                    if not exclusions(f, tickers[f.cik], child.filters, coverage)
                }
                if not accessions or not accessions <= eligible or accessions & used:
                    raise ValueError("scoped filings must be disjoint subsets of broad scope")
                used.update(accessions)
                branch_results.append(lanes(child, vector, inputs, gold, coverage))
            scoped_ms = (time.perf_counter() - scoped_start) * 1000
            scoped = dict(broad)
            if branch_results:
                scoped = {
                    label: interleave([ranks[label] for ranks, _, _ in branch_results])
                    for label in ("dense", "focus", "hybrid")
                }
                scoped["minilm"] = rerank_pools(
                    scorer, text, [ranks["hybrid"] for ranks, _, _ in branch_results]
                )
            rankings = {
                f"{path}_{label}": ids
                for path, variants in (("broad", broad), ("scoped", scoped))
                for label, ids in variants.items()
            }
            row = {
                "case": case.id,
                "strategy": "fixed",
                "partitioned": bool(branch_results),
                "broad_chunks": broad_count,
                "scoped_chunks": [n for _, _, n in branch_results],
                "broad_candidate_ms": broad_ms,
                "scoped_candidate_ms": scoped_ms,
                "elapsed_ms": (time.perf_counter() - case_start) * 1000,
                "broad_gold_ranks": broad_gold,
                "branch_gold_ranks": [ranks for _, ranks, _ in branch_results],
                "direct_groups": {
                    key: groups for key, (_, groups) in projection.scoped.items() if groups
                },
                "rankings": rankings,
                "metrics": {
                    label: {k: projection.metrics(ids, k) for k in KS}
                    for label, ids in rankings.items()
                },
            }
            log.write(json.dumps(row, sort_keys=True) + "\n")
            log.flush()
            rows.append(row)
    report = {
        "dataset": dataset_digest,
        "review": "source-verified; independent review pending",
        "generation": FIXED,
        "encoder": encoder.profile,
        "reranker": scorer.profile,
        "metrics_version": METRICS_VERSION,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_process_rss_bytes_macos": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "cost_usd": 0,
        "all": summary(rows),
        "partitioned": summary([row for row in rows if row["partitioned"]]),
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("all", "partitioned")}))


if __name__ == "__main__":
    run(sys.argv[1])
