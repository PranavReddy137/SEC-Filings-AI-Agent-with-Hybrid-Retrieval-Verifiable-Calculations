"""Reproduce the paired, offline retrieval benchmark on pinned PostgreSQL generations."""

import argparse
import csv
import json
import math
import platform
import re
import resource
import statistics
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from cpai.data.models import EASTERN, DataError, digest
from cpai.data.postgres import _run
from cpai.retrieval import postgres as db
from cpai.retrieval.evaluation import Dataset, judge, score
from cpai.retrieval.model import BgeEncoder
from cpai.retrieval.reranker import REVISION, MiniLM
from cpai.retrieval.search import (
    LANE_DEPTH,
    RERANK_DEPTH,
    RRF_CONSTANT,
    normalize_query,
    rank,
    rerank,
)
from cpai.retrieval.store import ChunkStore, Vectors
from cpai.sec.acquire import Cache
from cpai.sec.corpus import SecStore

from .prepare import EVAL
from .table_context import MANIFEST as SECTION_MANIFEST

FIXED_MANIFEST = "60041efafdc9dd488a1608b559333d3858914a9159ce82a0442791164ed0369e"
SERVING = "38c65082c0e50a30a8a631902b8157b7c2d54e6e856729aa77a0c723688f7680"
KS = (5, 10)
VARIANTS = ("dense", "dense-hnsw", "lexical", "hybrid", "rerank")
CONFIG = {
    "k": list(KS),
    "lane_depth": LANE_DEPTH,
    "rrf_constant": RRF_CONSTANT,
    "rerank_depth": RERANK_DEPTH,
    "concurrency": 1,
    "repeats": 2,
}


def code_fingerprint():
    inputs = (
        Path(__file__),
        Path("migrations/007_cpai_retrieval_stage.sql"),
        Path("migrations/009_cpai_retrieval_hybrid.sql"),
        *(
            Path(f"src/cpai/retrieval/{p}.py")
            for p in (
                "evaluation",
                "model",
                "postgres",
                "reranker",
                "search",
            )
        ),
    )
    return digest("".join(digest(p.read_bytes()) for p in inputs).encode())


def freeze(dev_run, section, fixed):
    dev_report = json.loads((EVAL / "dev" / dev_run / "report.json").read_bytes())
    receipt = json.loads((EVAL / "split-receipt.json").read_bytes())
    if (
        dev_report["code"] != code_fingerprint()
        or dev_report["dataset"] != receipt["dev"]["digest"]
    ):
        raise ValueError("dev comparison must match the frozen software and dataset")
    primary = {"section": section, "fixed": fixed}
    if any(
        f"{strategy}/{mode}" not in dev_report["variants"] for strategy, mode in primary.items()
    ):
        raise ValueError("primary comparisons must have been measured in dev")
    comparison = {
        "version": 1,
        "dev_run": dev_run,
        "dev_digest": dev_report["dataset"],
        "heldout_digest": receipt["heldout"]["digest"],
        "code": dev_report["code"],
        "generations": dev_report["generations"],
        "encoder_profile": dev_report["runtime"]["encoder_profile"],
        "reranker_profile": (
            dev_report["runtime"]["reranker_profile"] if "rerank" in primary.values() else None
        ),
        "configuration": CONFIG,
        "primary": primary,
    }
    with (EVAL / "holdout-comparison.json").open("x") as out:
        out.write(json.dumps(comparison, sort_keys=True, indent=2) + "\n")


def percentiles(values):
    return {
        "n": len(values),
        "p50": statistics.median(values) if values else None,
        "p95": sorted(values)[math.ceil(0.95 * len(values)) - 1] if values else None,
    }


def timed(call, *args, **kwargs):
    start = time.perf_counter()
    result = call(*args, **kwargs)
    return result, (time.perf_counter() - start) * 1000


def read_dataset(split):
    body = (EVAL / split / "cpai-source-v1.json").read_bytes()
    receipt = json.loads((EVAL / "split-receipt.json").read_bytes())[split]
    dataset = Dataset.model_validate_json(body)
    if dataset.split != split or digest(body) != receipt["digest"]:
        raise ValueError("evaluation split or digest mismatch")
    return dataset, receipt["digest"]


def prepare_generations(store, snapshot, encoder):
    serving = db.active()
    manifest = store.manifest(SECTION_MANIFEST)
    if (serving.id, serving.corpus, serving.manifest, serving.profile) != (
        SERVING,
        snapshot.id,
        manifest.id,
        encoder.profile,
    ):
        raise ValueError("accepted retrieval generation mismatch")
    fixed = store.manifest(FIXED_MANIFEST)
    if fixed.corpus != snapshot.id or fixed.tokenizer != encoder.tokenizer.fingerprint:
        raise ValueError("fixed manifest mismatch")
    generation, count = db.stage(fixed, encoder.profile, store, Vectors())
    db.seal(generation)
    if db.active() != serving:
        raise ValueError("serving generation changed while staging fixed baseline")
    # Refresh estimates for the newly expanded immutable relations without rebuilding indexes.
    if count:
        _run("cpai_migrator", "ANALYZE cpai.retrieval_embedding; ANALYZE cpai.retrieval_chunk;")
    return {
        "section": (serving, manifest),
        "fixed": (
            db.Generation(
                id=generation,
                corpus=snapshot.id,
                manifest=fixed.id,
                profile=encoder.profile,
                strategy="fixed",
                slot=serving.slot,
            ),
            fixed,
        ),
    }, count


def filters_match(hit, filters, filings, tickers, coverage):
    source = filings[hit.chunk.accession]
    available = max(source.filed_on, source.accepted_at.astimezone(EASTERN).date())
    if (
        (hit.cik, hit.ticker, hit.fy, hit.fp, hit.form, hit.report_start, hit.report_end)
        != (
            source.cik,
            tickers[source.cik],
            source.reported.fy,
            source.reported.fp,
            source.form,
            source.reported.start,
            source.reported.end,
        )
        or hit.filed_on != source.filed_on
        or hit.available_on != available
        or datetime.fromisoformat(hit.accepted_at) != source.accepted_at
    ):
        return False
    return (
        (filters.cik is None or hit.cik == filters.cik)
        and (filters.ticker is None or hit.ticker == filters.ticker)
        and (filters.fy is None or hit.fy == filters.fy)
        and (filters.fp is None or hit.fp == filters.fp)
        and (filters.form is None or hit.form == filters.form)
        and (filters.accession is None or hit.chunk.accession == filters.accession)
        and (filters.include_amendments or not hit.form.endswith("/A"))
        and (filters.as_of is None or available < min(filters.as_of, coverage))
    )


def judgments(dataset, store, manifest):
    # Exhaustive projection of frozen source anchors onto the full chunk inventory of
    # each gold accession. Returned candidates are never used to build relevance labels.
    targets = defaultdict(list)
    for case in dataset.cases:
        accessions = {
            a.accession
            for group in case.groups
            for a in (*group.supporting, *(a for e in group.equivalents for a in e))
        }
        for accession in accessions:
            targets[accession].append(case)
    results = defaultdict(dict)
    for ref in manifest.documents:
        if ref.accession not in targets:
            continue
        for chunk in store.load(ref).chunks:
            for case in targets[ref.accession]:
                gain, groups = judge(chunk, case.groups)
                if gain:
                    results[case.id][chunk.id] = gain, groups
    return results


def index_plan(generation, vector, filters):
    scope = db._json(filters.model_dump_json(exclude_none=True).encode())
    target, profile, corpus = map(db._key, (generation.id, generation.profile, generation.corpus))
    distance = f"e.value OPERATOR(public.<=>) '{db._vector(vector)}'::public.vector"
    result = _run(
        "cpai_migrator",
        f"""
        DO $$ BEGIN PERFORM public.vector_dims('[1,2,3]'::public.vector); END $$;
        SET hnsw.ef_search = '80';
        SET hnsw.iterative_scan = 'strict_order';
        EXPLAIN (FORMAT JSON)
        SELECT e.text_hash FROM cpai.retrieval_embedding e WHERE e.profile = {profile}
        AND (SELECT true FROM cpai.retrieval_chunk c WHERE c.generation = {target}
             AND c.text_hash = e.text_hash AND cpai.retrieval_scope_matches(c, {scope},
                 (SELECT coverage_through FROM cpai.corpus WHERE id = {corpus})) LIMIT 1)
            IS TRUE
        ORDER BY {distance} LIMIT {LANE_DEPTH};
        """,
    )
    return '"Index Name": "retrieval_hnsw"' in result


def rank_configurations(generation, filters, text, vector, query_ms, reranker, *, only=None):
    wanted = {only} if only else set(VARIANTS[:-1])
    if not only and reranker:
        wanted.add("rerank")
    lane_results = {}
    output = {}
    for mode in VARIANTS[:-1]:
        if mode not in wanted and not (mode == "hybrid" and "rerank" in wanted):
            continue
        uses_dense = mode != "lexical"
        trials = [
            timed(
                db.search_lanes,
                generation,
                filters,
                text=text if mode in ("lexical", "hybrid") else None,
                vector=vector if uses_dense else None,
                approximate=mode == "dense-hnsw",
            )
            for _ in range(CONFIG["repeats"])
        ]
        lanes = trials[0][0]
        if any((row.dense, row.lexical) != (lanes.dense, lanes.lexical) for row, _ in trials):
            raise ValueError(f"nondeterministic {mode} ranking")
        lane_results[mode] = lanes
        idx = {
            "dense": [row.dense_ms for row, _ in trials if row.dense_ms is not None],
            "lexical": [row.lexical_ms for row, _ in trials if row.lexical_ms is not None],
        }
        ranked, rank_ms = timed(rank, lanes, "dense" if mode == "dense-hnsw" else mode)
        times = [ms + rank_ms + (query_ms if uses_dense else 0) for _, ms in trials]
        output[mode] = ranked, times, idx, []

    if "rerank" in wanted:
        if reranker is None:
            raise ValueError("frozen comparison requires the reranker")
        fused, times, idx, _ = output["hybrid"]
        if fused:
            trials = [timed(rerank, text, fused, reranker) for _ in times]
            ranked = trials[0][0]
            expected_ids = [row.hit.chunk.id for row in ranked]
            if any([row.hit.chunk.id for row in rows] != expected_ids for rows, _ in trials):
                raise ValueError("nondeterministic reranker order")
            rerank_times = [ms for _, ms in trials]
            e2e = [ms + extra for ms, extra in zip(times, rerank_times, strict=True)]
            output["rerank"] = ranked, e2e, idx, rerank_times
        else:
            output["rerank"] = output["hybrid"]

    if only:
        return {only: output[only]}, {}

    exact = lane_results["dense"]
    lexical = lane_results["lexical"]
    hybrid = lane_results["hybrid"]
    ann = lane_results["dense-hnsw"]
    if (exact.dense, lexical.lexical) != (hybrid.dense, hybrid.lexical):
        raise ValueError("hybrid lane ordering differs from standalone lanes")
    overlap = {}
    for k in (*KS, LANE_DEPTH):
        base = {r.chunk.id for r in exact.dense[:k]}
        approximate = {r.chunk.id for r in ann.dense[:k]}
        overlap[str(k)] = len(base & approximate) / len(base) if base else None
    return output, {
        "exact_returned": len(exact.dense),
        "hnsw_returned": len(ann.dense),
        "overlap": overlap,
        "index_plan_uses_hnsw": index_plan(generation, vector, filters),
    }


def verify_sources(sec, snapshot, hits):
    """Verify each unique returned chunk against source edition, digest, span and raw locator."""
    from cpai.retrieval.store import evidence
    from cpai.sec.html import FilingHTML

    refs = {ref.accession: ref for ref in snapshot.documents}
    filings = {f.accession: f for f in snapshot.acquisition.filings}
    artifacts = {a.url: a for a in snapshot.acquisition.artifacts}
    results = {}
    for accession, chunks in hits.items():
        ref = refs[accession]
        filing = filings[accession]
        raw = sec.cache.raw(artifacts[filing.url])
        tree = FilingHTML(raw)
        wanted = {s.ordinal for c in chunks.values() for s in c.spans}
        document = sec.document(ref)
        coords = {
            (document.blocks[i].source.line, document.blocks[i].source.column) for i in wanted
        }
        nodes = {
            node.pos: node.text(skip=frozenset(("table",)), visible=True)
            for node in tree.nodes
            if node.pos in coords
        }
        for key, chunk in chunks.items():
            spans_ok = 0
            for span in chunk.spans:
                block = document.blocks[span.ordinal]
                quote = block.text[span.start : span.end]
                actual = nodes.get((block.source.line, block.source.column), "")
                spans_ok += (
                    block.id == span.block
                    and 0 <= span.start < span.end <= len(block.text)
                    and quote in chunk.text
                    and quote in actual
                )
            results[key] = (spans_ok, len(chunk.spans))
        # Exercise the actual evidence adapter when an accession first appears.
        evidence(sec, snapshot, ref, next(iter(chunks.values())))
    return results


def metrics(rows):
    scores = defaultdict(list)
    for row in rows:
        for k, values in row.get("metrics", {}).items():
            for name, value in values.items():
                if value is not None:
                    scores[f"{name}@{k}"].append(value)
    spans = [s for r in rows for s in r.get("sources", ())]
    failures = Counter(r["failure"] for r in rows if r.get("failure"))
    return {
        "cases": len(rows),
        "eligible": sum("metrics" in row for row in rows),
        "statuses": Counter(row["status"] for row in rows),
        "quality": {key: {"mean": statistics.mean(v), "n": len(v)} for key, v in scores.items()},
        "query_ms": percentiles([v for r in rows for v in r.get("query_ms", ())]),
        "dense_index_ms": percentiles(
            [v for r in rows for v in r.get("index_ms", {}).get("dense", ())]
        ),
        "lexical_index_ms": percentiles(
            [v for r in rows for v in r.get("index_ms", {}).get("lexical", ())]
        ),
        "rerank_ms": percentiles([v for r in rows for v in r.get("rerank_ms", ())]),
        "source_resolution": {
            "chunks_resolved": sum(ok == total for ok, total in spans),
            "chunks_returned": len(spans),
            "spans_resolved": sum(ok for ok, _ in spans),
            "spans_returned": sum(total for _, total in spans),
        },
        "failures": failures,
        "empty_gold_queries": sum(row.get("failure") == "empty_lane" for row in rows),
    }


def run(split, run_id, *, with_reranker, comparison=None):
    start = time.perf_counter()
    sec, store = SecStore(Cache()), ChunkStore()
    snapshot = sec.active()
    data, data_hash = read_dataset(split)
    if data.corpus != snapshot.id:
        raise ValueError("gold must reference the active corpus")
    encoder, encoder_ms = timed(BgeEncoder)
    scorer, scorer_ms = timed(MiniLM) if with_reranker else (None, None)
    generations, count = prepare_generations(store, snapshot, encoder)
    if comparison and comparison["generations"] != {
        key: generation.id for key, (generation, _) in generations.items()
    }:
        raise ValueError("held-out configuration mismatch")
    if comparison and comparison["heldout_digest"] != data_hash:
        raise ValueError("held-out dataset differs from the frozen comparison")
    if comparison and (
        comparison["encoder_profile"] != encoder.profile
        or comparison["reranker_profile"] != (scorer.profile if scorer else None)
    ):
        raise ValueError("held-out local model profile mismatch")
    filings = {f.accession: f for f in snapshot.acquisition.filings}
    tickers = {i.cik: i.ticker for i in snapshot.acquisition.issuers}
    coverage = snapshot.acquisition.coverage_through
    rows = defaultdict(list)
    hits = defaultdict(dict)
    raw = []
    ann = defaultdict(list)
    for strategy, (generation, manifest) in generations.items():
        gold = judgments(data, store, manifest)
        selected = comparison["primary"][strategy] if comparison else None
        modes = [selected] if selected else ["dense", "dense-hnsw", "lexical", "hybrid"]
        if not comparison and scorer:
            modes.append("rerank")
        for case in data.cases:
            record = {"case": case.id, "category": case.category, "expected": case.expected}
            try:
                text = normalize_query(case.text)
            except DataError as err:
                status = "unsupported" if str(err) == "retrieval_unsupported_query" else "error"
                for mode in modes:
                    rows[strategy, mode].append(dict(record, status=status))
                if case.expected != status:
                    raise
                continue
            vector, query_ms = timed(encoder.encode, [text], is_query=True)
            configs, overlap = rank_configurations(
                generation,
                case.filters,
                text,
                vector[0],
                query_ms,
                scorer,
                only=selected,
            )
            if overlap:
                ann[strategy].append(dict(overlap, case=case.id, eligible=bool(case.groups)))
            for mode in modes:
                ranking, query_times, index_times, rerank_times = configs[mode]
                if not all(
                    filters_match(r.hit, case.filters, filings, tickers, coverage) for r in ranking
                ):
                    raise ValueError("retrieval result violates source metadata or availability")
                selected_hits = ranking[: max(KS)]
                ids = [r.hit.chunk.id for r in ranking]
                if len(ids) != len(set(ids)):
                    raise ValueError("duplicate ranking unit")
                for r in selected_hits:
                    hits[r.hit.chunk.accession][r.hit.chunk.id] = r.hit.chunk
                row = dict(
                    record,
                    strategy=strategy,
                    mode=mode,
                    query_ms=query_times,
                    index_ms=index_times,
                    status="ok" if ids else "empty",
                    rerank_ms=rerank_times,
                    ranks=[
                        {
                            "id": r.hit.chunk.id,
                            "dense": r.dense_rank,
                            "lexical": r.lexical_rank,
                            "distance": r.distance,
                            "fts": r.lexical_score,
                            "rrf": r.rrf_score,
                            "rerank": r.rerank_score,
                        }
                        for r in ranking
                    ],
                )
                if case.groups:
                    row["metrics"] = {
                        k: score(ids, gold[case.id], len(case.groups), k=k) for k in KS
                    }
                    row["eligible_groups"] = len(case.groups)
                    row["judged_units"] = len(gold[case.id])
                    if not row["metrics"][10]["all_groups"]:
                        row["failure"] = (
                            "empty_lane"
                            if not ids
                            else "missing_gold_in_chunker"
                            if not gold[case.id]
                            else "partial_groups"
                            if row["metrics"][10]["any_group"]
                            else "no_group_in_top_10"
                        )
                if case.expected == "empty" and ids:
                    raise ValueError("out-of-scope control returned filing evidence")
                rows[strategy, mode].append(row)
    resolved, source_ms = timed(verify_sources, sec, snapshot, hits)
    for (strategy, mode), entries in rows.items():
        for row in entries:
            row["sources"] = [resolved[r["id"]] for r in row.get("ranks", ())[: max(KS)]]
            raw.append(dict(row, strategy=strategy, mode=mode))
    if db.active().id != SERVING or sec.active().id != snapshot.id:
        raise ValueError("benchmark changed the serving pointer")
    storage = json.loads(
        _run(
            "cpai_migrator",
            """
        SELECT json_build_object(
            'database_bytes', pg_database_size(current_database()),
            'chunk_total_bytes', pg_total_relation_size('cpai.retrieval_chunk'),
            'embedding_total_bytes', pg_total_relation_size('cpai.retrieval_embedding'),
            'hnsw_bytes', pg_relation_size('cpai.retrieval_hnsw'),
            'lexical_bytes', pg_relation_size('cpai.retrieval_lexical'));
        """,
        )
    )
    report = {
        "split": split,
        "dataset": data_hash,
        "cases": len(data.cases),
        "corpus": snapshot.id,
        "generations": {key: generation.id for key, (generation, _) in generations.items()},
        "strata": Counter(c.category for c in data.cases),
        "evidence_groups": sum(len(case.groups) for case in data.cases),
        "gold_cases": sum(bool(case.groups) for case in data.cases),
        "source_label_review": "source-verified; owner sample recorded separately",
        "evaluation_config": CONFIG,
        "code": code_fingerprint(),
        "run_id": run_id,
        "runtime": {
            "platform": platform.system(),
            "architecture": platform.machine(),
            "encoder_profile": encoder.profile,
            "encoder_init_ms": encoder_ms,
            "reranker_revision": REVISION if scorer else None,
            "reranker_init_ms": scorer_ms,
            "reranker_profile": scorer.profile if scorer else None,
        },
        "variants": {
            f"{strategy}/{mode}": metrics(entries) for (strategy, mode), entries in rows.items()
        },
        "ann": {
            strategy: {
                "queries": len(pairs),
                "index_plans": sum(row["index_plan_uses_hnsw"] for row in pairs),
                "mean_overlap": {
                    str(k): statistics.mean(v)
                    if (
                        v := [
                            r["overlap"][str(k)] for r in pairs if r["overlap"][str(k)] is not None
                        ]
                    )
                    else None
                    for k in (*KS, LANE_DEPTH)
                },
                "min_overlap_10": min(
                    (r["overlap"]["10"] for r in pairs if r["overlap"]["10"] is not None),
                    default=None,
                ),
                "short_ann_lists": sum(r["hnsw_returned"] < r["exact_returned"] for r in pairs),
                "per_case": pairs,
            }
            for strategy, pairs in ann.items()
        },
        "fixed_documents_staged": count,
        "source_validation_ms": source_ms,
        "wall_seconds": time.perf_counter() - start,
        "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "storage": dict(storage, vector_checkpoint_bytes=Vectors().path.stat().st_size),
        "cost_usd": 0,
    }
    dest = EVAL / split / run_id
    dest.mkdir(mode=0o700)
    (dest / "ranks.jsonl").write_text("".join(json.dumps(row) + "\n" for row in raw))
    (dest / "report.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    with (dest / "summary.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("variant", "metric", "value", "eligible_or_samples"))
        for variant, result in report["variants"].items():
            for name, summary in result["quality"].items():
                writer.writerow((variant, name, summary["mean"], summary["n"]))
            for name in ("query_ms", "dense_index_ms", "lexical_index_ms", "rerank_ms"):
                for pct in ("p50", "p95"):
                    writer.writerow(
                        (variant, f"{name}_{pct}", result[name][pct], result[name]["n"])
                    )
    lines = [
        f"# cpai {split} retrieval evaluation",
        "",
        f"{report['cases']} cases, with {report['gold_cases']} eligible evidence cases "
        f"and {report['evidence_groups']} source groups.",
        "",
        "| Variant | Recall@10 | Precision@10 | MRR@10 | nDCG@10 | "
        "Group recall@10 | Query p50/p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for variant, result in report["variants"].items():
        quality = [
            result["quality"].get(f"{key}@10", {}).get("mean")
            for key in ("recall", "precision", "mrr", "ndcg", "group_recall")
        ]
        values = ["—" if value is None else f"{value:.3f}" for value in quality]
        latency = result["query_ms"]
        lines.append(
            f"| {variant} | {' | '.join(values)} | {latency['p50']:.1f}/{latency['p95']:.1f} |"
        )
    (dest / "summary.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "split": split,
                "cases": len(data.cases),
                "seconds": report["wall_seconds"],
                "variants": sorted(report["variants"]),
                "fixed_documents_staged": count,
            },
            sort_keys=True,
        )
    )
    if any(ok != total for ok, total in resolved.values()):
        raise ValueError("at least one returned source span failed to resolve")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "heldout"), default="dev")
    parser.add_argument("--skip-reranker", action="store_true")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--freeze", nargs=2, choices=VARIANTS, metavar=("SECTION", "FIXED"))
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,31}", args.run_id):
        parser.error("invalid run ID")
    if args.freeze:
        freeze(args.run_id, *args.freeze)
        return
    if (EVAL / args.split / args.run_id).exists():
        parser.error("run ID already exists")
    comparison = None
    if args.split == "heldout":
        comparison = json.loads((EVAL / "holdout-comparison.json").read_bytes())
        if (
            comparison.get("version") != 1
            or comparison.get("code") != code_fingerprint()
            or comparison.get("configuration") != CONFIG
        ):
            raise ValueError("held-out run requires the preregistered software and configuration")
    with_reranker = not args.skip_reranker
    if comparison:
        with_reranker = with_reranker and comparison["reranker_profile"] is not None
    run(args.split, args.run_id, with_reranker=with_reranker, comparison=comparison)


if __name__ == "__main__":
    main()
