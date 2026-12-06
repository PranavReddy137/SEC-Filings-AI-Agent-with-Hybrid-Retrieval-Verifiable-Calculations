"""Read-only development diagnosis against the two sealed M2 generations."""

import argparse
import json
import math
import re
import resource
import statistics
import time
from collections import defaultdict
from pathlib import Path

from cpai.data.models import digest
from cpai.data.postgres import _run
from cpai.retrieval import postgres as db
from cpai.retrieval.lexical import lexical_query
from cpai.retrieval.model import QUERY_PREFIX, BgeEncoder
from cpai.retrieval.reranker import ROOT as RERANKER_ROOT
from cpai.retrieval.reranker import MiniLM
from cpai.retrieval.search import RERANK_DEPTH, RRF_CONSTANT, normalize_query
from cpai.retrieval.store import ChunkStore
from cpai.sec.acquire import Cache
from cpai.sec.corpus import SecStore

from .benchmark import EVAL, FIXED_MANIFEST, SECTION_MANIFEST, SERVING, read_dataset
from .recovery_metrics import KS, METRICS_VERSION, Projection, exclusions


def lexical_inputs(text):
    return {
        "fts": lexical_query(text, "strict"),
        "or": lexical_query(text, "or"),
        "focus": lexical_query(text, "focus"),
    }


def fuse(dense, lexical):
    scores = defaultdict(float)
    for lane in (dense, lexical):
        for index, key in enumerate(lane, 1):
            scores[key] += 1 / (RRF_CONSTANT + index)
    return sorted(scores, key=lambda key: (-scores[key], key))


def read_only(sql):
    return json.loads(_run("cpai_migrator", f"BEGIN READ ONLY;\n{sql}\nCOMMIT;"))


def query_sql(generation, vector, no_instruction, case, inputs, gold, coverage):
    scope = db._json(case.filters.model_dump_json(exclude_none=True).encode())
    variants = db._json(json.dumps(inputs).encode())
    gold_ids = db._json(json.dumps(sorted(gold)).encode())
    config = "'pg_catalog.english'::regconfig"
    return f"""
    WITH scope AS MATERIALIZED (
        SELECT c.id, c.lexical, c.profile, c.text_hash
        FROM cpai.retrieval_chunk c
        WHERE c.generation = {db._key(generation)}
          AND cpai.retrieval_scope_matches(c, {scope}, '{coverage.isoformat()}'::date)
    ), queries AS (
        SELECT key AS lane, websearch_to_tsquery({config}, value) AS tsq
        FROM jsonb_each_text({variants})
    ), lexical AS (
        SELECT q.lane, s.id, ts_rank_cd(s.lexical, q.tsq)::double precision AS score
        FROM queries q CROSS JOIN scope s
        WHERE numnode(q.tsq) > 0 AND querytree(q.tsq) <> 'T' AND s.lexical @@ q.tsq
    ), distances AS MATERIALIZED (
        SELECT s.id,
          e.value OPERATOR(public.<=>) '{db._vector(vector)}'::public.vector AS distance,
          e.value OPERATOR(public.<=>) '{db._vector(no_instruction)}'::public.vector AS plain
        FROM scope s JOIN cpai.retrieval_embedding e USING (profile, text_hash)
    ), lanes AS (
        SELECT * FROM lexical
        UNION ALL SELECT 'dense', id, -distance FROM distances
        UNION ALL SELECT 'dense_plain', id, -plain FROM distances
    ), ranked AS (
        SELECT lane, id, row_number() OVER (PARTITION BY lane ORDER BY score DESC, id) AS rank
        FROM lanes
    )
    SELECT jsonb_build_object(
        'eligible_chunks', (SELECT count(*) FROM scope),
        'counts', (SELECT jsonb_object_agg(lane, n) FROM
            (SELECT lane, count(*) AS n FROM ranked GROUP BY lane) t),
        'terms', (SELECT jsonb_object_agg(lane, tsq::text) FROM queries),
        'tokens', (SELECT jsonb_agg(jsonb_build_array(token, alias, lexemes))
            FROM ts_debug({config}, {variants}->>'fts')),
        'ranks', (SELECT jsonb_object_agg(lane, rows) FROM (
            SELECT lane, jsonb_agg(jsonb_build_array(id, rank) ORDER BY rank) AS rows
            FROM ranked WHERE rank <= 100 OR {gold_ids} ? id GROUP BY lane
        ) t),
        'gold_lexemes', (SELECT jsonb_object_agg(id, lexemes) FROM (
            SELECT id, tsvector_to_array(lexical) AS lexemes FROM scope WHERE {gold_ids} ? id
        ) t)
    );
    """


def body_lookup(generation, keys):
    requested = db._json(json.dumps(keys).encode())
    return read_only(f"""
        SELECT jsonb_object_agg(id, body) FROM cpai.retrieval_chunk
        WHERE generation = {db._key(generation)}
          AND id IN (SELECT jsonb_array_elements_text({requested}));
    """)


def reranking(scorer, generation, text, dense, lexical, fused):
    pool = fused[:RERANK_DEPTH]
    if not pool:
        return {}, {}
    members = set(pool)
    bodies = body_lookup(generation, pool)

    def on_pool(lane):
        ranks = [key for key in lane if key in members]
        seen = set(ranks)
        return ranks + [key for key in pool if key not in seen]

    start = time.perf_counter()
    scores = scorer.score(text, [bodies[key] for key in pool])
    first_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    repeat = scorer.score(text, [bodies[key] for key in pool])
    second_ms = (time.perf_counter() - start) * 1000
    order = sorted(range(len(pool)), key=lambda i: (-scores[i], i))
    if order != sorted(range(len(pool)), key=lambda i: (-repeat[i], i)):
        raise ValueError("MiniLM did not reproduce rank order")
    return {
        "pool_dense": on_pool(dense),
        "pool_lexical": on_pool(lexical),
        "pool_hybrid": pool,
        "pool_minilm": [pool[i] for i in order],
    }, {"score_ms": [first_ms, second_ms], "pairs_per_trial": len(pool)}


def summary(rows):
    values = defaultdict(list)
    for row in rows:
        for lane, at in row["metrics"].items():
            for k, values_at_k in at.items():
                for name, value in values_at_k.items():
                    if value is not None:
                        values[row["strategy"], lane, k, name].append(value)
    out = defaultdict(lambda: defaultdict(dict))
    for (strategy, lane, k, name), scores in values.items():
        out[f"{strategy}/{lane}"][k][name] = {"n": len(scores), "mean": statistics.mean(scores)}
    return dict(out)


def run(run_id):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,31}", run_id):
        raise ValueError("invalid run ID")
    output = EVAL / "dev" / run_id
    output.mkdir(mode=0o700, exist_ok=False)
    started = time.perf_counter()
    data, dataset_digest = read_dataset("dev")
    snapshot = SecStore(Cache()).active()
    store = ChunkStore()
    encoder = BgeEncoder()
    serving = db.active()
    if (serving.id, serving.corpus, serving.profile, snapshot.id) != (
        SERVING,
        data.corpus,
        encoder.profile,
        data.corpus,
    ):
        raise ValueError("accepted retrieval profile or corpus mismatch")

    profile_rows = read_only(f"""
        SELECT jsonb_object_agg(strategy, jsonb_build_array(id, manifest))
        FROM cpai.retrieval_generation WHERE sealed AND corpus = {db._key(data.corpus)}
          AND profile = {db._key(encoder.profile)}
          AND manifest IN ({db._key(SECTION_MANIFEST)}, {db._key(FIXED_MANIFEST)});
    """)
    coverage = snapshot.acquisition.coverage_through
    tickers = {issuer.cik: issuer.ticker for issuer in snapshot.acquisition.issuers}
    filings = {filing.accession: filing for filing in snapshot.acquisition.filings}
    cases = [case for case in data.cases if case.groups]
    assets = RERANKER_ROOT / "cpai-assets.json"
    init_start = time.perf_counter()
    scorer = MiniLM() if assets.is_file() else None
    init_ms = (time.perf_counter() - init_start) * 1000 if scorer else None
    vectors = {}
    for case in cases:
        text = normalize_query(case.text)
        start = time.perf_counter()
        vectors[case.id] = (
            text,
            encoder.encode([text], is_query=True)[0],
            encoder.encode([text])[0],
            (time.perf_counter() - start) * 1000,
        )

    rows = []
    manifest_ids = {"section-table": SECTION_MANIFEST, "fixed": FIXED_MANIFEST}
    with (output / "diagnostics.jsonl").open("x") as log:
        for strategy, manifest_id in manifest_ids.items():
            generation, stored_manifest = profile_rows[strategy]
            if stored_manifest != manifest_id:
                raise ValueError("unexpected sealed generation manifest")
            manifest = store.manifest(manifest_id)
            if (
                manifest.corpus != data.corpus
                or manifest.tokenizer != encoder.tokenizer.fingerprint
            ):
                raise ValueError("unexpected sealed generation corpus or tokenizer")
            model = db.Generation(
                id=generation,
                corpus=data.corpus,
                manifest=manifest_id,
                profile=encoder.profile,
                strategy=strategy,
                slot=serving.slot,
            )
            documents = {}
            for case in cases:
                accessions = {
                    a.accession
                    for g in case.groups
                    for a in (*g.supporting, *(a for alt in g.equivalents for a in alt))
                }
                gold_chunks = []
                for ref in manifest.documents:
                    if ref.accession in accessions:
                        if ref.accession not in documents:
                            documents[ref.accession] = store.load(ref).chunks
                        gold_chunks.extend(documents[ref.accession])
                eligible = {
                    filing.accession
                    for filing in filings.values()
                    if not exclusions(filing, tickers[filing.cik], case.filters, coverage)
                }
                projection = Projection(case, gold_chunks, eligible)
                gold = set(projection.fragments)
                text, vector, bare, embedding_ms = vectors[case.id]
                start = time.perf_counter()
                diagnostic = read_only(
                    query_sql(generation, vector, bare, case, lexical_inputs(text), gold, coverage)
                )
                diagnostic_ms = (time.perf_counter() - start) * 1000
                if set(diagnostic["gold_lexemes"] or {}) != gold:
                    raise ValueError("database scope disagrees with eligible gold")
                if not set(diagnostic["counts"] or {}).issuperset({"dense", "dense_plain"}):
                    raise ValueError("eligible case has no dense candidates")
                results = diagnostic["ranks"] or {}
                rankings = {
                    lane: [key for key, position in results.get(lane, ()) if position <= 100]
                    for lane in ("dense", "dense_plain", "fts", "or", "focus")
                }
                normal = db.search_lanes(model, case.filters, text=text, vector=vector)
                if rankings["dense"][:40] != [hit.chunk.id for hit in normal.dense] or rankings[
                    "fts"
                ][:40] != [hit.chunk.id for hit in normal.lexical]:
                    raise ValueError("diagnostic top 40 disagrees with the serving SQL")
                base = {lane: list(keys) for lane, keys in rankings.items()}
                for lexical in ("fts", "or", "focus"):
                    for depth in (24, 40, 100):
                        rankings[f"rrf_{lexical}_{depth}"] = fuse(
                            base["dense"][:depth], base[lexical][:depth]
                        )
                run_stats = {}
                if scorer:
                    for lexical in ("fts", "focus"):
                        paired, timing = reranking(
                            scorer,
                            generation,
                            text,
                            base["dense"][:40],
                            base[lexical][:40],
                            rankings[f"rrf_{lexical}_40"],
                        )
                        rankings.update(
                            {f"{lexical}_{label}": ids for label, ids in paired.items()}
                        )
                        run_stats[lexical] = timing
                row = {
                    "case": case.id,
                    "strategy": strategy,
                    "eligible_filings": len(eligible),
                    "eligible_chunks": diagnostic["eligible_chunks"],
                    "query_tokens": encoder.tokenizer.count(QUERY_PREFIX + text),
                    "query_norm": math.hypot(*vector),
                    "paired_query_embedding_ms": embedding_ms,
                    "diagnostic_ms": diagnostic_ms,
                    "tsquery": diagnostic["terms"],
                    "ts_debug": diagnostic["tokens"],
                    "gold_lexemes": diagnostic["gold_lexemes"],
                    "counts": diagnostic["counts"],
                    "gold_ranks": {
                        lane: {key: position for key, position in records if key in gold}
                        for lane, records in results.items()
                    },
                    "direct_groups": {
                        key: groups for key, (_, groups) in projection.scoped.items() if groups
                    },
                    "rankings": rankings,
                    "metrics": {
                        lane: {k: projection.metrics(ids, k) for k in KS}
                        for lane, ids in rankings.items()
                    },
                    "minilm": run_stats,
                }
                log.write(json.dumps(row, sort_keys=True) + "\n")
                log.flush()
                rows.append(row)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = {
        "run_id": run_id,
        "corpus": snapshot.id,
        "dataset": dataset_digest,
        "metrics_version": METRICS_VERSION,
        "ks": KS,
        "generation_ids": profile_rows,
        "encoder": encoder.profile,
        "reranker": scorer.profile if scorer else None,
        "reranker_init_ms": init_ms,
        "peak_process_rss_bytes_macos": rss,
        "elapsed_seconds": time.perf_counter() - started,
        "cost_usd": 0,
        "implementation": {
            str(path): digest(path.read_bytes())
            for path in (
                Path("audits/m2/recovery.py"),
                Path("audits/m2/recovery_metrics.py"),
                Path("src/cpai/retrieval/lexical.py"),
            )
        },
        "metrics": summary(rows),
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "metrics"}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    run(parser.parse_args().run_id)
