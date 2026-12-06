"""Accept the complete local M2 retrieval generation inside the approved DB window."""

import json
import os
import re
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from typing import Any, cast

from cpai.data.models import DataError
from cpai.data.postgres import _run, psql_args
from cpai.retrieval import postgres as db
from cpai.retrieval.model import BgeEncoder
from cpai.retrieval.store import ROOT, ChunkStore, Vectors, evidence
from cpai.sec.acquire import Cache
from cpai.sec.corpus import SecSnapshot, SecStore
from cpai.sec.html import FilingHTML
from cpai.sec.postgres import active as db_sec_active

ACCEPTED = "c672d5276428e63a7fb0b3189a414773f42ebd00ff246fd217b3681e6e636150"


def receipt(path: str) -> Any:
    return json.loads((ROOT / path).read_text())


def save(path: str, content: dict[str, Any]) -> None:
    target = ROOT / path
    stage = target.with_suffix(".tmp")
    stage.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n")
    stage.replace(target)


def active_or_none() -> db.Generation | None:
    try:
        return db.active()
    except DataError as exc:
        if str(exc) != "retrieval_database_no_active_generation":
            raise
        return None


def install_hnsw() -> float:
    if _run("cpai_migrator", "SELECT to_regclass('cpai.retrieval_hnsw') IS NOT NULL;") == "t":
        return 0.0
    start = time.perf_counter()
    subprocess.run(
        [*psql_args("cpai_migrator"), "-1", "-f", "migrations/008_cpai_retrieval_hnsw.sql"],
        env={
            "PATH": "/usr/bin:/bin",
            "PGPASSFILE": "/dev/null/cpai-disabled",
            "PGCONNECT_TIMEOUT": "2",
            "PGOPTIONS": "-c statement_timeout=420000 -c lock_timeout=2000",
        },
        timeout=430,
        check=True,
    )
    return time.perf_counter() - start


def explain(generation: db.Generation, query: Sequence[float], scope: db.Filters) -> list[str]:
    filters = db._json(scope.model_dump_json(exclude_none=True).encode())
    gen, profile = db._key(generation.id), db._key(generation.profile)
    vector = db._vector(query)
    raw = _run(
        "cpai_migrator",
        f"""
        DO $$ BEGIN PERFORM public.vector_dims('[1,2,3]'::public.vector); END $$;
        SET hnsw.ef_search = '80';
        SET hnsw.iterative_scan = 'strict_order';
        EXPLAIN (FORMAT JSON)
        SELECT e.text_hash, e.value OPERATOR(public.<=>) '{vector}'::public.vector AS distance
        FROM cpai.retrieval_embedding e
        WHERE e.profile = {profile} AND (
            SELECT true FROM cpai.retrieval_chunk c WHERE c.generation = {gen}
              AND c.text_hash = e.text_hash
              AND cpai.retrieval_scope_matches(c, {filters}, (SELECT coverage_through
                      FROM cpai.corpus WHERE id = {db._key(generation.corpus)}))
            LIMIT 1
        ) IS TRUE
        ORDER BY e.value OPERATOR(public.<=>) '{vector}'::public.vector LIMIT 10;
    """,
    )

    def index_names(node: dict[str, Any]) -> list[str]:
        return ([node["Index Name"]] if "Index Name" in node else []) + [
            name for child in node.get("Plans", ()) for name in index_names(child)
        ]

    return index_names(json.loads(raw)[0]["Plan"])


def timed_search(
    generation: db.Generation,
    vector: list[float],
    filters: db.Filters,
    *,
    ann: bool,
) -> tuple[list[db.Hit], float]:
    measurements = []
    results = None
    for _ in range(3):
        start = time.perf_counter()
        rows = db.search(generation, vector, filters, approximate=ann)
        measurements.append((time.perf_counter() - start) * 1000)
        if results is not None and [r.chunk.id for r in results] != [r.chunk.id for r in rows]:
            raise DataError("retrieval_nondeterministic_search")
        results = rows
    assert results is not None
    return results, statistics.median(measurements)


def cases(
    sec: SecStore,
    snapshot: SecSnapshot,
    generation: db.Generation,
    encoder: BgeEncoder,
) -> list[dict[str, Any]]:
    check_cases = (
        (
            "apple_sales",
            "What were Apple's total consolidated net sales for fiscal year 2025?",
            db.Filters(ticker="AAPL", fy=2025, form="10-K"),
            (r"net sales|revenue", r"416[,.]161"),
        ),
        (
            "apple_supply",
            "How can supply chain disruptions and a limited number of suppliers "
            "affect Apple's manufacturing and availability of components?",
            db.Filters(ticker="AAPL", fy=2025, form="10-K"),
            (r"supply chain|supplier",),
        ),
        (
            "microsoft_income",
            "What was Microsoft's consolidated operating income in fiscal 2025?",
            db.Filters(ticker="MSFT", fy=2025, form="10-K"),
            (r"operating income", r"128[,.]528"),
        ),
        (
            "bank_credit",
            "What economic conditions and assumptions influence the provision "
            "for credit losses and allowance for loan losses?",
            db.Filters(ticker="JPM", fy=2025, form="10-K"),
            (r"(?:allowance|provision).*credit loss",),
        ),
        (
            "unfiltered_supply",
            "How do supply disruptions affect manufacturing supply chains?",
            db.Filters(),
            (r"supply|supplier",),
        ),
    )
    results = []
    docs = {r.accession: r for r in snapshot.documents}
    for case, query, filters, expectations in check_cases:
        vector = encoder.encode([query], is_query=True)[0]
        exact, exact_ms = timed_search(generation, vector, filters, ann=False)
        ann, ann_ms = timed_search(generation, vector, filters, ann=True)
        if not exact:
            raise DataError("retrieval_smoke_scope_empty")
        exact_ids = {r.chunk.id for r in exact}
        ann_ids = {r.chunk.id for r in ann}
        matches = [
            (rank, row)
            for rank, row in enumerate(exact, 1)
            if all(re.search(pattern, row.chunk.text, re.I | re.S) for pattern in expectations)
        ]
        sample_rank, sample_hit = matches[0] if matches else (None, exact[0])
        anchors = evidence(sec, snapshot, docs[sample_hit.chunk.accession], sample_hit.chunk)
        source = sec.cache.require(str(anchors["source_url"]))
        if source.sha256 != anchors["source_digest"]:
            raise DataError("retrieval_raw_receipt_mismatch")
        tree = FilingHTML(sec.cache.raw(source))
        raw_positions = {node.pos: node for node in tree.nodes}
        resolved = anchors["spans"]
        assert isinstance(resolved, list)
        raw_matches = all(
            part["quote"]
            in raw_positions[(part["locator"]["line"], part["locator"]["column"])].text(
                skip=frozenset(("table",)), visible=True
            )
            for part in resolved
        )
        report = {
            "case": case,
            "exact_count": len(exact),
            "hnsw_count": len(ann),
            "exact_median_ms": exact_ms,
            "hnsw_median_ms": ann_ms,
            "ties_sorted": exact == sorted(exact, key=lambda r: (r.distance, r.chunk.id)),
            "hnsw_overlap": len(exact_ids & ann_ids) / len(exact_ids),
            "smoke_expected_match_rank": sample_rank,
            "accession": sample_hit.chunk.accession,
            "resolved_chunk": sample_hit.chunk.id,
            "resolved_spans": len(resolved),
            "verified_against_original_html": raw_matches,
            "source_url": anchors["source_url"],
            "planner_indexes": explain(generation, vector, filters),
        }
        if not all(
            (filters.ticker is None or hit.ticker == filters.ticker)
            and (filters.fy is None or hit.fy == filters.fy)
            and (filters.form is None or hit.form == filters.form)
            for hit in (*exact, *ann)
        ):
            raise DataError("retrieval_filter_mismatch")
        if not report["ties_sorted"] or not resolved or not raw_matches:
            raise DataError("retrieval_evidence_or_order_mismatch")
        results.append(report)
    return results


def database_inventory(generation: db.Generation) -> dict[str, Any]:
    generation_id = db._key(generation.id)
    profile = db._key(generation.profile)
    result: object = json.loads(
        _run(
            "cpai_migrator",
            f"""
        SELECT json_build_object(
            'mapped_chunks', (SELECT count(*) FROM cpai.retrieval_chunk
                WHERE generation={generation_id}),
            'documents', (SELECT count(*) FROM cpai.retrieval_document
                WHERE generation={generation_id} AND staged),
            'unique_vectors', (SELECT count(DISTINCT text_hash) FROM cpai.retrieval_chunk
                WHERE generation={generation_id}),
            'valid_profile_vectors', (SELECT count(*) FROM cpai.retrieval_embedding
                WHERE profile={profile}
                AND public.vector_dims(value)=384 AND abs(public.vector_norm(value)-1.0)<=0.00002),
            'missing_vectors', (SELECT count(*) FROM cpai.retrieval_chunk c
                LEFT JOIN cpai.retrieval_embedding e USING (profile,text_hash)
                WHERE c.generation={generation_id} AND e.value IS NULL),
            'chunk_table_bytes', pg_total_relation_size('cpai.retrieval_chunk'),
            'embedding_table_bytes', pg_total_relation_size('cpai.retrieval_embedding'),
            'hnsw_bytes', pg_relation_size('cpai.retrieval_hnsw'),
            'lexical_bytes', pg_relation_size('cpai.retrieval_lexical'),
            'scope_index_bytes', pg_relation_size('cpai.retrieval_scope')
                + pg_relation_size('cpai.retrieval_edition')
        );
    """,
        )
    )
    if not isinstance(result, dict):
        raise DataError("retrieval_invalid_inventory_report")
    return cast(dict[str, Any], result)


def main() -> None:
    subprocess.run(["make", "test-db"], timeout=60, check=True)
    sec = SecStore(Cache())
    snapshot = sec.active()
    if snapshot.id != ACCEPTED or db_sec_active().id != ACCEPTED:
        raise DataError("retrieval_wrong_acceptance_corpus")
    chunk_checkpoint = receipt("chunk-section-table.json")
    encoding = receipt("embed-full.json")
    chunk_store = ChunkStore()
    manifest = chunk_store.manifest(chunk_checkpoint["manifest"])
    encoder = BgeEncoder()
    if (
        manifest.corpus != ACCEPTED
        or encoding["manifest"] != manifest.id
        or encoding["profile"] != encoder.profile
        or encoding["missing"] != 0
    ):
        raise DataError("retrieval_encoding_checkpoint_mismatch")

    elapsed = time.perf_counter()
    old = active_or_none()
    vectors = Vectors()
    key = db.open_generation(manifest, encoder.profile)
    first = manifest.documents[0]
    waiting = db.pending(key)
    interruption = first.accession in waiting
    if interruption:
        sql = db.stage_document_sql(key, chunk_store.load(first), vectors, encoder.profile)
        if _run("cpai_ingest", f"BEGIN; {sql}") != "t" or db.pending(key) != waiting:
            raise DataError("retrieval_disconnect_rollback")
        if _run("cpai_ingest", sql) != "t":
            raise DataError("retrieval_first_document_not_staged")
    refused = False
    if db.pending(key):
        try:
            db.activate(key)
        except DataError as exc:
            if str(exc) != "database_command_failed":
                raise
            refused = True
        if not refused or active_or_none() != old:
            raise DataError("retrieval_partial_activation")
    remaining = len(db.pending(key))
    if db.stage(manifest, encoder.profile, chunk_store, vectors) != (key, remaining):
        raise DataError("retrieval_resume_count_mismatch")
    if db.stage(manifest, encoder.profile, chunk_store, vectors) != (key, 0):
        raise DataError("retrieval_idempotency_failure")
    db.seal(key)
    staged_seconds = time.perf_counter() - elapsed
    save(
        "db-stage.json",
        {
            "generation": key,
            "staged_documents": remaining + int(interruption),
            "resume_count": remaining,
            "disconnect_rollback_checked": interruption,
            "partial_activation_refused": refused,
            "idempotent_staged_documents": 0,
            "seconds": staged_seconds,
        },
    )

    hnsw_seconds = install_hnsw()
    generation = db.Generation(
        id=key,
        corpus=manifest.corpus,
        manifest=manifest.id,
        profile=encoder.profile,
        strategy=manifest.strategy,
        slot="sec_edgar",
    )
    inventory = database_inventory(generation)
    if (
        inventory["mapped_chunks"] != chunk_checkpoint["chunks"]
        or inventory["documents"] != len(manifest.documents)
        or inventory["missing_vectors"] != 0
        or inventory["valid_profile_vectors"] != inventory["unique_vectors"]
    ):
        raise DataError("retrieval_db_inventory_mismatch")
    comparisons = cases(sec, snapshot, generation, encoder)
    amend = next(f for f in snapshot.acquisition.filings if f.form.endswith("/A"))
    sample = encoder.encode(["What disclosures does the amended filing contain?"], is_query=True)[0]
    excluded = db.search(generation, sample, db.Filters(accession=amend.accession))
    included = db.search(
        generation,
        sample,
        db.Filters(
            accession=amend.accession,
            include_amendments=True,
        ),
    )
    if excluded or not included or any(hit.chunk.accession != amend.accession for hit in included):
        raise DataError("retrieval_amendment_filter_mismatch")
    if db_sec_active().id != ACCEPTED or sec.active().id != ACCEPTED or active_or_none() != old:
        raise DataError("retrieval_unexpected_corpus_or_pointer")
    db.activate(key)
    if db.active() != generation:
        raise DataError("retrieval_activation_mismatch")
    cli = subprocess.run(
        [
            sys.executable,
            "-m",
            "cpai.cli",
            "retrieval",
            "search",
            "--ticker",
            "AAPL",
            "--fy",
            "2025",
            "--form",
            "10-K",
            "--top",
            "2",
            "--evidence",
            "--text",
            "What were Apple's total consolidated net sales in FY2025?",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    cli_output = json.loads(cli.stdout)
    if (
        cli_output["generation"]["id"] != key
        or not cli_output["hits"]
        or any(not hit["evidence"]["spans"] for hit in cli_output["hits"])
    ):
        raise DataError("retrieval_cli_smoke_mismatch")
    save(
        "db-acceptance.json",
        {
            "generation": key,
            "corpus": ACCEPTED,
            "profile": encoder.profile,
            "manifest": manifest.id,
            "hnsw_build_seconds": hnsw_seconds,
            "inventory": inventory,
            "smoke_cases": comparisons,
            "amendment_filter_passed": True,
            "cli_evidence_hits": len(cli_output["hits"]),
            "real_corpus_preserved": True,
            "seconds": time.perf_counter() - elapsed,
        },
    )


if __name__ == "__main__":
    os.environ["CPAI_TEST_POSTGRES"] = "1"
    main()
