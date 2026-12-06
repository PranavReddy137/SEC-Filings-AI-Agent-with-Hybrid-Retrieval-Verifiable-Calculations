import os
from datetime import timedelta
from pathlib import Path

import pytest
from sec_cases import fill
from test_retrieval import TestEncoder, TestTokenizer

from cpai.data.models import DataError
from cpai.data.postgres import _run
from cpai.retrieval import postgres as db
from cpai.retrieval.search import rank
from cpai.retrieval.store import ChunkStore, Vectors
from cpai.sec.acquire import Cache
from cpai.sec.postgres import persist

pytestmark = pytest.mark.skipif(
    os.environ.get("CPAI_TEST_POSTGRES") != "1", reason="run the project-only make test-db gate"
)


def test_retrieval_stage_resume_activate_and_filter(tmp_path: Path) -> None:
    sec = fill(Cache(tmp_path / "sec"))
    src = tmp_path / "sec.json"
    sec.prepare(src)
    snap, _ = sec.stage(src)
    persist(sec, snap)
    store = ChunkStore(tmp_path / "retrieval")
    vectors = Vectors(tmp_path / "retrieval")
    tok = TestTokenizer()
    encoder = TestEncoder()
    prior = None
    for strategy in ("section-table", "fixed"):
        receipts = []
        for receipt, contents, _ in store.stage(sec, snap, strategy, tok):
            vectors.fill(encoder, contents.chunks, 8)
            receipts.append(receipt)
        manifest = store.seal(snap, strategy, tok, receipts)
        generation, count = db.stage(manifest, encoder.profile, store, vectors, limit_documents=1)
        assert count in (0, 1)
        left = len(db.pending(generation))
        if left:
            with pytest.raises(DataError, match="database_command_failed"):
                db.activate(generation)
        assert db.stage(manifest, encoder.profile, store, vectors) == (generation, left)
        assert not db.pending(generation)
        db.seal(generation)
        if prior is not None:
            # Sealing a candidate leaves the prior serving generation visible.
            assert db.active(snap.source_kind) == prior
        db.activate(generation)
        assert db.active(snap.source_kind).id == generation
        assert db.stage(manifest, encoder.profile, store, vectors) == (generation, 0)
        if prior is not None:
            query = encoder.encode(["pinned generation"])[0]
            assert db.search(prior, query, db.Filters(ticker="AAPL"), top=2)
            pinned = db.search_lanes(
                prior, db.Filters(ticker="AAPL"), text="revenue", vector=query, top=2
            )
            assert pinned.dense and pinned.lexical
            assert {hit.chunk.kind for hit in (*pinned.dense, *pinned.lexical)} <= {
                "narrative",
                "table",
            }
        prior = db.active(snap.source_kind)

    current = db.active(snap.source_kind)
    first = store.load(receipts[0]).chunks[0]
    query = encoder.encode([first.text])[0]
    hits = db.search(current, query, db.Filters(ticker="AAPL", accession=first.accession), top=5)
    assert hits[0].distance == pytest.approx(0)
    assert {row.ticker for row in hits} == {"AAPL"}
    assert {row.chunk.accession for row in hits} == {first.accession}
    assert first.id in {row.chunk.id for row in hits}
    assert not db.search(current, query, db.Filters(ticker="ZZZZ"), top=5)
    with pytest.raises(DataError, match="database_command_failed"):
        db.search(current.model_copy(update={"profile": "b" * 64}), query, db.Filters(), top=5)
    assert not db.search(
        current,
        query,
        db.Filters.model_validate_json('{"as_of":"2020-01-01"}'),
        top=5,
    )
    lexical_query = "revenue"
    scope = db.Filters(ticker="AAPL", accession=first.accession)
    lanes = db.search_lanes(current, scope, text=lexical_query, vector=query, top=5)
    assert lanes == db.search_lanes(
        current, scope, text=lexical_query, vector=query, top=5
    ).model_copy(update={"dense_ms": lanes.dense_ms, "lexical_ms": lanes.lexical_ms})
    assert lanes.dense and lanes.lexical
    assert all(hit.chunk.accession == first.accession for hit in (*lanes.dense, *lanes.lexical))
    hybrid = rank(lanes, "hybrid")
    assert len({row.hit.chunk.id for row in hybrid}) == len(hybrid)
    assert db.search_lanes(current, scope, text="the and or", top=5).lexical == ()
    assert db.search_lanes(current, scope, text="-revenue", top=5).lexical == ()
    edge = db.Filters(
        cik=lanes.dense[0].cik, accession=first.accession, as_of=lanes.dense[0].available_on
    )
    assert not db.search_lanes(current, edge, text=lexical_query, vector=query).dense
    assert not db.search_lanes(current, edge, text=lexical_query, vector=query).lexical
    after = (
        edge.model_copy(update={"as_of": edge.as_of + timedelta(days=1)}) if edge.as_of else edge
    )
    assert db.search_lanes(current, after, text=lexical_query).lexical
    for scope in (db.Filters(ticker="ZZZZ"), db.Filters(cik="9999999999")):
        empty = db.search_lanes(current, scope, text=lexical_query, vector=query)
        assert not empty.dense and not empty.lexical
    with pytest.raises(DataError, match="database_command_failed"):
        db.search_lanes(current.model_copy(update={"id": "b" * 64}), db.Filters(), text="revenue")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM cpai.retrieval_embedding;",
        "DELETE FROM cpai.retrieval_chunk;",
        "SELECT cpai.activate_retrieval(repeat('b',64));",
        "SELECT cpai.retrieval_pending(repeat('b',64));",
    ],
)
def test_retrieval_reader_cannot_inspect_or_mutate_storage(sql: str) -> None:
    with pytest.raises(DataError, match="database_command_failed"):
        _run("cpai_query", f"BEGIN; {sql} ROLLBACK;")
