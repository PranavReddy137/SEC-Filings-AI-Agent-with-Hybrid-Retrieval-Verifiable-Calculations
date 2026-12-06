from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pytest
from sec_cases import APPLE, fill
from test_retrieval import TestTokenizer

from cpai.data.models import DataError, Issuer, digest
from cpai.retrieval.chunks import Chunk, Span, build
from cpai.retrieval.evaluation import Anchor, EvidenceGroup, judge, score
from cpai.retrieval.postgres import Hit, Lanes, LexicalHit
from cpai.retrieval.reranker import MiniLM
from cpai.retrieval.search import normalize_query, rank, rerank
from cpai.retrieval.store import evidence_batch
from cpai.retrieval.table_context import source_table_context
from cpai.sec.acquire import Cache
from cpai.sec.facts import ParsedFiling
from cpai.sec.html import FilingHTML, Locator, blocks


def chunk(key: str, spans: tuple[Span, ...] = ()) -> Chunk:
    return Chunk(
        id=key * 64,
        accession="0000320193-23-000001",
        parent="d" * 64,
        order=0,
        kind="narrative",
        item=None,
        headings=(),
        text="Revenue",
        text_hash="e" * 64,
        tokens=3,
        spans=spans,
        table_context=None,
    )


def lane_hit(key: str) -> dict[str, object]:
    today = date(2024, 1, 1)
    return dict(
        chunk=chunk(key),
        ticker="AAPL",
        cik=APPLE,
        form="10-K",
        fy=2024,
        fp="FY",
        report_start=today,
        report_end=today,
        filed_on=today,
        available_on=today,
        accepted_at="2024-01-01T00:00:00+00:00",
    )


def test_rrf_retains_lane_scores_and_breaks_ties_by_id() -> None:
    lanes = Lanes(
        dense=(
            Hit.model_validate(dict(lane_hit("b"), distance=0)),
            Hit.model_validate(dict(lane_hit("c"), distance=0.3)),
        ),
        lexical=(
            LexicalHit.model_validate(dict(lane_hit("a"), score=2)),
            LexicalHit.model_validate(dict(lane_hit("c"), score=1)),
        ),
        dense_ms=0.001,
        lexical_ms=0.002,
    )
    fused = rank(lanes, "hybrid")
    assert [row.hit.chunk.id[0] for row in fused] == ["c", "a", "b"]
    assert (fused[0].dense_rank, fused[0].lexical_rank) == (2, 2)
    assert fused[0].rrf_score == pytest.approx(2 / 62)

    class Reverse:
        def score(self, query: str, passages: Sequence[str]) -> list[float]:
            assert query == "query"
            return [float(i) for i in range(len(passages))]

    assert [r.hit.chunk.id[0] for r in rerank("query", fused, Reverse())] == ["b", "a", "c"]
    assert rerank("query", [], Reverse()) == []


@pytest.mark.parametrize(
    ("value", "code"),
    [
        ("  ", "retrieval_invalid_query_length"),
        ("\0invalid", "retrieval_invalid_query_text"),
        ("---", "retrieval_unsupported_query"),
    ],
)
def test_typed_query_failures(value: str, code: str) -> None:
    with pytest.raises(DataError, match=code):
        normalize_query(value)


def test_gold_matching_and_metric_denominators() -> None:
    locator = Locator(line=1, column=10)
    source = Anchor(
        accession="0000320193-23-000001",
        asset="d" * 64,
        parsed="e" * 64,
        locator=locator,
        start=1,
        end=4,
        block="f" * 64,
    )
    groups = [EvidenceGroup(equivalents=((source,),))]
    spans = (
        Span(block=source.block, ordinal=0, start=0, end=2, role="body"),
        Span(block=source.block, ordinal=0, start=2, end=4, role="body"),
    )
    assert judge(chunk("a", spans[:1]), groups) == (0, [])
    assert judge(chunk("a", spans), groups) == (2, [0])
    assert judge(chunk("a", spans).model_copy(update={"accession": "wrong"}), groups) == (0, [])
    result = score(["z", "a", "a"], {"a": (2, [0]), "b": (1, [])}, 1, k=5)
    assert result["precision"] == 0.2
    assert result["recall"] == 0.5
    assert result["mrr"] == 0.5
    assert result["group_recall"] == 1
    assert result["ndcg"] == pytest.approx((3 / 1.5849625) / (3 + 1 / 1.5849625))


def test_missing_source_and_reranker_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="retrieval_reranker_assets_unavailable"):
        MiniLM(tmp_path / "missing-model")
    cache = Cache(tmp_path / "sec")
    source = fill(cache)
    path = tmp_path / "manifest.json"
    source.prepare(path)
    snapshot, _ = source.stage(path)
    ref = snapshot.documents[0]
    filing = source.document(ref)
    issuer = next(i for i in snapshot.acquisition.issuers if i.cik == filing.filing.cik)
    chunks = list(build(filing, issuer, ref.parsed, "section-table", TestTokenizer()))
    assert evidence_batch(source, snapshot, ref, chunks)[chunks[0].id]["source_url"]
    (cache.root / "objects" / ref.asset).unlink()
    with pytest.raises(DataError, match="retrieval_evidence_source_missing"):
        evidence_batch(source, snapshot, ref, chunks)


def test_source_table_context_recovers_week_bands_without_reindex(tmp_path: Path) -> None:
    sec = fill(Cache(tmp_path / "sec"))
    filing = sec.inventory().filings[0]
    raw = b"""<html><body><table>
        <tr><td id="unit">in millions</td><td>US</td><td>International</td></tr>
        <tr><td>12 Weeks Ended May 12, 2024</td></tr>
        <tr><td>Revenue</td><td headers="unit">20</td><td>14</td></tr>
        <tr><td>12 Weeks Ended May 7, 2023</td></tr>
        <tr><td>Revenue</td><td>19</td><td>17</td></tr>
        </table><table><tr><td id="unit">in units</td></tr></table></body></html>"""
    asset = digest(raw)
    doc = ParsedFiling(
        filing=filing,
        asset=asset,
        encoding="utf-8",
        facts=(),
        issues={},
        blocks=blocks(FilingHTML(raw), filing.accession, asset),
    )
    issuer = Issuer(cik=APPLE, name="Apple Inc.", ticker="AAPL")
    tables = tuple(build(doc, issuer, "b" * 64, "section-table", TestTokenizer()))
    unresolved = next(c for c in tables if c.table_context == "unresolved")
    actual = source_table_context(doc.blocks, unresolved)
    first = next(block for block in doc.blocks if block.text == "20")
    second = next(block for block in doc.blocks if block.text == "19")
    assert [v["quote"] for v in actual[first.id]] == [
        "in millions",
        "12 Weeks Ended May 12, 2024",
    ]
    assert [v["quote"] for v in actual[second.id]] == ["12 Weeks Ended May 7, 2023"]
    assert (
        source_table_context(doc.blocks, unresolved.model_copy(update={"table_context": None}))
        == {}
    )
