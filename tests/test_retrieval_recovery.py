import argparse
import json
import math
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
from sec_cases import APPLE
from test_retrieval_search import chunk

from audits.m2.recovery_metrics import Projection, exclusions
from cpai.contracts import MAX_QUERY_CHARS
from cpai.retrieval import cli, postgres
from cpai.retrieval.chunks import Span
from cpai.retrieval.evaluation import Anchor, Case, EvidenceGroup
from cpai.retrieval.lexical import lexical_query
from cpai.retrieval.postgres import Filters, Lanes
from cpai.sec.acquire import Cache
from cpai.sec.corpus import SecStore
from cpai.sec.html import Locator
from cpai.sec.scope import SecFiling


def anchor(key: str, *, accession: str = "0000320193-23-000001") -> Anchor:
    return Anchor(
        accession=accession,
        asset="d" * 64,
        parsed="e" * 64,
        locator=Locator(line=1, column=1),
        block=key * 64,
        start=0,
        end=4,
    )


def span(source: Anchor, start: int = 0, end: int = 4) -> Span:
    return Span(block=source.block, ordinal=0, start=start, end=end, role="body")


def test_rank_denominators_with_alternatives_overlap_and_support() -> None:
    a, b, alternative, supporting = (anchor(k) for k in "abcd")
    other_edition = anchor("b", accession="0000320193-23-000002")
    first = EvidenceGroup(
        equivalents=((a, b), (alternative,), (other_edition,)), supporting=(supporting,)
    )
    second = EvidenceGroup(equivalents=((alternative,),))
    case = Case(
        id="fixture",
        category="multi_document",
        family="toy",
        text="Read both values",
        filters=Filters(),
        expected="evidence",
        groups=(first, second),
    )
    chunks = [
        chunk("1", (span(a, 0, 3), span(b))),
        chunk("2", (span(a, 2, 4),)),
        chunk("3", (span(alternative),)),
        chunk("4", (span(supporting),)),
        chunk("5", (span(a), span(b))),
        chunk("6", (span(a), span(b))).model_copy(update={"accession": "0000320193-23-000002"}),
    ]
    projection = Projection(case, chunks, {a.accession})
    ids = [c.id for c in chunks]
    assert projection.pooled_groups(ids[:2]) == {0}
    assert projection.pooled_groups([ids[0], ids[0]]) == set()

    result = projection.metrics([ids[3], ids[2], ids[2]], 3)
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["mrr"] == 1
    assert result["ndcg"] == pytest.approx(
        (1 + 3 / math.log2(3)) / (3 + 3 / math.log2(3) + 1 / math.log2(4))
    )
    assert result["group_recall"] == result["all_groups"] == 1
    assert result["annotated_group_recall"] == 0.5
    assert result["annotated_direct_chunk_recall"] == 0.5
    assert len(projection.legacy) == 4
    assert len(projection.scoped) == 3
    assert projection.metrics([ids[0], ids[1]], 2)["pooled_group_recall"] == 0.5
    assert projection.metrics([ids[0], ids[1]], 2)["group_recall"] == 0
    assert Projection(case, chunks, set()).metrics(ids, 3)["recall"] is None


def test_scope_compares_acceptance_day_and_capture_boundary() -> None:
    filing = SecFiling.model_validate_json(
        json.dumps(
            {
                "cik": APPLE,
                "accession": "0000320193-23-000001",
                "form": "10-Q/A",
                "filed_on": "2024-01-05",
                "accepted_at": "2024-01-09T01:00:00Z",
                "reported": {
                    "kind": "duration",
                    "start": "2023-10-01",
                    "end": "2023-12-31",
                    "fy": 2024,
                    "fp": "Q1",
                },
                "primary_document": "cpai.htm",
            }
        )
    )
    scope = Filters(
        ticker="AAPL",
        form="10-Q/A",
        fy=2024,
        fp="Q1",
        include_amendments=True,
        as_of=date(2024, 1, 9),
    )
    assert exclusions(filing, "AAPL", scope, date(2024, 1, 9)) == []
    assert exclusions(filing, "AAPL", scope, date(2024, 1, 8)) == ["availability"]
    wrong = scope.model_copy(update={"ticker": "MSFT", "fp": "FY", "include_amendments": False})
    assert exclusions(filing, "AAPL", wrong, date(2024, 1, 11)) == ["ticker", "fp", "amendment"]


def test_lexical_modes_are_bounded_and_use_terms_as_text() -> None:
    text = "Compare net earnings of A and B in FY 2025?"
    assert lexical_query(text, "strict") == text
    assert lexical_query(text, "focus") == '"net income" OR "net earnings" OR "net loss"'
    assert lexical_query("Board’s oversight | agenda", "or") == (
        '"board" OR "s" OR "oversight" OR "agenda"'
    )
    long = " ".join(f"term{i}" for i in range(250))
    assert len(long) <= MAX_QUERY_CHARS
    generated = lexical_query(long, "or")
    assert len(generated) <= MAX_QUERY_CHARS
    assert generated.endswith('"') and not generated.endswith(" OR")
    assert lexical_query("report", "focus") == '"report"'


def test_cli_lexical_experiment_preserves_explicit_scope(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parser = argparse.ArgumentParser()
    cli.add_arguments(parser)
    args = parser.parse_args(
        [
            "search",
            "--mode",
            "lexical",
            "--lexical-query",
            "focus",
            "--text",
            "Find total liabilities",
            "--ticker",
            "ABC",
            "--fy",
            "2025",
        ]
    )
    generation = postgres.Generation(
        id="a" * 64,
        corpus="b" * 64,
        manifest="c" * 64,
        profile="d" * 64,
        strategy="fixed",
        slot="sec_edgar",
    )
    monkeypatch.setattr(postgres, "active", lambda: generation)

    def search(current: postgres.Generation, filters: Filters, **kwargs: object) -> Lanes:
        assert current == generation
        assert (filters.ticker, filters.fy) == ("ABC", 2025)
        assert kwargs["text"] == '"total liabilities"'
        assert kwargs["vector"] is None
        return Lanes(dense=(), lexical=(), dense_ms=None, lexical_ms=1)

    monkeypatch.setattr(postgres, "search_lanes", search)
    store = SecStore(Cache(tmp_path / "sec"))
    monkeypatch.setattr(store, "active", lambda: SimpleNamespace(id=generation.corpus))
    assert cli._search(args, store)["status"] == "empty"
