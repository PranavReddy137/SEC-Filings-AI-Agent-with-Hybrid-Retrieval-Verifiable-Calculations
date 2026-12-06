from datetime import date
from decimal import Decimal
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from test_retrieval_recovery import anchor

from audits.m4.dataset import Case, Dataset, check_holdout
from audits.m4.grade import grade, numerically_equal
from audits.m4.report import wilson
from audits.m4.source import Sources, matches
from cpai.agent.harness import AgentRun, RunTrace
from cpai.agent.verification import Citation, QuoteClaim
from cpai.data.models import FiscalPeriod
from cpai.retrieval.evaluation import EvidenceGroup


def test_numerical_tolerance_preserves_reported_dollars() -> None:
    assert numerically_equal(Decimal("1.00005"), Decimal("1.0000"), "percent")
    assert not numerically_equal(Decimal("1.01"), Decimal("1.00"), "USD")
    assert not numerically_equal(None, Decimal(1), "USD")


def test_compound_evidence_requires_every_anchor_in_an_edition() -> None:
    a, b, alt = (anchor(k) for k in "abc")
    group = EvidenceGroup(equivalents=((a, b), (alt,)))
    assert not matches(group, ((a.accession, a.block, 0, 4),))
    assert matches(
        group,
        ((a.accession, a.block, 0, 2), (a.accession, a.block, 2, 4), (b.accession, b.block, 0, 4)),
    )
    assert matches(group, ((alt.accession, alt.block, 0, 4),))


def test_citation_resolution_does_not_pass_an_unrelated_answer() -> None:
    a, b = (anchor(k) for k in "ab")
    case = Case(
        id="d1",
        family="test-disclosure",
        category="factual",
        facets=("narrative",),
        question="Describe company risks",
        as_of=date(2025, 1, 1),
        expected="answer",
        narrative=(EvidenceGroup(equivalents=((a,),)),),
    )
    quote = "plain citation"
    sources = MagicMock(spec=Sources)
    sources.refs = {b.accession: MagicMock(asset=b.asset)}
    url = "https://www.sec.gov/Archives/edgar/data/test.htm"
    sources.filings = {b.accession: MagicMock(url=url)}
    sources.eligible.return_value = True
    sources.span.return_value = quote
    period = FiscalPeriod(
        kind="duration", start=date(2023, 1, 1), end=date(2023, 12, 31), fy=2023, fp="FY"
    )
    cite = Citation(
        id=b.block,
        ticker="AAPL",
        period=period,
        accession=b.accession,
        url=url,
        source_digest=b.asset,
        chunk_id=b.parsed,
        block_id=b.block,
        start=b.start,
        end=b.end,
        locator=b.locator,
    )
    trace = RunTrace(
        run_id=uuid4(),
        snapshot=b.asset,
        provider_mode="mock",
        model="test",
        retrieval_profile="scoped-fixed",
        route="disclosure",
        status="answered",
        reason=None,
        tool_calls=1,
        generation_attempts=1,
        elapsed_ms=1,
        events=(),
    )
    rows = [
        {
            "accession": b.accession,
            "chunk_id": b.parsed,
            "spans": [
                {"block": a.block, "start": a.start, "end": a.end},
                {"block": b.block, "start": b.start, "end": b.end},
            ],
        }
    ]
    scored = grade(
        case,
        AgentRun(result=None, claims=(QuoteClaim(quote=quote, citation=cite),), trace=trace),
        rows,
        sources,
    )
    assert scored["retrieval_groups"] == [1, 1]
    assert scored["citations_valid"] == [1, 1]
    assert scored["citations_relevant"] == [0, 1]
    assert scored["claim_support"] == [0, 1]
    assert scored["complete"] == [0, 1]
    assert not scored["correct"]


def test_holdout_rejects_exposed_source_even_with_a_different_question() -> None:
    src = anchor("a")
    case = Case(
        id="d1",
        family="first",
        category="factual",
        facets=("narrative",),
        question="What did the filing say?",
        as_of=date(2025, 1, 1),
        expected="answer",
        narrative=(EvidenceGroup(equivalents=((src,),)),),
    )
    dev = Dataset(split="dev", corpus="e" * 64, cases=(case,))
    heldout_case = case.model_copy(
        update={"id": "h1", "family": "other", "question": "What does the report mention?"}
    )
    heldout = Dataset(split="heldout", corpus=dev.corpus, cases=(heldout_case,))
    with pytest.raises(ValueError, match="overlap"):
        check_holdout(
            dev,
            heldout,
            historical_accessions=set(),
            historical_families=set(),
            expanded_dev_accessions=set(),
        )


def test_empty_uncertainty_interval_is_not_a_zero_score() -> None:
    assert wilson(0, 0) is None
    interval = wilson(1, 1)
    assert interval is not None and 0 < interval[0] < interval[1] <= 1
