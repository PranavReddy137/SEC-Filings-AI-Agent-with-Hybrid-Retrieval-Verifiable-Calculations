"""Run a deterministic research plan using the existing filing evidence tools."""

import re
from collections.abc import Callable, Sequence
from datetime import date
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from functools import cache
from itertools import pairwise
from typing import Literal

from cpai.contracts import Contract
from cpai.data.models import DataError, FiscalPeriod, Vintage, identifier
from cpai.retrieval import postgres
from cpai.retrieval.lexical import FILLER, WORD, lexical_query
from cpai.retrieval.model import BgeEncoder
from cpai.retrieval.search import rank
from cpai.retrieval.store import ChunkStore, evidence_batch
from cpai.sec.corpus import (
    Availability,
    Request,
    Result,
    SecSnapshot,
    SecStore,
    filing_available,
    select,
)
from cpai.sec.scope import SecFiling

from .routing import RISK_SECTION, Measure, Operation, ResearchPlan, Route
from .scope import Issue

Unit = Literal["USD", "percent", "percentage_points"]
PERCENT_PRECISION = Decimal("0.0001")
RetrievalProfile = Literal["scoped-fixed", "active"]
SCOPED_GENERATION = "0d5ff7dc37c184055a94f5836e9846dcdb524fffba04d733445102dd753e3fe0"
SCOPED_MANIFEST = "60041efafdc9dd488a1608b559333d3858914a9159ce82a0442791164ed0369e"
CYBER_RISK_QUERY = (
    "cybersecurity threats cyber incidents threat actors unauthorized access "
    "data breaches system disruption business impacts risk factors"
)
CYBER_RISK_LEXICAL = (
    '"threat actors" OR "unauthorized access" OR "security breach" OR cyberattacks '
    "OR cyberthreats OR cybersecurity"
)


def asks_cyber_risk(text: str) -> bool:
    return (
        re.search(r"\bcyber(?:security|threats?|attacks?|[ -](?:risks?|incidents?))\b", text, re.I)
        is not None
        and re.search(r"\b(?:risks?|incidents?|threats?|attacks?)\b", text, re.I) is not None
        and re.search(r"\b(?:oversight|governance|mitigat\w*|manage\w*|protect\w*)\b", text, re.I)
        is None
    )


class Operand(Contract):
    metric: str
    selection: Result


class FinancialPoint(Contract):
    id: str
    cik: str
    ticker: str
    period: FiscalPeriod
    operands: tuple[Operand, ...]
    value: Decimal | None
    unit: Unit
    formula: str | None = None
    gap: Literal["missing_operand", "nonpositive_denominator"] | None = None


class Calculation(Contract):
    overall: bool = False
    formula: str
    inputs: tuple[str, str]
    value: Decimal | None
    unit: Unit
    gap: Literal["missing_operand", "nonpositive_denominator"] | None = None


class Disclosure(Contract):
    ticker: str
    period: FiscalPeriod
    evidence: tuple[dict[str, object], ...] = ()
    gap: (
        Literal[
            "unavailable_at_cutoff", "unlinked_amendment", "no_evidence", "retrieval_unavailable"
        ]
        | None
    ) = None


class ResearchResult(Contract):
    snapshot: str
    data_kind: Literal["sec_edgar", "synthetic_sec_fixture"]
    route: Route
    issue: Issue | None
    operation: Operation
    as_of: date
    availability: Availability
    vintage: Vintage
    effective_cutoff: date
    status: Literal["answered", "evidence_only", "partial", "abstained", "clarification_required"]
    financial: tuple[FinancialPoint, ...] = ()
    calculations: tuple[Calculation, ...] = ()
    disclosures: tuple[Disclosure, ...] = ()


DisclosureSearch = Callable[[str, SecFiling, date], tuple[dict[str, object], ...]]


def local_disclosure_search(
    store: SecStore,
    snapshot: SecSnapshot,
    profile: RetrievalProfile = "active",
    *,
    recovery: bool = False,
) -> DisclosureSearch:
    @cache
    def settings(text: str) -> tuple[postgres.Generation, Sequence[float]]:
        generation = postgres.active(snapshot.source_kind)
        if generation.corpus != snapshot.id:
            raise DataError("retrieval_active_corpus_mismatch")
        if profile == "scoped-fixed":
            if snapshot.source_kind != "sec_edgar":
                raise DataError("retrieval_fixed_snapshot_unavailable")
            generation = generation.model_copy(
                update={
                    "id": SCOPED_GENERATION,
                    "manifest": SCOPED_MANIFEST,
                    "strategy": "fixed",
                }
            )
        encoder = BgeEncoder()
        if generation.profile != encoder.profile:
            raise DataError("retrieval_embedding_profile_mismatch")
        return generation, encoder.encode([text], is_query=True)[0]

    documents = {doc.accession: doc for doc in snapshot.documents}

    def search(text: str, filing: SecFiling, cutoff: date) -> tuple[dict[str, object], ...]:
        if recovery and profile == "scoped-fixed" and RISK_SECTION.search(text):
            return scoped_section_recovery(store, snapshot, filing, text)
        cyber_risk = profile == "scoped-fixed" and asks_cyber_risk(text)
        generation, vector = settings(CYBER_RISK_QUERY if cyber_risk else text)
        filters = postgres.Filters(accession=filing.accession, as_of=cutoff)
        search_text = (
            CYBER_RISK_LEXICAL
            if cyber_risk
            else lexical_query(text, "focus")
            if profile == "scoped-fixed"
            else text
        )
        hits = rank(
            postgres.search_lanes(
                generation,
                filters,
                text=search_text,
                vector=vector,
                top=100 if profile == "scoped-fixed" else 40,
            ),
            "hybrid",
        )
        risk_section = cyber_risk or (recovery and "risk" in text.lower())
        if risk_section:
            hits.sort(key=lambda row: row.hit.chunk.item != "ITEM 1A")
        # Use the sealed lanes with more room for the requested filing section on recovery.
        head = hits[:24] if recovery else hits[:10] if profile == "scoped-fixed" else hits[:3]
        chunks = [row.hit.chunk for row in head]
        if not chunks:
            return ()
        resolved = evidence_batch(
            store, snapshot, documents[filing.accession], chunks, surrounding=360
        )
        return tuple(
            {
                "chunk_id": chunk.id,
                "generation": generation.id,
                "item": chunk.item,
                "headings": chunk.headings,
                "rrf_score": row.rrf_score,
                **resolved[chunk.id],
            }
            for row, chunk in zip(head, chunks, strict=True)
        )

    return search


def scoped_section_recovery(
    store: SecStore, snapshot: SecSnapshot, filing: SecFiling, text: str
) -> tuple[dict[str, object], ...]:
    """Rank existing sealed windows in the one explicitly requested risk section."""
    chunks = ChunkStore()
    manifest = chunks.manifest(SCOPED_MANIFEST)
    if manifest.corpus != snapshot.id:
        raise DataError("retrieval_active_corpus_mismatch")
    ref = next(doc for doc in snapshot.documents if doc.accession == filing.accession)
    receipt = next(item for item in manifest.documents if item.accession == filing.accession)
    issuer = next(issuer for issuer in snapshot.acquisition.issuers if issuer.cik == filing.cik)
    stop = (
        FILLER
        | set(WORD.findall(issuer.name.lower()))
        | {
            issuer.ticker.lower(),
            "can",
            "could",
            "from",
            "its",
            "the",
            "and",
            "for",
            "explain",
        }
    )
    query = {w[:7] for w in WORD.findall(text.lower()) if w not in stop and w.isalpha()}
    ranked = []
    for chunk in chunks.load(receipt).chunks:
        if chunk.item != "ITEM 1A":
            continue
        overlap = query & {word[:7] for word in WORD.findall(chunk.text.lower())}
        if overlap:
            ranked.append((len(overlap), chunk))
    ranked.sort(key=lambda row: (-row[0], row[1].order))
    top = [chunk for _, chunk in ranked[:12]]
    resolved = evidence_batch(store, snapshot, ref, top, surrounding=360)
    return tuple(
        {
            **resolved[chunk.id],
            "chunk_id": chunk.id,
            "generation": SCOPED_GENERATION,
            "item": chunk.item,
            "headings": chunk.headings,
        }
        for chunk in top
    )


def _financial_point(
    store: SecStore,
    snapshot: SecSnapshot,
    plan: ResearchPlan,
    measure: Measure,
    filing: SecFiling,
    ticker: str,
    check: Callable[[], None],
    period: FiscalPeriod,
) -> FinancialPoint:
    keys = measure.keys
    operands = []
    for metric in keys:
        check()
        request = Request(
            cik=filing.cik,
            metric=metric,
            period=period,
            as_of=plan.as_of,
            availability=plan.availability,
            vintage=plan.vintage,
        )
        operands.append(Operand(metric=metric, selection=select(store, snapshot, request)))

    value, gap = point_value(tuple(operands), measure)
    return FinancialPoint(
        id=identifier(
            "cpai-financial-point-v1",
            snapshot.id,
            filing.accession,
            keys,
            period.model_dump(mode="json"),
            plan.as_of.isoformat(),
            plan.availability,
            plan.vintage,
        ),
        cik=filing.cik,
        period=period,
        ticker=ticker,
        operands=tuple(operands),
        value=value,
        gap=gap,
        unit="percent" if measure.denominator else "USD",
        formula=f"{measure.numerator} / {measure.denominator} × 100"
        if measure.denominator
        else None,
    )


def point_value(
    operands: tuple[Operand, ...], measure: Measure
) -> tuple[Decimal | None, Literal["missing_operand", "nonpositive_denominator"] | None]:
    value = operands[0].selection.value
    if value is None or any(operand.selection.value is None for operand in operands):
        return None, "missing_operand"
    if not measure.denominator:
        return value, None
    denominator = operands[1].selection.value
    assert denominator is not None
    if denominator <= 0:
        return None, "nonpositive_denominator"
    with localcontext() as ctx:
        ctx.prec = 50
        return (
            (value / denominator * 100).quantize(PERCENT_PRECISION, rounding=ROUND_HALF_EVEN),
            None,
        )


def calculate(plan: ResearchPlan, points: tuple[FinancialPoint, ...]) -> tuple[Calculation, ...]:
    if plan.operation not in ("compare", "difference", "growth"):
        return ()
    if plan.second_measure:
        return tuple(
            calc
            for measure in plan.measures
            for calc in calculate(
                plan.model_copy(update={"second_measure": None, "measure": measure}),
                tuple(p for p in points if tuple(o.metric for o in p.operands) == measure.keys),
            )
        )
    by_issuer = {point.cik for point in points}
    growth = plan.operation == "growth"
    if growth or len(by_issuer) == 1:
        pairs: list[tuple[FinancialPoint, FinancialPoint, bool]] = []
        for cik in sorted(by_issuer):
            series = sorted(
                (point for point in points if point.cik == cik),
                key=lambda point: point.period.end,
            )
            pairs.extend((first, second, False) for first, second in pairwise(series))
            if len(series) >= 3:
                pairs.append((series[0], series[-1], True))
    else:
        by_period: dict[tuple[int, str], list[FinancialPoint]] = {}
        for point in points:
            period = point.period
            by_period.setdefault((period.fy, period.fp), []).append(point)
        pairs = [(group[0], group[1], False) for group in by_period.values() if len(group) == 2]
    results = []
    for prior, current, overall in pairs:
        a, b = prior.value, current.value
        gap: Literal["missing_operand", "nonpositive_denominator"] | None = None
        value = None
        if a is None or b is None:
            gap = "missing_operand"
        elif growth and a <= 0:
            gap = "nonpositive_denominator"
        else:
            with localcontext() as ctx:
                ctx.prec = 50
                value = (
                    ((b - a) / a * 100).quantize(PERCENT_PRECISION, rounding=ROUND_HALF_EVEN)
                    if growth
                    else b - a
                )
        results.append(
            Calculation(
                overall=overall,
                formula="(second − first) / first × 100" if growth else "second − first",
                inputs=(prior.id, current.id),
                value=value,
                gap=gap,
                unit="percent"
                if growth
                else "percentage_points"
                if current.unit == "percent"
                else "USD",
            )
        )
    return tuple(results)


def execute_research(
    store: SecStore,
    snapshot: SecSnapshot,
    plan: ResearchPlan,
    search: DisclosureSearch,
    *,
    check: Callable[[], None] = lambda: None,
) -> ResearchResult:
    cutoff = min(plan.as_of, snapshot.acquisition.coverage_through)
    base = ResearchResult(
        snapshot=snapshot.id,
        data_kind=snapshot.source_kind,
        as_of=plan.as_of,
        effective_cutoff=cutoff,
        status="abstained",
        route=plan.route,
        issue=plan.issue,
        operation=plan.operation,
        availability=plan.availability,
        vintage=plan.vintage,
    )
    if plan.route == "clarify":
        return base.model_copy(update={"status": "clarification_required"})
    if plan.route == "abstain":
        return base
    if not set(plan.filings) <= set(snapshot.acquisition.filings):
        raise DataError("research_plan_outside_snapshot")
    tickers = {issuer.cik: issuer.ticker for issuer in snapshot.acquisition.issuers}
    filings = {filing.accession: filing for filing in plan.filings}
    measures = {measure.keys: measure for measure in plan.measures}
    financial = tuple(
        _financial_point(
            store,
            snapshot,
            plan,
            measures[o.metrics],
            filings[o.accession],
            o.ticker,
            check,
            o.period,
        )
        for o in plan.obligations
        if o.kind == "financial" and o.accession and o.ticker and o.period
    )
    calculations = calculate(plan, financial)
    disclosures = []
    if plan.disclosure:
        artifacts = {artifact.url: artifact for artifact in snapshot.acquisition.artifacts}

        def available(filing: SecFiling) -> bool:
            return filing_available(filing, artifacts[filing.url], cutoff, plan.availability)

        for filing in plan.filings:
            check()
            item = Disclosure(ticker=tickers[filing.cik], period=filing.reported)
            if not available(filing):
                item = item.model_copy(update={"gap": "unavailable_at_cutoff"})
            elif plan.vintage == "known_as_of" and any(
                revision.cik == filing.cik
                and revision.form.endswith("/A")
                and revision.reported.end == filing.reported.end
                and available(revision)
                for revision in snapshot.acquisition.filings
            ):
                item = item.model_copy(update={"gap": "unlinked_amendment"})
            else:
                try:
                    evidence = search(plan.disclosure, filing, cutoff)
                except (OSError, ValueError):
                    item = item.model_copy(update={"gap": "retrieval_unavailable"})
                else:
                    item = item.model_copy(
                        update={
                            "evidence": evidence,
                            "gap": None if evidence else "no_evidence",
                        }
                    )
            disclosures.append(item)
    any_point = any(point.value is not None for point in financial)
    any_passage = any(item.evidence for item in disclosures)
    status: Literal["answered", "evidence_only", "partial", "abstained"] = "abstained"
    if any_point or any_passage:
        outcomes: tuple[FinancialPoint | Calculation | Disclosure, ...] = (
            *financial,
            *calculations,
            *disclosures,
        )
        if any(item.gap for item in outcomes):
            status = "partial"
        else:
            status = "evidence_only" if disclosures else "answered"
    return base.model_copy(
        update={
            "status": status,
            "financial": financial,
            "calculations": calculations,
            "disclosures": tuple(disclosures),
        }
    )
