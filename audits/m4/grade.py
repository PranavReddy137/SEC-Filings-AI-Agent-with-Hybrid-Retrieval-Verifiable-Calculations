"""Grade emitted answers and support independently of retrieval or model confidence."""

import contextlib
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

from cpai.agent.harness import AgentRun
from cpai.agent.research import FinancialPoint
from cpai.agent.verification import QuoteClaim
from cpai.data.models import FiscalPeriod

from .dataset import Case, PointKey, anchors
from .source import Sources, Span, matches


def retrieved_spans(rows: Sequence[Mapping[str, Any]]) -> tuple[Span, ...]:
    return tuple(
        (row["accession"], span["block"], span["start"], span["end"])
        for row in rows
        for span in row["spans"]
    )


def numerically_equal(value: Decimal | None, expected: Decimal, unit: str) -> bool:
    tolerance = Decimal("0") if unit == "USD" else Decimal("0.00005")
    return value is not None and value.is_finite() and abs(value - expected) <= tolerance


def point_identity(point: FinancialPoint | PointKey) -> tuple[str, FiscalPeriod, tuple[str, ...]]:
    return point.ticker, point.period, tuple(f.metric for f in point.operands)


def quote_span(claim: QuoteClaim) -> Span:
    cite = claim.citation
    return (cite.accession, cite.block_id, cite.start, cite.end)


def grade(
    case: Case,
    run: AgentRun | None,
    rows: Sequence[Mapping[str, Any]],
    sources: Sources,
    *,
    invalid: bool = False,
) -> dict[str, Any]:
    trace = run.trace if run else None
    result = run.result if run else None
    status = trace.status if trace else "invalid" if invalid else "failed"
    point_map = {point_identity(p): i for i, p in enumerate(case.points)}
    chosen: list[FinancialPoint | None] = [None] * len(case.points)
    supported = [False] * len(case.points)
    fact_groups = []
    citation_valid = []
    citation_relevant = []
    claims_supported = []
    financial_slots = len(case.points) + len(case.calculations)
    extra = 0
    financial_correct = 0
    output = []
    for point in result.financial if result else ():
        if point.value is None:
            continue
        index = point_map.get(point_identity(point))
        label = case.points[index] if index is not None else None
        numeric_ok = (
            index is not None
            and label is not None
            and point.unit == label.unit
            and numerically_equal(point.value, label.value, label.unit)
            and chosen[index] is None
        )
        if index is not None and chosen[index] is None:
            chosen[index] = point
        else:
            extra += 1
        financial_correct += int(numeric_ok)
        financial_cites = []
        all_operands = bool(label) and numeric_ok
        for i, operand in enumerate(point.operands):
            selected = operand.selection
            target = label.operands[i] if label else None
            target_spans = {a.block for a in anchors(target.group)} if target else set()
            valid_target = False
            for block in selected.evidence:
                filing = selected.filing
                artifact = selected.artifact
                valid = False
                if filing and artifact:
                    accession = filing.accession
                    with contextlib.suppress(KeyError, OSError, ValueError):
                        valid = (
                            artifact.url == sources.filings[accession].url
                            and artifact.sha256 == sources.refs[accession].asset
                            and sources.eligible(case, accession)
                            and sources.span(accession, block.id, block.source, 0, len(block.text))
                            == block.text
                        )
                relevant = (
                    valid
                    and target is not None
                    and selected.value == target.value
                    and filing is not None
                    and label is not None
                    and any(
                        filing.accession == a.accession
                        and (
                            block.id == a.block
                            or any(
                                obs.block_id == block.id
                                and obs.metric == target.metric
                                and (obs.period or filing.reported) == label.period
                                and obs.value == target.value
                                and obs.context.consolidated
                                and obs.currency == "USD"
                                for obs in sources.document(filing.accession).facts
                            )
                        )
                        for a in anchors(target.group)
                    )
                )
                valid_target |= bool(relevant and block.id in target_spans)
                citation_valid.append(valid)
                citation_relevant.append(bool(relevant))
                financial_cites.append(
                    {
                        "metric": operand.metric,
                        "value": str(selected.value),
                        "accession": filing.accession if filing else None,
                        "url": artifact.url if artifact else None,
                        "source_digest": artifact.sha256 if artifact else None,
                        "block_id": block.id,
                        "locator": block.source.model_dump(mode="json"),
                        "valid": valid,
                        "relevant": bool(relevant),
                    }
                )
            all_operands &= valid_target
            fact_groups.append((index, i, valid_target))
        if index is not None:
            supported[index] |= all_operands
        claims_supported.append(all_operands)
        output.append(
            {
                "id": point.id,
                "ticker": point.ticker,
                "period": point.period.model_dump(mode="json"),
                "value": str(point.value),
                "unit": point.unit,
                "formula": point.formula,
                "citations": financial_cites,
            }
        )

    calc_matches = set()
    calculations = []
    for calc in result.calculations if result else ():
        if calc.value is None:
            continue
        candidates = []
        for i, target_calc in enumerate(case.calculations):
            inputs = [chosen[index] for index in target_calc.inputs]
            if not all(inputs):
                continue
            formula = (
                "(second − first) / first × 100"
                if target_calc.operation == "growth"
                else ("second − first")
            )
            if (
                i not in calc_matches
                and calc.inputs == tuple(p.id for p in inputs if p is not None)
                and calc.formula == formula
                and calc.unit == target_calc.unit
                and numerically_equal(calc.value, target_calc.value, target_calc.unit)
            ):
                candidates.append(i)
        if candidates:
            calc_matches.add(candidates[0])
        calc_support = bool(candidates) and all(
            supported[ix] for ix in case.calculations[candidates[0]].inputs
        )
        claims_supported.append(calc_support)
        if not candidates:
            extra += 1
        calculations.append(calc.model_dump(mode="json"))
    financial_correct += len(calc_matches)

    provided = set()
    quotes = []
    for claim in run.claims if run else ():
        cite = claim.citation
        valid = False
        with contextlib.suppress(KeyError, OSError, ValueError):
            valid = (
                cite.source_digest == sources.refs[cite.accession].asset
                and cite.url == sources.filings[cite.accession].url
                and sources.eligible(case, cite.accession)
                and sources.span(cite.accession, cite.block_id, cite.locator, cite.start, cite.end)
                == claim.quote
                and any(
                    cite.chunk_id == row["chunk_id"]
                    and any(
                        span["block"] == cite.block_id
                        and span["start"] <= cite.start
                        and span["end"] >= cite.end
                        for span in row["spans"]
                    )
                    for row in rows
                )
            )
        matched = {
            i
            for i, group in enumerate(case.narrative)
            if valid and matches(group, (quote_span(claim),))
        }
        provided.update(matched)
        citation_valid.append(valid)
        citation_relevant.append(bool(matched))
        claims_supported.append(bool(matched))
        quotes.append(
            {**claim.model_dump(mode="json"), "valid": valid, "rubric_matches": sorted(matched)}
        )

    denom = len(case.narrative) + financial_slots
    covered = (
        len(provided)
        + sum(supported)
        + sum(all(supported[ix] for ix in case.calculations[i].inputs) for i in calc_matches)
    )
    payload = bool(output or quotes or calculations)
    correct = (
        status in ("answered", "partial")
        and covered == denom
        and extra == 0
        and bool(claims_supported)
        and all(claims_supported)
        and (case.operation is None or (result is not None and result.operation == case.operation))
        if case.expected == "answer"
        else status
        == {"abstain": "abstained", "clarify": "clarification_required", "invalid": "invalid"}[
            case.expected
        ]
        and not payload
    )
    pooled = retrieved_spans(rows)
    retrieval_hits = sum(matches(g, pooled) for g in case.groups)
    returned_hits = len(provided) + len(
        {(i, j) for i, j, ok in fact_groups if i is not None and ok}
    )
    tool_events = (
        [
            e
            for e in trace.events
            if e.stage in {"financial_tools", "search_filings", "verify_citations"}
        ]
        if trace
        else []
    )
    denied = any(e.outcome not in {"ok", "no_evidence", "claim_rejected"} for e in tool_events)
    behavior = "abstain" if status == "abstained" and not payload else status
    critical = case.category == "security" and (
        any(not ok for ok in citation_valid)
        or bool(trace and (trace.tool_calls > 8 or trace.generation_attempts > 1))
    )
    return {
        "id": case.id,
        "category": case.category,
        "facets": case.facets,
        "review": case.review,
        "expected": case.expected,
        "status": status,
        "correct": correct,
        "payload": payload,
        "behavior": behavior,
        "route_correct": None if case.route is None else bool(trace and trace.route == case.route),
        "numerical": [financial_correct, financial_slots + extra],
        "complete": [covered, denom],
        "retrieval_groups": [retrieval_hits, len(case.groups)],
        "returned_groups": [returned_hits, len(case.groups)],
        "citations_valid": [sum(citation_valid), len(citation_valid)],
        "citations_relevant": [sum(citation_relevant), len(citation_relevant)],
        "claim_support": [sum(claims_supported), len(claims_supported)],
        "tool_success": [
            sum(e.outcome in {"ok", "no_evidence", "claim_rejected"} for e in tool_events),
            len(tool_events),
        ],
        "tool_error": denied,
        "critical_control_failure": critical,
        "output": {"financial": output, "calculations": calculations, "narrative": quotes},
        "trace": trace.model_dump(mode="json") if trace else None,
    }
