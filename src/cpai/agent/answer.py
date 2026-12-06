"""Build a readable response from independently checked claim and fact references."""

from datetime import date
from decimal import Decimal
from typing import Literal

from cpai.contracts import Contract
from cpai.data.models import Digest

from .research import Calculation, FinancialPoint
from .routing import Obligation, ResearchPlan
from .verification import Citation


class Finding(Contract):
    text: str
    obligations: tuple[str, ...]
    evidence_ids: tuple[Digest, ...]
    citation: Citation | None = None
    wording: Literal["source_rendering", "verified_paraphrase"] | None = None


class Coverage(Contract):
    obligation: Obligation
    covered: bool
    evidence_ids: tuple[Digest, ...] = ()
    gap: str | None = None


class ResearchAnswer(Contract):
    version: int = 1
    conclusion: str | None = None
    findings: tuple[Finding, ...] = ()
    highlights: tuple[Finding, ...] = ()
    coverage: tuple[Coverage, ...] = ()
    limitations: tuple[str, ...] = ()


def _amount(value: Decimal, unit: str) -> str:
    if unit == "USD":
        for divisor, scale in ((10**9, "billion"), (10**6, "million")):
            if abs(value) >= divisor:
                scaled = format(value / divisor, ",f")
                if "." in scaled:
                    scaled = scaled.rstrip("0").rstrip(".")
                return f"USD {scaled} {scale}"
        return f"USD {value:,f}"
    return f"{value:f}" + ("%" if unit == "percent" else " percentage points")


def _date(value: date) -> str:
    return f"{value:%B} {value.day}, {value.year}"


def _fiscal(point: FinancialPoint) -> str:
    period = point.period
    return f"FY{period.fy}" + (f" {period.fp}" if period.fp != "FY" else "")


def company_name(name: str) -> str:
    short = name
    for suffix in (
        " WHOLESALE CORP /NEW",
        ", INC.",
        " INC.",
        " INC",
        " CORP.",
        " CORP",
        " CORPORATION",
        " CO.",
        " & CO",
        " LTD",
        " PLC",
    ):
        if name.upper().endswith(suffix):
            short = name[: -len(suffix)]
            break
    brands = {
        "JPMORGAN CHASE": "JPMorgan Chase",
        "NVIDIA": "NVIDIA",
        "INTEL": "Intel",
        "NIKE": "Nike",
        "INTERNATIONAL BUSINESS MACHINES": "IBM",
    }
    return brands.get(short.upper(), short.title() if short.isupper() else short)


def metric_label(key: str, ratio: bool) -> str:
    if ratio:
        return {
            "operating_income": "operating margin",
            "gross_profit": "gross margin",
            "net_income": "net margin",
            "research_development": "R&D as a share of revenue",
        }[key]
    return key.replace("_", " ")


def assemble(
    plan: ResearchPlan,
    points: tuple[FinancialPoint, ...],
    calculations: tuple[Calculation, ...],
    narrative: tuple[Finding, ...],
    gaps: dict[str, str],
    names: dict[str, str],
) -> ResearchAnswer:
    names = {ticker: company_name(name) for ticker, name in names.items()}
    findings = []
    by_point: dict[Digest, tuple[FinancialPoint, Finding]] = {}
    by_obligation = {
        (o.ticker, o.period, o.metrics): o for o in plan.obligations if o.kind == "financial"
    }
    for point in points:
        obligation = by_obligation.get(
            (point.ticker, point.period, tuple(o.metric for o in point.operands))
        )
        if point.value is None or obligation is None:
            continue
        period = point.period
        label = metric_label(point.operands[0].metric, bool(point.formula))
        dates = (
            f"{_date(period.start)} through {_date(period.end)}"
            if period.start is not None
            else f"as of {_date(period.end)}"
        )
        fiscal = _fiscal(point)
        ids = tuple(
            dict.fromkeys(
                block.id for operand in point.operands for block in operand.selection.evidence
            )
        )
        finding = Finding(
            text=f"{names[point.ticker]} {'had' if point.formula else 'reported'} "
            f"{label} of {_amount(point.value, point.unit)} "
            f"for {fiscal} ({dates}).",
            obligations=(obligation.id,),
            evidence_ids=ids,
        )
        by_point[point.id] = (point, finding)
        findings.append(finding)

    calc_obligations = {o.metrics: o.id for o in plan.obligations if o.kind == "calculation"}
    calculated: list[Finding] = []
    overall: list[Finding] = []
    for calculation in calculations:
        if calculation.value is None or any(key not in by_point for key in calculation.inputs):
            continue
        (first, a), (second, b) = (by_point[key] for key in calculation.inputs)
        value = calculation.value
        keys = tuple(o.metric for o in first.operands)
        metric = metric_label(keys[0], bool(first.formula))
        if first.ticker != second.ticker:
            leader, follower = (second, first) if value > 0 else (first, second)
            text = (
                f"{names[leader.ticker]} led {names[follower.ticker]} "
                f"by {_amount(abs(value), calculation.unit)} "
                f"on {metric} in {_fiscal(leader)}."
                if value
                else f"{names[first.ticker]} and {names[second.ticker]} reported the same {metric}."
            )
        else:
            change = ("rose" if value > 0 else "fell") if value else "was unchanged"
            delta = f" by {_amount(abs(value), calculation.unit)}" if value else ""
            text = (
                f"{names[first.ticker]}'s {metric} {change}{delta} "
                f"from {_date(first.period.end)} to {_date(second.period.end)}."
            )
        target = overall if calculation.overall else calculated
        target.append(
            Finding(
                text=text,
                obligations=(calc_obligations[keys],),
                evidence_ids=tuple(dict.fromkeys((*a.evidence_ids, *b.evidence_ids))),
            )
        )

    highlights = [*(overall or calculated or findings), *narrative]
    findings = [*overall, *calculated, *findings, *narrative]
    coverage = []
    for obligation in plan.obligations:
        ids = tuple(
            dict.fromkeys(
                key
                for finding in findings
                if obligation.id in finding.obligations
                for key in finding.evidence_ids
            )
        )
        coverage.append(
            Coverage(
                obligation=obligation,
                covered=bool(ids) and obligation.id not in gaps,
                evidence_ids=ids,
                gap=gaps.get(obligation.id) or (None if ids else "missing_support"),
            )
        )
    limitations = tuple(dict.fromkeys(c.gap for c in coverage if c.gap))
    return ResearchAnswer(
        conclusion=" ".join(f.text for f in highlights) or None,
        highlights=tuple(highlights),
        findings=tuple(findings),
        coverage=tuple(coverage),
        limitations=limitations,
    )
