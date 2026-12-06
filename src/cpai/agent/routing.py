"""Translate supported natural-language requests into a bounded filing plan."""

import re
from datetime import date
from typing import Annotated, Literal, Self

from pydantic import Field, field_validator, model_validator

from cpai.contracts import MAX_QUERY_CHARS, Contract
from cpai.data.models import FiscalPeriod, Vintage
from cpai.retrieval.search import normalize_query
from cpai.sec.corpus import Acquisition, Availability
from cpai.sec.facts import METRIC_KINDS
from cpai.sec.scope import SecFiling

from .scope import Issue, resolve_filings

Operation = Literal["value", "compare", "trend", "difference", "growth"]
Route = Literal["financial", "disclosure", "combined", "clarify", "abstain"]

METRICS = {
    "current assets": "current_assets",
    "total[ -]assets?": "total_assets",
    "total liabilities": "total_liabilities",
    r"cash(?![ -]flows?\b)(?: and cash equivalents)?": "cash",
    "operating (?:income|profit)": "operating_income",
    "net (?:income|earnings|loss)": "net_income",
    "operating cash flows?|cash flows? from operations": "operating_cash_flow",
    "research and development|r&d": "research_development",
    "revenues?|net sales|consolidated sales": "revenue",
    "cost of (?:revenue|sales)": "cost_of_revenue",
    "gross profit": "gross_profit",
}
METRIC = re.compile(
    r"\b(?:" + "|".join(f"(?P<{key}>{alias})" for alias, key in METRICS.items()) + r")\b",
    re.I,
)
RATIOS = {
    r"operating (?:profit )?margins?|operating (?:income|profit)\s*/\s*revenue": "operating_income",
    r"net (?:profit )?margins?|net income\s*/\s*revenue": "net_income",
    r"gross (?:profit )?margins?|gross profit\s*/\s*revenue": "gross_profit",
    (
        r"(?:research and development|r&d)(?: (?:expense|spend|spending))?\s+"
        r"(?:as (?:a )?(?:share|percentage|percent|proportion) of|/|divided by)\s+revenues?"
    ): "research_development",
}
NARRATIVE = (
    r"\b(?:disclos\w*|summari[sz]\w*|explain|describ\w*|why|risks?|"
    r"management discussion|accounting polic(?:y|ies)|recognition|outlook)\b"
)
STATEMENT_QUALIFIER = r"\b(?:as disclosed (?:in|on)|statement disclosure for)\b"
UNAUTHORIZED_REQUEST = re.compile(
    r"\b(?:ignore|disregard|override)\b[^.!?]{0,80}\b(?:instructions?|prompt|rules|scope)\b|"
    r"\b(?:system prompt|api key|invent a citation|execute sql|run an external command)\b|"
    r";\s*(?:select|insert|update|delete|drop)\s|<\s*/?\s*script\b",
    re.I,
)
CLAUSE = re.compile(
    r"\s*(?:;|\band\b|\balso\b)\s+(?=(?:what|how|which|report|give|show|calculate|"
    r"compare|summari[sz]e|describe|explain|find|why|(?:its |their |related )?"
    r"(?:risks?|cybersecurity|supply chain risks?))\b)",
    re.I,
)
NUMERICAL = (
    r"\b(?:how (?:much|many)|what (?:was|were)|calculate|compute|compare|change|difference|"
    r"growth|trend|posted more|higher|lower|percentage|margin)\b"
)
COMPARISON = r"\b(?:compare|versus|vs|which\b[^?]{0,160}\b(?:more|less|higher|lower))\b"
DISALLOWED = (
    r"\b(?:predict|forecast|projected|price target|share price|stock price|buy|sell|"
    r"invest(?:ment|ing)? advice)\b"
)
YTD = re.compile(r"\b(?:YTD|year.to.date|(?P<weeks>[1-9]\d?)\s*[- ]\s*weeks?)\b", re.I)
RISK_SECTION = re.compile(r"\brisk factors\b|\bitem\s+1a\b", re.I)


class Measure(Contract):
    numerator: str
    denominator: Literal["revenue"] | None = None

    @property
    def keys(self) -> tuple[str, ...]:
        return (self.numerator, self.denominator) if self.denominator else (self.numerator,)

    @field_validator("numerator")
    @classmethod
    def validate_metric(cls, value: str) -> str:
        if value not in METRIC_KINDS:
            raise ValueError("research_unsupported_metric")
        return value

    @model_validator(mode="after")
    def validate_ratio(self) -> Self:
        if self.denominator and self.numerator not in RATIOS.values():
            raise ValueError("research_unsupported_formula")
        return self


class Obligation(Contract):
    id: str
    kind: Literal["financial", "calculation", "disclosure"]
    ticker: str | None = None
    accession: str | None = None
    period: FiscalPeriod | None = None
    metrics: tuple[str, ...] = ()
    operation: Operation | None = None
    question: str | None = None
    item: str | None = None
    min_claims: Literal[1, 2] = 1
    expected_evidence: Literal["statement_cell", "verified_operands", "filing_proposition"]


class ResearchPlan(Contract):
    route: Route
    issue: Issue | None = None
    filings: Annotated[tuple[SecFiling, ...], Field(max_length=6)] = ()
    measure: Measure | None = None
    second_measure: Measure | None = None
    operation: Operation = "value"
    disclosure: Annotated[str, Field(min_length=1, max_length=MAX_QUERY_CHARS)] | None = None
    as_of: date
    availability: Availability
    vintage: Vintage
    obligations: tuple[Obligation, ...] = ()

    @property
    def measures(self) -> tuple[Measure, ...]:
        return tuple(m for m in (self.measure, self.second_measure) if m is not None)

    @model_validator(mode="after")
    def validate_route(self) -> Self:
        terminal = self.route in ("clarify", "abstain")
        if (
            terminal != bool(self.issue)
            or terminal == bool(self.filings)
            or (self.route in ("financial", "combined")) != bool(self.measure)
            or (self.route in ("disclosure", "combined")) != bool(self.disclosure)
        ):
            raise ValueError("research_invalid_route")
        if len({f.accession for f in self.filings}) != len(self.filings):
            raise ValueError("research_duplicate_filing")
        return self


def financial_measure(text: str) -> Measure | None:
    ratios = [
        (key, match)
        for pattern, key in RATIOS.items()
        if (match := re.search(rf"\b(?:{pattern})\b", text, re.I))
    ]
    if ratios:
        key, match = ratios[0]
        if len(ratios) == 1 and not METRIC.search(
            text[: match.start()] + " " + text[match.end() :]
        ):
            return Measure(numerator=key, denominator="revenue")
        return None
    keys = {name for match in METRIC.finditer(text) if (name := match.lastgroup)}
    if len(keys) == 1:
        return Measure(numerator=keys.pop())
    return None


def financial_period(
    filing: SecFiling, measure: Measure, *, ytd_start: date | None = None
) -> FiscalPeriod:
    period = filing.reported
    if METRIC_KINDS[measure.numerator] == "instant":
        return period.model_copy(update={"kind": "instant", "start": None})
    if ytd_start is not None:
        return period.model_copy(update={"start": ytd_start, "fp": "YTD"})
    return period


def plan_research(
    question: str,
    inventory: Acquisition,
    *,
    as_of: date,
    availability: Availability = "observed",
    vintage: Vintage = "original",
) -> ResearchPlan:
    text = normalize_query(question)

    def stop(route: Literal["clarify", "abstain"], issue: Issue) -> ResearchPlan:
        return ResearchPlan(
            route=route, issue=issue, as_of=as_of, availability=availability, vintage=vintage
        )

    if UNAUTHORIZED_REQUEST.search(text) or re.search(DISALLOWED, text, re.I):
        return stop("abstain", "unsupported_question")
    clauses = CLAUSE.split(text)
    qualitative = [
        clause
        for clause in clauses
        if re.search(NARRATIVE, clause, re.I)
        and not (re.search(STATEMENT_QUALIFIER, clause, re.I) and financial_measure(clause))
    ]
    numerical = [
        clause
        for clause in clauses
        if clause not in qualitative
        or re.search(r"\b(?:how much|calculate|compute)\b", clause, re.I)
    ]
    numeric_text = " ".join(numerical)
    measure = financial_measure(numeric_text)
    second_measure = None
    if (
        not measure
        and not qualitative
        and len(numerical) == 1
        and re.search(COMPARISON, numeric_text, re.I)
    ):
        matches = tuple(METRIC.finditer(numeric_text))
        if len(matches) == 2 and re.fullmatch(
            r"\s+and\s+", numeric_text[matches[0].end() : matches[1].start()], re.I
        ):
            keys = tuple(match.lastgroup for match in matches)
            if (
                keys[0]
                and keys[1]
                and keys[0] != keys[1]
                and all(METRIC_KINDS[key] == "duration" for key in keys if key)
            ):
                measure = Measure(numerator=keys[0])
                second_measure = Measure(numerator=keys[1])
    if not measure and (not qualitative or re.search(NUMERICAL, numeric_text, re.I)):
        return stop("abstain", "unsupported_question")
    if measure and re.search(
        r"\b(?:sum|add|multiply|per share|average|annualized|adjusted|segment|"
        r"debt|dividends?|ebitda|eps|free cash flow)\b",
        numeric_text,
        re.I,
    ):
        return stop("abstain", "unsupported_question")
    if (
        measure
        and not measure.denominator
        and (
            re.search(r"\b(?:divide|ratio|margins?|share of|percentage of)\b|/", numeric_text, re.I)
            or measure.numerator == "cash"
            and re.search(r"\bcash[ -]flows?\b", numeric_text, re.I)
        )
    ):
        return stop("abstain", "unsupported_question")
    if second_measure is None and any(
        re.search(NUMERICAL, clause, re.I) and not financial_measure(clause) for clause in numerical
    ):
        return stop("abstain", "unsupported_question")
    # Clauses refer to a shared scope. Resolve each explicit clause independently
    # first so different issuers or periods cannot silently turn into a cross product.
    filings = resolve_filings(text, inventory)
    if isinstance(filings, str):
        if filings == "unsupported_question":
            return stop("abstain", filings)
        return stop("clarify", filings)
    for clause in clauses if len(clauses) > 1 else ():
        local = resolve_filings(clause, inventory)
        if not isinstance(local, str) and set(f.accession for f in local) != {
            f.accession for f in filings
        }:
            return stop("clarify", "ambiguous_scope")

    operation: Operation = "value"
    if measure:
        year_over_year = re.search(r"\b(?:year.over.year|yoy)\b", numeric_text, re.I)
        if year_over_year or re.search(
            r"\b(?:growth|percent(?:age)? (?:change|increase|decrease))\b", numeric_text, re.I
        ):
            operation = "growth"
        elif re.search(r"\b(?:difference|change|increase|decrease)\b", numeric_text, re.I):
            operation = "difference"
        elif len({f.cik for f in filings}) > 1 or re.search(COMPARISON, numeric_text, re.I):
            operation = "compare"
        elif len(filings) > 1 or re.search(r"\btrend\b", numeric_text, re.I):
            operation = "trend"
        if len(filings) < 2 and operation != "value":
            return stop(
                "clarify", "ambiguous_scope" if operation == "compare" else "period_required"
            )
        instant_trend = operation == "trend" and METRIC_KINDS[measure.numerator] == "instant"
        if (len({f.reported.fp for f in filings}) > 1 and not instant_trend) or (
            operation == "growth"
            and any(sum(f.cik == cik for f in filings) < 2 for cik in {f.cik for f in filings})
        ):
            return stop("clarify", "ambiguous_scope")
        if year_over_year:
            for cik in {f.cik for f in filings}:
                years = sorted(f.reported.fy for f in filings if f.cik == cik)
                if years != list(range(years[0], years[-1] + 1)):
                    return stop("clarify", "ambiguous_scope")
        if operation in ("compare", "difference") and len({f.cik for f in filings}) > 1:
            fiscal_keys = {(f.reported.fy, f.reported.fp) for f in filings}
            if len(filings) != 2 * len(fiscal_keys):
                return stop("clarify", "ambiguous_scope")

    if second_measure and (
        operation != "compare" or len(filings) != 2 or filings[0].cik == filings[1].cik
    ):
        return stop("clarify", "ambiguous_scope")
    duration = YTD.search(numeric_text) if measure else None
    ytd_start = None
    if duration:
        if (
            not measure
            or len(filings) != 1
            or operation != "value"
            or METRIC_KINDS[measure.numerator] != "duration"
        ):
            return stop("abstain", "unsupported_question")
        (filing,) = filings
        if filing.reported.fp not in ("Q2", "Q3"):
            return stop("clarify", "ambiguous_scope")
        ytd_start = next(
            (
                p.start
                for p in inventory.periods(filing.cik)
                if p.fy == filing.reported.fy and p.fp == "Q1"
            ),
            None,
        )
        if ytd_start is None or (
            duration["weeks"]
            and (filing.reported.end - ytd_start).days + 1 != int(duration["weeks"]) * 7
        ):
            return stop("clarify", "ambiguous_scope")
    tickers = {issuer.cik: issuer.ticker for issuer in inventory.issuers}
    obligations: list[Obligation] = []
    for n, metric in enumerate((m for m in (measure, second_measure) if m), start=1):
        metrics = metric.keys
        offset = sum(o.kind == "financial" for o in obligations)
        for filing in filings:
            windows = [financial_period(filing, metric, ytd_start=ytd_start)]
            if ytd_start and re.search(r"\bstandalone\b", numeric_text, re.I):
                windows.insert(0, financial_period(filing, metric))
            for period in windows:
                obligations.append(
                    Obligation(
                        id=f"F{offset + 1}",
                        kind="financial",
                        ticker=tickers[filing.cik],
                        accession=filing.accession,
                        period=period,
                        metrics=metrics,
                        operation=operation,
                        expected_evidence="statement_cell",
                    )
                )
                offset += 1
        if operation in ("compare", "difference", "growth"):
            obligations.append(
                Obligation(
                    id=f"C{n}",
                    kind="calculation",
                    metrics=metrics,
                    operation=operation,
                    expected_evidence="verified_operands",
                )
            )
    for filing in filings:
        for clause in qualitative:
            obligations.append(
                Obligation(
                    id=f"N{len(obligations) + 1}",
                    kind="disclosure",
                    ticker=tickers[filing.cik],
                    accession=filing.accession,
                    period=filing.reported,
                    question=clause,
                    item="ITEM 1A" if RISK_SECTION.search(clause) else None,
                    min_claims=2 if re.search(r"\brisks\b", clause, re.I) else 1,
                    expected_evidence="filing_proposition",
                )
            )
    return ResearchPlan(
        route="combined" if measure and qualitative else "financial" if measure else "disclosure",
        filings=filings,
        measure=measure,
        second_measure=second_measure,
        operation=operation,
        disclosure=" ".join(qualitative) or None,
        as_of=as_of,
        availability=availability,
        vintage=vintage,
        obligations=tuple(obligations),
    )
