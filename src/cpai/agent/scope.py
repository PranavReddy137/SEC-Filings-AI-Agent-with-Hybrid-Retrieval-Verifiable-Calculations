import re
from calendar import month_name
from datetime import date
from typing import Literal

from cpai.data.models import Issuer
from cpai.sec.corpus import Acquisition
from cpai.sec.scope import SecFiling

Issue = Literal[
    "issuer_required",
    "period_required",
    "ambiguous_scope",
    "scope_limit",
    "filing_outside_inventory",
    "unsupported_question",
]
QUARTERS = {"first": "Q1", "second": "Q2", "third": "Q3", "fourth": "Q4"}
MONTHS = {month.lower(): n for n, month in enumerate(month_name) if month}
DATE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|(" + "|".join(MONTHS) + r")\s+(\d{1,2}),?\s+(\d{4}))\b",
    re.IGNORECASE,
)
YEAR = re.compile(r"\b(?:FY\s*|fiscal(?: year)?\s+)?((?:19|20|21|22)\d{2})\b", re.I)
QUARTER = re.compile(r"\b(?:Q([1-4])|(" + "|".join(QUARTERS) + r") quarter)\b", re.I)
SUFFIX = {"inc", "corp", "corporation", "co", "company", "incorporated", "ltd", "llc"}
ISSUER_ALIASES = {"COST": "Costco", "UNH": "UnitedHealth"}
YEAR_END = re.compile(r"\b(?:fiscal )?year[ -]ends?\s+" + YEAR.pattern, re.I)
QUARTER_YEAR = re.compile(QUARTER.pattern + r"\s+(?:of\s+)?" + YEAR.pattern, re.I)


def mentions(text: str, issuer: Issuer) -> bool:
    ticker = re.escape(issuer.ticker)
    if re.search(rf"(?<!\w)\${ticker}\b", text, re.I):
        return True
    if len(ticker) > 1 and re.search(rf"\b{ticker}\b", text):
        return True
    alias = ISSUER_ALIASES.get(issuer.ticker)
    if alias and re.search(rf"\b{re.escape(alias)}\b", text, re.I):
        return True
    words = re.findall(r"\w+", issuer.name.split("/", 1)[0].lower())
    while words and words[-1] in SUFFIX:
        words.pop()
    return bool(words and re.search(r"\b" + r"\W+".join(map(re.escape, words)) + r"\b", text, re.I))


def resolve_filings(text: str, inventory: Acquisition) -> tuple[SecFiling, ...] | Issue:
    issuers = [issuer for issuer in inventory.issuers if mentions(text, issuer)]
    if not issuers:
        return "issuer_required"
    if len(issuers) > 2:
        return "scope_limit"
    try:
        dates = {
            date(int(m[3]), MONTHS[m[1].lower()], int(m[2])) if m[1] else date.fromisoformat(m[0])
            for m in DATE.finditer(text)
        }
    except ValueError:
        return "ambiguous_scope"
    dated = DATE.sub(" ", text)
    years = {int(m[1]) for m in YEAR.finditer(dated)}
    quarters = {f"Q{m[1]}" if m[1] else QUARTERS[m[2].lower()] for m in QUARTER.finditer(text)}
    if re.search(r"\b(?:10-[KQ]/A|amended)\b", text, re.I):
        return "unsupported_question"
    if re.search(r"\b(?:YTD|year.to.date)\b", text, re.I) and len(dates) + len(years) != 1:
        return "unsupported_question"
    # An explicit year-end qualifies its own year, never the other period's quarter.
    year_ends = {int(m[1]) for m in YEAR_END.finditer(dated)}
    quarter_years = {
        (int(m[3]), f"Q{m[1]}" if m[1] else QUARTERS[m[2].lower()])
        for m in QUARTER_YEAR.finditer(dated)
    }
    if year_ends and (quarters or dates):
        if (
            len(issuers) != 1
            or len(year_ends) != 1
            or len(quarter_years) + len(dates) != 1
            or {fp for _, fp in quarter_years} != quarters
            or year_ends | {fy for fy, _ in quarter_years} != years
            or re.search(r"\b10-[KQ]\b|\bannual report\b", dated, re.I)
        ):
            return "ambiguous_scope"
        issuer = issuers[0]
        keys = {(fy, "FY") for fy in year_ends} | quarter_years
        originals = [
            f for f in inventory.filings if f.cik == issuer.cik and f.form in {"10-K", "10-Q"}
        ]
        scopes = [
            [f for f in originals if (f.reported.fy, f.reported.fp) == key] for key in keys
        ] + [[f for f in originals if f.reported.end == end] for end in dates]
        if any(len(scope) > 1 for scope in scopes):
            return "ambiguous_scope"
        if any(not scope for scope in scopes):
            return "filing_outside_inventory"
        mixed_filings = {scope[0].accession: scope[0] for scope in scopes}
        if len(mixed_filings) != 2:
            return "ambiguous_scope"
        return tuple(sorted(mixed_filings.values(), key=lambda f: f.reported.end))
    if len(quarters) > 1 or (dates and years) or (quarters and re.search(r"\b10-K\b", text, re.I)):
        return "ambiguous_scope"
    year_range = len(years) == 2 and re.search(
        YEAR.pattern + r"\s*(?:through|to|[–-])\s*" + YEAR.pattern, dated, re.I
    )
    if year_range:
        if max(years) - min(years) > 2:
            return "scope_limit"
        years = set(range(min(years), max(years) + 1))
    if len(dates) + len(years) > 3:
        return "scope_limit"
    if (
        len(issuers) > 1
        and len(dates) + len(years) > 1
        and not (year_range or re.search(r"\beach\b", dated, re.I))
    ):
        return "ambiguous_scope"
    form = "10-Q" if re.search(r"\b10-Q\b|\bquarter\b", text, re.I) or quarters else None
    if re.search(r"\b10-K\b|\bannual report\b", text, re.I):
        if form:
            return "ambiguous_scope"
        form = "10-K"
    if not dates and (not years or (form == "10-Q" and not quarters)):
        return "period_required"
    fp = next(iter(quarters), None if dates else "FY")
    filings = []
    for issuer in issuers:
        for key in sorted(dates or years):
            matches = [
                filing
                for filing in inventory.filings
                if filing.cik == issuer.cik
                and not filing.form.endswith("/A")
                and (filing.reported.end if dates else filing.reported.fy) == key
                and (form is None or filing.form == form)
                and (fp is None or filing.reported.fp == fp)
            ]
            if not matches:
                return "filing_outside_inventory"
            if len(matches) != 1:
                return "ambiguous_scope"
            filings.append(matches[0])
    return tuple(filings)
