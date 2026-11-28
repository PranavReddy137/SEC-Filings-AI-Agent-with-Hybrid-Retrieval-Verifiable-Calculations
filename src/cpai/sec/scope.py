"""Reviewed issuer scopes and the metadata-to-primary-file allowlist."""

import json
import re
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any, Literal

from pydantic import AwareDatetime

from cpai.contracts import Contract
from cpai.data.models import CIK, Accession, DataError, FiscalPeriod, Issuer
from cpai.data.store import _unique_keys

PILOT = {
    "0000320193": (
        "AAPL",
        "Apple Inc.",
        "2023-09-30",
        (
            "2023-12-30",
            "2024-03-30",
            "2024-06-29",
            "2024-09-28",
            "2024-12-28",
            "2025-03-29",
            "2025-06-28",
            "2025-09-27",
        ),
    ),
    "0000789019": (
        "MSFT",
        "MICROSOFT CORP",
        "2023-06-30",
        (
            "2023-09-30",
            "2023-12-31",
            "2024-03-31",
            "2024-06-30",
            "2024-09-30",
            "2024-12-31",
            "2025-03-31",
            "2025-06-30",
        ),
    ),
}
# Checkpoint order preserves the pilot and keeps the five-issuer review first.
EXPANSION = {
    "0000909832": ("COST", "Costco Wholesale Corp /NEW", (8, 9)),
    "0000019617": ("JPM", "JPMorgan Chase & Co", (12,)),
    "0000320187": ("NKE", "NIKE Inc", (5,)),
    "0001341439": ("ORCL", "Oracle Corp", (5,)),
    "0000051143": ("IBM", "International Business Machines Corp", (12,)),
    "0001045810": ("NVDA", "NVIDIA Corp", (1,)),
    "0000002488": ("AMD", "Advanced Micro Devices Inc", (12,)),
    "0000050863": ("INTC", "Intel Corp", (12,)),
    "0000104169": ("WMT", "Walmart Inc", (1,)),
    "0000354950": ("HD", "Home Depot Inc", (1, 2)),
    "0000080424": ("PG", "Procter & Gamble Co", (6,)),
    "0000070858": ("BAC", "Bank of America Corp", (12,)),
    "0001403161": ("V", "Visa Inc", (9,)),
    "0000200406": ("JNJ", "Johnson & Johnson", (12, 1)),
    "0000731766": ("UNH", "UnitedHealth Group Inc", (12,)),
    "0000034088": ("XOM", "Exxon Mobil Corp", (12,)),
    "0000093410": ("CVX", "Chevron Corp", (12,)),
    "0000018230": ("CAT", "Caterpillar Inc", (12,)),
}
# SEC's Submissions response omits this symbol. The accession's DEI confirms it.
# https://www.sec.gov/Archives/edgar/data/34088/000119312526291986/R1.htm
REVIEWED_UNLISTED_TICKERS = {"0000034088": "XOM"}
Form = Literal["10-K", "10-Q", "10-K/A", "10-Q/A"]
SEC_API = "https://data.sec.gov"
SEC_ARCHIVES = "https://www.sec.gov/Archives/edgar/data"
HISTORY_FILENAME = re.compile(r"CIK([0-9]{10})-submissions-[0-9]{3,5}\.json")
SUBMISSION_COLUMNS = (
    "reportDate",
    "form",
    "accessionNumber",
    "filingDate",
    "acceptanceDateTime",
    "primaryDocument",
    "isInlineXBRL",
)


def submissions_url(cik: str) -> str:
    return f"{SEC_API}/submissions/CIK{cik}.json"


def facts_url(cik: str) -> str:
    return f"{SEC_API}/api/xbrl/companyfacts/CIK{cik}.json"


def json_object(raw: bytes) -> dict[str, Any]:
    try:
        obj = json.loads(raw, parse_float=Decimal, object_pairs_hook=_unique_keys)
        if isinstance(obj, dict):
            return obj
    except (ValueError, RecursionError):
        pass
    raise DataError("invalid_sec_json")


def expansion_issuer(cik: str, obj: dict[str, Any]) -> Issuer:
    ticker, expected, _ = EXPANSION[cik]
    name = obj.get("name")
    tickers = obj.get("tickers")
    if (
        str(obj.get("cik", "")).zfill(10) != cik
        or not isinstance(tickers, list)
        or (ticker not in tickers and (tickers or REVIEWED_UNLISTED_TICKERS.get(cik) != ticker))
        or not isinstance(name, str)
        or _name_tokens(name) != _name_tokens(expected)
    ):
        raise DataError("sec_issuer_mismatch")
    return Issuer(cik=cik, ticker=ticker, name=name)


def _name_tokens(name: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", name.split("/", 1)[0].casefold())
    return [
        {"corporation": "corp", "incorporated": "inc", "company": "co"}.get(word, word)
        for word in words
        if word != "the"
    ]


def history_names(cik: str, raw: bytes) -> tuple[str, ...]:
    # Cover the previous annual filing as well as continuous original/amendment inventory.
    month = calendar(cik)[3].end.month if cik in PILOT else min(EXPANSION[cik][2])
    if cik == "0000200406":
        month = 12
    start = date(2023 if cik == "0000354950" else 2022, month, 1).isoformat()
    try:
        files = json_object(raw)["filings"]["files"]
        names = []
        for item in files:
            if item["filingTo"] < start:
                continue
            filename = item["name"]
            match = HISTORY_FILENAME.fullmatch(filename)
            if not match or match[1] != cik or filename in names:
                raise DataError("invalid_sec_history_inventory")
            names.append(filename)
        return tuple(names)
    except (KeyError, TypeError) as exc:
        raise DataError("invalid_sec_history_inventory") from exc


def submission_columns(source: dict[str, Any], limit: int = 50_000) -> list[list[Any]]:
    try:
        columns = [source[k] for k in SUBMISSION_COLUMNS]
        if not all(
            isinstance(col, list) and len(col) == len(columns[0]) <= limit for col in columns
        ):
            raise DataError("invalid_sec_submissions")
        return columns
    except (KeyError, TypeError) as exc:
        raise DataError("invalid_sec_submissions") from exc


def calendar(cik: str) -> tuple[FiscalPeriod, ...]:
    _, _, previous, ends = PILOT[cik]
    prior = year_end = date.fromisoformat(previous)
    result = []
    for i, stamp in enumerate(ends):
        end = date.fromisoformat(stamp)
        phase: Literal["Q1", "Q2", "Q3", "FY"] = ("Q1", "Q2", "Q3", "FY")[i % 4]
        start = (year_end if phase == "FY" else prior) + timedelta(days=1)
        result.append(
            FiscalPeriod(kind="duration", start=start, end=end, fy=2024 + i // 4, fp=phase)
        )
        if phase == "FY":
            year_end = end
        prior = end
    return tuple(result)


class SecFiling(Contract):
    cik: CIK
    accession: Accession
    form: Form
    filed_on: date
    accepted_at: AwareDatetime
    reported: FiscalPeriod
    primary_document: str

    @property
    def url(self) -> str:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,119}\.html?", self.primary_document):
            raise DataError("invalid_sec_primary_document")
        accession = self.accession.replace("-", "")
        return f"{SEC_ARCHIVES}/{int(self.cik)}/{accession}/{self.primary_document}"


def discover(
    cik: str, raw: bytes, *, expanded: bool = False, history: tuple[bytes, ...] = ()
) -> tuple[Issuer, tuple[SecFiling, ...]]:
    obj = json_object(raw)
    try:
        if cik in PILOT:
            ticker, name, _, _ = PILOT[cik]
            if (
                str(obj["cik"]).zfill(10) != cik
                or obj["name"].casefold() != name.casefold()
                or ticker not in obj["tickers"]
            ):
                raise DataError("sec_issuer_mismatch")
            issuer = Issuer(cik=cik, ticker=ticker, name=obj["name"])
        else:
            issuer = expansion_issuer(cik, obj)
        recent = obj["filings"]["recent"]
        columns = submission_columns(recent, 50_000 if expanded else 5000)
        rows = [
            row
            for row in zip(*columns, strict=True)
            if row[1] in ("10-K", "10-Q", "10-K/A", "10-Q/A")
        ]
        for page in history:
            rows.extend(
                row
                for row in zip(*submission_columns(json_object(page)), strict=True)
                if row[1] in ("10-K", "10-Q", "10-K/A", "10-Q/A")
            )
        if expanded:
            periods = _expanded_calendar(cik, [row[0] for row in rows], [row[1] for row in rows])
            if cik in PILOT and tuple(periods.values())[4:] != calendar(cik):
                raise DataError("sec_pilot_calendar_mismatch")
        else:
            periods = {p.end.isoformat(): p for p in calendar(cik)}
        filings = []
        originals = set()
        seen = set()
        for end, form, accession, filed, accepted, primary, inline in rows:
            if end not in periods:
                continue
            period = periods[end]
            if (period.fp == "FY") != form.startswith("10-K") or accession in seen:
                raise DataError("ambiguous_sec_filing")
            seen.add(accession)
            if not form.endswith("/A"):
                if end in originals or inline != 1:
                    raise DataError("ambiguous_or_non_inline_original")
                originals.add(end)
            filed_on = date.fromisoformat(filed)
            accepted_at = datetime.fromisoformat(accepted)
            if (
                accepted_at.utcoffset() != timedelta(0)
                or period.end > filed_on
                or period.end > accepted_at.date()
                # EDGAR can assign the next business day's filing date after cutoff.
                or not -1 <= (filed_on - accepted_at.date()).days <= 7
            ):
                raise DataError("invalid_sec_filing_time")
            filing = SecFiling(
                cik=cik,
                accession=accession,
                form=form,
                filed_on=filed_on,
                accepted_at=accepted_at.astimezone(UTC),
                reported=period,
                primary_document=primary,
            )
            _ = filing.url
            filings.append(filing)
    except DataError:
        raise
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise DataError("invalid_sec_submissions") from exc
    if originals != periods.keys() or len(filings) > (16 if expanded else 10):
        raise DataError("sec_scope_requires_review")
    return issuer, tuple(sorted(filings, key=lambda f: f.accession))


def _expanded_calendar(cik: str, ends: list[str], forms: list[str]) -> dict[str, FiscalPeriod]:
    months = (calendar(cik)[3].end.month,) if cik in PILOT else EXPANSION[cik][2]
    annual: dict[int, date] = {}
    quarters = []
    for raw, form in zip(ends, forms, strict=True):
        if form not in ("10-K", "10-Q") or not raw:
            continue
        end = date.fromisoformat(raw)
        if form == "10-Q":
            quarters.append(end)
            continue
        # Home Depot labels fiscal years by the year in which they start.
        year = end.year - int(cik == "0000354950" or (cik == "0000200406" and end.month == 1))
        if 2022 <= year <= 2025:
            if end.month not in months or year in annual:
                raise DataError("ambiguous_sec_fiscal_year")
            annual[year] = end
    if annual.keys() != {2022, 2023, 2024, 2025}:
        raise DataError("sec_expansion_requires_annual_metadata")
    periods = {}
    phases: tuple[Literal["Q1", "Q2", "Q3", "FY"], ...] = ("Q1", "Q2", "Q3", "FY")
    for year in (2023, 2024, 2025):
        prior, end = annual[year - 1], annual[year]
        q_ends = sorted(q for q in quarters if prior < q < end)
        boundaries = [prior, *q_ends, end]
        if (
            len(q_ends) != 3
            or not 350 <= (end - prior).days <= 378
            or not 77 <= (end - q_ends[-1]).days <= 126
            or any(not 77 <= (b - a).days <= 105 for a, b in zip(boundaries, q_ends, strict=False))
        ):
            raise DataError("sec_expansion_requires_quarter_metadata")
        for i, fp in enumerate(phases):
            period_end = boundaries[i + 1]
            periods[period_end.isoformat()] = FiscalPeriod(
                kind="duration",
                start=(prior if fp == "FY" else boundaries[i]) + timedelta(days=1),
                end=period_end,
                fy=year,
                fp=fp,
            )
    return periods


def company_facts(cik: str, raw: bytes) -> dict[str, Any]:
    obj = json_object(raw)
    facts = obj.get("facts")
    if str(obj.get("cik", "")).zfill(10) != cik or not isinstance(facts, dict):
        raise DataError("invalid_sec_company_facts")
    return facts
