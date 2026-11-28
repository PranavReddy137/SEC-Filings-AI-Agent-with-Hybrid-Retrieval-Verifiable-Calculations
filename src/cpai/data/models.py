import hashlib
import json
import re
from datetime import date
from decimal import Decimal
from typing import Annotated, Literal, Self
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, Field, field_validator, model_validator

from cpai.contracts import Contract

CIK = Annotated[str, Field(pattern=r"^[0-9]{10}$")]
Accession = Annotated[str, Field(pattern=r"^[0-9]{10}-[0-9]{2}-[0-9]{6}$")]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Filename = Annotated[str, Field(pattern=r"^cpai-[a-z0-9-]{1,64}\.csv$")]
Label = Annotated[str, Field(min_length=1, max_length=100)]
Currency = Literal["USD", "EUR"]
Unit = Literal["monetary", "shares"]
Kind = Literal["duration", "instant"]
Metric = Literal[
    "revenue", "operating_income", "research_development", "cash", "shares_outstanding"
]
Vintage = Literal["original", "known_as_of"]
EASTERN = ZoneInfo("America/New_York")
PARSER = "cpai-financial-csv-v1"
MAP = "cpai-synthetic-concepts-v1"


class DataError(ValueError):
    """Only stable error codes are exposed by the CLI."""


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(model: Contract) -> bytes:
    return json.dumps(model.model_dump(mode="json"), sort_keys=True, separators=(",", ":")).encode()


def identifier(domain: str, *parts: object) -> str:
    return digest(json.dumps([domain, *parts], separators=(",", ":"), sort_keys=True).encode())


class Issuer(Contract):
    cik: CIK
    name: Label
    ticker: Annotated[str, Field(pattern=r"^[A-Z]{1,8}$")]


class FiscalPeriod(Contract):
    kind: Kind
    start: date | None
    end: date
    fy: Annotated[int, Field(ge=1900, le=2200)]
    fp: Literal["FY", "Q1", "Q2", "Q3", "Q4", "YTD"]

    @model_validator(mode="after")
    def check_dates(self) -> Self:
        if (self.kind == "instant") != (self.start is None):
            raise ValueError("period_kind_mismatch")
        if self.start and self.start > self.end:
            raise ValueError("period_dates_reversed")
        return self


class Concept(Contract):
    tag: Label
    kind: Kind
    unit: Unit


CONCEPTS: dict[Metric, Concept] = {
    "revenue": Concept(tag="cpai:Revenue", kind="duration", unit="monetary"),
    "operating_income": Concept(tag="cpai:OperatingIncome", kind="duration", unit="monetary"),
    "research_development": Concept(
        tag="cpai:ResearchDevelopment", kind="duration", unit="monetary"
    ),
    "cash": Concept(tag="cpai:Cash", kind="instant", unit="monetary"),
    "shares_outstanding": Concept(tag="cpai:SharesOutstanding", kind="instant", unit="shares"),
}


class Filing(Contract):
    cik: CIK
    accession: Accession
    form: Literal["10-K", "10-Q", "10-K/A", "10-Q/A"]
    reported: FiscalPeriod
    filed_on: date
    accepted_at: AwareDatetime
    available_at: AwareDatetime
    amends: Accession | None
    asset: Filename
    sha256: Digest
    size: Annotated[int, Field(gt=0, le=524288)]
    row_count: Annotated[int, Field(gt=0, le=1000)]

    @model_validator(mode="after")
    def check_edition(self) -> Self:
        if self.form.endswith("/A") != bool(self.amends):
            raise ValueError("amendment_link_required")
        if not all(1900 <= stamp.year <= 2200 for stamp in (self.accepted_at, self.available_at)):
            raise ValueError("invalid_filing_year")
        if self.available_at < self.accepted_at or self.reported.end > self.filed_on:
            raise ValueError("invalid_filing_chronology")
        if self.filed_on != self.accepted_at.astimezone(EASTERN).date():
            raise ValueError("invalid_filing_date")
        if (
            self.reported.kind != "duration"
            or self.reported.fp == "YTD"
            or (self.form.startswith("10-K") != (self.reported.fp == "FY"))
        ):
            raise ValueError("filing_period_mismatch")
        return self


class Counts(Contract):
    issuers: Annotated[int, Field(ge=1, le=25)]
    filings: Annotated[int, Field(ge=1, le=100)]
    observations: Annotated[int, Field(ge=1, le=100000)]


class Manifest(Contract):
    expected: Counts
    version: Literal[1]
    kind: Literal["synthetic_fixture"]
    rights: Literal["cpai-authored-synthetic"]
    coverage_through: date
    issuers: Annotated[tuple[Issuer, ...], Field(min_length=1, max_length=25)]
    filings: Annotated[tuple[Filing, ...], Field(min_length=1, max_length=100)]

    @field_validator("version", mode="before")
    @classmethod
    def integer_version(cls, value: object) -> int:
        if type(value) is not int:
            raise ValueError("invalid_version")
        return value

    @model_validator(mode="after")
    def check_membership(self) -> Self:
        if (self.expected.issuers, self.expected.filings, self.expected.observations) != (
            len(self.issuers),
            len(self.filings),
            sum(f.row_count for f in self.filings),
        ):
            raise ValueError("incomplete_manifest_inventory")
        issuers = {x.cik for x in self.issuers}
        editions = {f.accession: f for f in self.filings}
        if len(issuers) != len(self.issuers) or len(editions) != len(self.filings):
            raise ValueError("duplicate_member")
        if {f.cik for f in self.filings} != issuers:
            raise ValueError("issuer_membership")
        if len({f.asset for f in self.filings}) != len(self.filings):
            raise ValueError("duplicate_asset")
        for f in self.filings:
            if f.available_at.astimezone(EASTERN).date() > self.coverage_through:
                raise ValueError("outside_coverage")
            if f.amends:
                parent = editions.get(f.amends)
                if (
                    not parent
                    or parent.form + "/A" != f.form
                    or f.cik != parent.cik
                    or f.reported != parent.reported
                    or f.available_at <= parent.available_at
                    or f.accepted_at <= parent.accepted_at
                ):
                    raise ValueError("invalid_amendment_parent")
        return self


class SourceCell(Contract):
    accession: Accession
    asset_digest: Digest
    row: Annotated[int, Field(ge=2)]
    column: Literal["reported"] = "reported"
    row_digest: Digest

    @property
    def id(self) -> str:
        return identifier("cpai-cell-v1", PARSER, self.model_dump(mode="json"))


class Observation(Contract):
    cik: CIK
    period: FiscalPeriod
    metric: Metric
    unit: Unit
    currency: Currency | None
    scope: Literal["consolidated", "segment:hardware"]
    scale: Annotated[int, Field(ge=0, le=9)]
    decimals: Annotated[int, Field(ge=-12, le=12)]
    raw: Annotated[str, Field(max_length=48)]
    source: SourceCell

    @model_validator(mode="after")
    def validate_fact(self) -> Self:
        concept = CONCEPTS[self.metric]
        if self.period.kind != concept.kind or self.unit != concept.unit:
            raise ValueError("concept_context_mismatch")
        if (self.unit == "monetary") != bool(self.currency):
            raise ValueError("invalid_currency")
        if self.raw != "nil" and not re.fullmatch(r"-?(0|[1-9][0-9]*)(\.[0-9]+)?", self.raw):
            raise ValueError("invalid_reported_value")
        return self

    @property
    def value(self) -> Decimal | None:
        if self.raw == "nil":
            return None
        parts = Decimal(self.raw).as_tuple()
        # Adjust the exponent exactly, independent of the thread's Decimal context precision.
        return Decimal((parts.sign, parts.digits, int(parts.exponent) + self.scale))

    @property
    def id(self) -> str:
        return identifier("cpai-observation-v1", PARSER, MAP, self.model_dump(mode="json"))


class Snapshot(Contract):
    manifest: Manifest
    parser_version: Literal["cpai-financial-csv-v1"] = "cpai-financial-csv-v1"
    concept_map: Literal["cpai-synthetic-concepts-v1"] = "cpai-synthetic-concepts-v1"
    observations: tuple[Observation, ...]

    @model_validator(mode="after")
    def check_inventory(self) -> Self:
        editions = {f.accession: f for f in self.manifest.filings}
        if len(self.observations) != self.manifest.expected.observations:
            raise ValueError("incomplete_snapshot")
        seen: set[tuple[str, int]] = set()
        for obs in self.observations:
            cell = obs.source
            filing = editions.get(cell.accession)
            key = (cell.accession, cell.row)
            if (
                filing is None
                or filing.cik != obs.cik
                or filing.sha256 != cell.asset_digest
                or cell.row > filing.row_count + 1
                or key in seen
            ):
                raise ValueError("invalid_snapshot_cell")
            seen.add(key)
        return self

    @property
    def id(self) -> str:
        return digest(canonical(self))
