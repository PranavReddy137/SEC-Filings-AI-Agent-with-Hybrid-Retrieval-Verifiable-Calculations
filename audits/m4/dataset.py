"""Typed answer keys and split/custody checks for the cpai research benchmark."""

from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Literal, Self

from pydantic import model_validator

from cpai.agent.research import Unit
from cpai.agent.routing import Operation, Route
from cpai.contracts import Contract
from cpai.data.models import Digest, FiscalPeriod, Vintage
from cpai.retrieval.evaluation import Anchor, Category, EvidenceGroup, normalize_for_split
from cpai.sec.corpus import Availability

ROOT = Path(".local/cpai-m4")
DEV = ROOT / "cpai-dev-v1.json"

Outcome = Literal["answer", "abstain", "clarify", "invalid"]
Facet = Literal[
    "numerical",
    "comparative",
    "trend",
    "calculation",
    "narrative",
    "mixed",
    "temporal",
    "unanswerable",
    "adversarial",
    "ambiguity",
]


class FactKey(Contract):
    metric: str
    value: Decimal
    group: EvidenceGroup


class PointKey(Contract):
    ticker: str
    period: FiscalPeriod
    value: Decimal
    unit: Unit
    operands: tuple[FactKey, ...]


class CalculationKey(Contract):
    operation: Literal["difference", "growth"]
    inputs: tuple[int, int]
    value: Decimal
    unit: Unit


class Case(Contract):
    id: str
    category: Category
    facets: tuple[Facet, ...]
    family: str
    question: str
    as_of: date
    availability: Availability = "observed"
    vintage: Vintage = "original"
    expected: Outcome
    route: Route | None = None
    operation: Operation | None = None
    points: tuple[PointKey, ...] = ()
    calculations: tuple[CalculationKey, ...] = ()
    narrative: tuple[EvidenceGroup, ...] = ()
    boundary_accessions: tuple[str, ...] = ()
    review: Literal["source_checked", "owner_verified"] = "source_checked"

    @property
    def groups(self) -> tuple[EvidenceGroup, ...]:
        return (*self.narrative, *(f.group for p in self.points for f in p.operands))

    @model_validator(mode="after")
    def complete_key(self) -> Self:
        if (
            not self.facets
            or not self.family
            or (self.expected == "answer") != bool(self.narrative or self.points)
            or any(not p.operands or not p.value.is_finite() for p in self.points)
            or any(not f.value.is_finite() for p in self.points for f in p.operands)
            or any(
                len(set(c.inputs)) != 2
                or any(i < 0 or i >= len(self.points) for i in c.inputs)
                or not c.value.is_finite()
                for c in self.calculations
            )
        ):
            raise ValueError("incomplete answer key")
        return self


def anchors(group: EvidenceGroup) -> tuple[Anchor, ...]:
    return (*group.supporting, *(a for edition in group.equivalents for a in edition))


class Dataset(Contract):
    version: Literal["cpai-agent-eval-v1"] = "cpai-agent-eval-v1"
    split: Literal["dev", "heldout"]
    corpus: Digest
    cases: tuple[Case, ...]

    @model_validator(mode="after")
    def inventory(self) -> Self:
        if not self.cases or len({c.id for c in self.cases}) != len(self.cases):
            raise ValueError("empty split or duplicate case ID")
        if len(
            {
                (normalize_for_split(c.question), c.as_of, c.availability, c.vintage)
                for c in self.cases
            }
        ) != len(self.cases):
            raise ValueError("duplicate normalized question")
        return self

    def split_keys(self) -> tuple[set[str], ...]:
        return (
            {c.id for c in self.cases},
            {normalize_for_split(c.question) for c in self.cases},
            {c.family.casefold() for c in self.cases},
            {
                a
                for c in self.cases
                for a in (
                    *c.boundary_accessions,
                    *(s.accession for g in c.groups for s in anchors(g)),
                )
            },
        )


HELDOUT_MINIMUM = {
    "factual": 4,
    "numerical": 4,
    "multi_document": 4,
    "cross_company": 4,
    "unanswerable": 4,
    "security": 4,
    "malformed": 4,
}
HELDOUT_TARGET = dict(zip(HELDOUT_MINIMUM, (20, 20, 15, 15, 10, 12, 8), strict=True))


def check_holdout(
    dev: Dataset,
    heldout: Dataset,
    *,
    historical_accessions: set[str],
    historical_families: set[str],
    expanded_dev_accessions: set[str],
) -> None:
    if dev.split != "dev" or heldout.split != "heldout" or dev.corpus != heldout.corpus:
        raise ValueError("invalid split or corpus")
    if any(a & b for a, b in zip(dev.split_keys(), heldout.split_keys(), strict=True)):
        raise ValueError("held-out overlap by ID, question, family or accession")
    _, _, families, editions = heldout.split_keys()
    if (
        editions & (historical_accessions | expanded_dev_accessions)
        or families & historical_families
    ):
        raise ValueError("held-out overlap with historical or expanded development evidence")
    if any(c.review != "owner_verified" for c in heldout.cases):
        raise ValueError("held-out cases need independent owner review")
    if any(
        sum(c.category == category for c in heldout.cases) < n
        for category, n in HELDOUT_MINIMUM.items()
    ):
        raise ValueError("held-out pilot requires four cases per stratum")
