"""Source-anchored filing retrieval judgments and rank metrics."""

import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Literal, Self

from pydantic import model_validator

from cpai.contracts import Contract
from cpai.data.models import Accession, Digest
from cpai.sec.html import Locator

from .chunks import Chunk
from .postgres import Filters

Category = Literal[
    "factual",
    "numerical",
    "multi_document",
    "cross_company",
    "unanswerable",
    "security",
    "malformed",
]


class Anchor(Contract):
    accession: Accession
    asset: Digest
    parsed: Digest
    locator: Locator
    block: Digest
    start: int
    end: int

    @model_validator(mode="after")
    def valid_span(self) -> Self:
        if not 0 <= self.start < self.end:
            raise ValueError("invalid gold span")
        return self


class EvidenceGroup(Contract):
    # OR across equivalences; AND across the anchors in a single equivalent.
    equivalents: tuple[tuple[Anchor, ...], ...]
    supporting: tuple[Anchor, ...] = ()

    @model_validator(mode="after")
    def populated(self) -> Self:
        if not self.equivalents or any(not group for group in self.equivalents):
            raise ValueError("missing direct source evidence")
        return self


class Case(Contract):
    id: str
    category: Category
    family: str
    text: str
    filters: Filters
    expected: Literal["evidence", "empty", "unsupported", "error", "literal"]
    groups: tuple[EvidenceGroup, ...] = ()

    @model_validator(mode="after")
    def eligible(self) -> Self:
        if bool(self.groups) != (self.expected == "evidence"):
            raise ValueError("gold evidence and eligibility disagree")
        return self


class Dataset(Contract):
    version: Literal["cpai-retrieval-source-v1"] = "cpai-retrieval-source-v1"
    split: Literal["dev", "heldout"]
    corpus: Digest
    cases: tuple[Case, ...]

    @model_validator(mode="after")
    def unique_cases(self) -> Self:
        if not self.cases or len({case.id for case in self.cases}) != len(self.cases):
            raise ValueError("invalid evaluation case inventory")
        if len({normalize_for_split(case.text) for case in self.cases}) != len(self.cases):
            raise ValueError("duplicate evaluation questions")
        return self


def normalize_for_split(text: str) -> str:
    return " ".join(text.casefold().split())


def check_splits(dev: Dataset, heldout: Dataset) -> None:
    if dev.split != "dev" or heldout.split != "heldout" or dev.corpus != heldout.corpus:
        raise ValueError("inconsistent evaluation splits")

    def keys(dataset: Dataset) -> tuple[set[str], ...]:
        return (
            {c.id for c in dataset.cases},
            {c.family for c in dataset.cases},
            {normalize_for_split(c.text) for c in dataset.cases},
            {
                a.accession
                for c in dataset.cases
                for g in c.groups
                for a in (*g.supporting, *(a for e in g.equivalents for a in e))
            },
        )

    if any(left & right for left, right in zip(keys(dev), keys(heldout), strict=True)):
        raise ValueError("evaluation splits share a case, question, family or source accession")


def judge(chunk: Chunk, groups: Sequence[EvidenceGroup]) -> tuple[int, list[int]]:
    spans: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for span in chunk.spans:
        spans[span.block].append((span.start, span.end))

    def covers(anchor: Anchor) -> bool:
        if anchor.accession != chunk.accession:
            return False
        cursor = anchor.start
        for start, end in sorted(spans.get(anchor.block, ())):
            if start > cursor:
                break
            cursor = max(cursor, end)
            if cursor >= anchor.end:
                return True
        return False

    direct = [
        i
        for i, group in enumerate(groups)
        if any(all(covers(anchor) for anchor in equivalent) for equivalent in group.equivalents)
    ]
    if direct:
        return 2, direct
    return int(any(covers(anchor) for g in groups for anchor in g.supporting)), []


def score(
    ranking: Sequence[str],
    relevant: dict[str, tuple[int, list[int]]],
    groups: int,
    *,
    k: int,
) -> dict[str, float | None]:
    if not groups or k < 1:
        raise ValueError("ranking metrics require gold groups and a positive cutoff")
    gains = []
    seen = set()
    covered: set[int] = set()
    for key in ranking[:k]:
        gain, matches = relevant.get(key, (0, [])) if key not in seen else (0, [])
        gains.append(gain)
        covered.update(matches)
        seen.add(key)

    def dcg(values: Sequence[int]) -> float:
        return sum(((1 << gain) - 1) / math.log2(i + 2) for i, gain in enumerate(values))

    ideal = dcg(sorted((gain for gain, _ in relevant.values()), reverse=True)[:k])
    hits = sum(gain > 0 for gain in gains)
    return {
        "recall": hits / len(relevant) if relevant else None,
        "precision": hits / k,
        "mrr": next((1.0 / i for i, g in enumerate(gains, 1) if g > 0), 0.0),
        "ndcg": dcg(gains) / ideal if ideal else None,
        "group_recall": len(covered) / groups,
        "any_group": float(bool(covered)),
        "all_groups": float(len(covered) == groups),
    }
