"""Bounded filing retrieval with independent lane scores and stable rank ties."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal, Protocol

from cpai.contracts import MAX_QUERY_CHARS
from cpai.data.models import DataError

from .postgres import FilingHit, Lanes

Mode = Literal["dense", "lexical", "hybrid", "rerank"]
LANE_DEPTH = 40
RRF_CONSTANT = 60
RERANK_DEPTH = 24


class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


def normalize_query(value: str) -> str:
    if not isinstance(value, str) or len(value) > MAX_QUERY_CHARS:
        raise DataError("retrieval_invalid_query_length")
    if "\x00" in value:
        raise DataError("retrieval_invalid_query_text")
    try:
        value.encode("utf-8")
    except UnicodeError:
        raise DataError("retrieval_invalid_query_text") from None
    text = value.strip()
    if not text:
        raise DataError("retrieval_invalid_query_length")
    if not any(char.isalnum() for char in text):
        raise DataError("retrieval_unsupported_query")
    return text


@dataclass(frozen=True, slots=True)
class Ranked:
    hit: FilingHit
    dense_rank: int | None = None
    lexical_rank: int | None = None
    distance: float | None = None
    lexical_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


def rank(lanes: Lanes, mode: Mode) -> list[Ranked]:
    if mode == "dense":
        return [
            Ranked(hit, dense_rank=position, distance=hit.distance)
            for position, hit in enumerate(lanes.dense, 1)
        ]
    if mode == "lexical":
        return [
            Ranked(hit, lexical_rank=position, lexical_score=hit.score)
            for position, hit in enumerate(lanes.lexical, 1)
        ]
    entries = {row.hit.chunk.id: row for row in rank(lanes, "dense")}
    for row in rank(lanes, "lexical"):
        previous = entries.get(row.hit.chunk.id)
        entries[row.hit.chunk.id] = (
            replace(previous, lexical_rank=row.lexical_rank, lexical_score=row.lexical_score)
            if previous
            else row
        )
    fused = [
        replace(
            row,
            rrf_score=sum(
                1 / (RRF_CONSTANT + index)
                for index in (row.dense_rank, row.lexical_rank)
                if index is not None
            ),
        )
        for row in entries.values()
    ]
    return sorted(fused, key=lambda row: (-(row.rrf_score or 0), row.hit.chunk.id))


def rerank(query: str, fused: Sequence[Ranked], scorer: Reranker) -> list[Ranked]:
    head = fused[:RERANK_DEPTH]
    if not head:
        return []
    scores = scorer.score(query, [row.hit.chunk.text for row in head])
    if len(scores) != len(head) or not all(math.isfinite(score) for score in scores):
        raise DataError("retrieval_invalid_reranker_scores")
    scored = [replace(row, rerank_score=score) for row, score in zip(head, scores, strict=True)]
    # Equal logits retain fused order. The unscored tail remains in fused order.
    order = sorted(range(len(scored)), key=lambda i: (-scores[i], i))
    return [*(scored[i] for i in order), *fused[RERANK_DEPTH:]]
