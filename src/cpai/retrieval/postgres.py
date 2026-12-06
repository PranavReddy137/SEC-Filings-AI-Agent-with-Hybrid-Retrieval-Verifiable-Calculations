"""Private PostgreSQL retrieval generations and bounded cosine search."""

import json
from collections.abc import Sequence
from contextlib import closing
from datetime import date
from typing import Annotated, Literal

from pydantic import Field, StringConstraints

from cpai.contracts import Contract
from cpai.data.models import CIK, Accession, DataError, Digest, canonical, digest
from cpai.data.postgres import _run
from cpai.data.store import MAX_SNAPSHOT
from cpai.sec.corpus import DataKind
from cpai.sec.scope import Form

from .chunks import Chunk, Strategy
from .model import validate_vector
from .store import ChunkSet, ChunkStore, Manifest, Vectors


def _key(value: str) -> str:
    if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise DataError("retrieval_invalid_digest")
    return f"'{value}'::cpai.digest"


def _binary(body: bytes) -> str:
    if len(body) > MAX_SNAPSHOT:
        raise DataError("retrieval_database_payload_too_large")
    return f"decode('{body.hex()}','hex')"


def _json(body: bytes) -> str:
    return f"convert_from({_binary(body)},'UTF8')::jsonb"


def _vector(value: Sequence[float]) -> str:
    validate_vector(value)
    # Nine significant digits preserve a float32 round trip in pgvector.
    return "[" + ",".join(format(component, ".9g") for component in value) + "]"


class Generation(Contract):
    id: Digest
    corpus: Digest
    manifest: Digest
    profile: Digest
    strategy: Strategy
    slot: DataKind


class Filters(Contract):
    cik: CIK | None = None
    ticker: Annotated[str, StringConstraints(pattern=r"^[A-Z][A-Z0-9.-]{0,9}$")] | None = None
    accession: Accession | None = None
    form: Form | None = None
    fy: Annotated[int, Field(ge=1900, le=2200)] | None = None
    fp: Literal["FY", "Q1", "Q2", "Q3", "Q4", "YTD"] | None = None
    as_of: date | None = None
    include_amendments: bool = False


class FilingHit(Contract):
    chunk: Chunk
    ticker: str
    cik: CIK
    form: Form
    fy: int
    fp: str
    report_start: date
    report_end: date
    filed_on: date
    accepted_at: str
    available_on: date


class Hit(FilingHit):
    distance: float


class LexicalHit(FilingHit):
    score: float


class Lanes(Contract):
    dense: tuple[Hit, ...]
    lexical: tuple[LexicalHit, ...]
    dense_ms: float | None
    lexical_ms: float | None


def open_generation(manifest: Manifest, profile: str) -> str:
    result = _run(
        "cpai_ingest",
        f"SELECT cpai.open_retrieval({_binary(canonical(manifest))}, {_key(profile)});",
    )
    if result != digest((manifest.id + profile).encode()):
        raise DataError("retrieval_database_generation_mismatch")
    return result


def pending(generation: str) -> set[str]:
    return set(
        _run("cpai_ingest", f"SELECT cpai.retrieval_pending({_key(generation)});").splitlines()
    )


def stage_document_sql(generation: str, content: ChunkSet, vectors: Vectors, profile: str) -> str:
    keys = list(dict.fromkeys(chunk.text_hash for chunk in content.chunks))
    embeddings = {}
    with closing(vectors.connect()) as db:
        for start in range(0, len(keys), 64):
            available = vectors.load(profile, keys[start : start + 64], db=db)
            embeddings.update({key: _vector(value) for key, value in available.items()})
    if len(embeddings) != len(keys):
        raise DataError("retrieval_database_missing_vectors")
    payload = _json(json.dumps(embeddings, separators=(",", ":")).encode())
    return (
        f"SELECT cpai.stage_retrieval({_key(generation)}, "
        f"{_binary(canonical(content))}, {payload});"
    )


def stage_document(generation: str, content: ChunkSet, vectors: Vectors, profile: str) -> bool:
    return _run("cpai_ingest", stage_document_sql(generation, content, vectors, profile)) == "t"


def stage(
    manifest: Manifest,
    profile: str,
    chunks: ChunkStore,
    vectors: Vectors,
    *,
    limit_documents: int | None = None,
) -> tuple[str, int]:
    key = open_generation(manifest, profile)
    remaining = pending(key)
    if not remaining <= {receipt.accession for receipt in manifest.documents}:
        raise DataError("retrieval_database_inventory_mismatch")
    count = 0
    for receipt in manifest.documents:
        if receipt.accession not in remaining:
            continue
        if limit_documents is not None and count >= limit_documents:
            break
        count += int(stage_document(key, chunks.load(receipt), vectors, profile))
    return key, count


def activate(generation: str) -> None:
    _run("cpai_ingest", f"SELECT cpai.activate_retrieval({_key(generation)});")


def seal(generation: str) -> None:
    _run("cpai_ingest", f"SELECT cpai.seal_retrieval({_key(generation)});")


def active(slot: DataKind = "sec_edgar") -> Generation:
    slot_value = _json(json.dumps(slot).encode())
    result = _run(
        "cpai_query",
        f"SELECT row_to_json(a) FROM cpai.active_retrieval a WHERE slot = {slot_value} #>> '{{}}';",
    )
    if not result:
        raise DataError("retrieval_database_no_active_generation")
    return Generation.model_validate_json(result)


def search(
    generation: Generation,
    vector: Sequence[float],
    filters: Filters,
    *,
    top: int = 10,
    approximate: bool = False,
) -> list[Hit]:
    if not 1 <= top <= 40:
        raise DataError("retrieval_invalid_top")
    scope = _json(filters.model_dump_json(exclude_none=True).encode())
    rows = _run(
        "cpai_query",
        f"""
        SELECT cpai.search_dense({_key(generation.id)}, {_key(generation.profile)},
            '{_vector(vector)}'::public.vector, {scope}, {top}, {str(approximate).lower()});
    """,
    )
    return [Hit.model_validate_json(row) for row in rows.splitlines()]


def search_lanes(
    generation: Generation,
    filters: Filters,
    *,
    text: str | None = None,
    vector: Sequence[float] | None = None,
    top: int = 40,
    approximate: bool = False,
) -> Lanes:
    depth_cap = 100 if filters.accession and not approximate else 40
    if not 1 <= top <= depth_cap:
        raise DataError("retrieval_invalid_top")
    if vector is None and (text is None or approximate):
        raise DataError("retrieval_invalid_lanes")
    if text is not None and (not 1 <= len(text.strip()) <= 2000 or "\x00" in text):
        raise DataError("retrieval_invalid_query")
    scope = _json(filters.model_dump_json(exclude_none=True).encode())
    query_text = f"convert_from({_binary(text.encode())},'UTF8')" if text is not None else "NULL"
    query_vector = f"'{_vector(vector)}'::public.vector" if vector is not None else "NULL"
    result = _run(
        "cpai_query",
        f"""
        SELECT cpai.search_retrieval_lanes({_key(generation.id)}, {_key(generation.profile)},
            {query_text}, {query_vector}, {scope}, {top}, {str(approximate).lower()});
        """,
    )
    return Lanes.model_validate_json(result)
