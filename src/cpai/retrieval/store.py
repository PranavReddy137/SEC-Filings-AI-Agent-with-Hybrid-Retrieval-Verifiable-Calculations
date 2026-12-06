"""Document checkpoints, retrieval manifests, and durable local vector reuse."""

import sqlite3
import struct
from collections import Counter, defaultdict
from collections.abc import Callable, Generator, Sequence
from contextlib import closing
from pathlib import Path
from typing import Literal, Protocol

from cpai.contracts import Contract
from cpai.data.models import DataError, Digest, canonical, digest
from cpai.data.store import MAX_SNAPSHOT, _store_once, read_file, safe_path
from cpai.sec.corpus import Document, SecSnapshot, SecStore
from cpai.sec.facts import Fact, ParsedFiling

from .chunks import Chunk, Strategy, Tokenizer, build, strategy_hash
from .model import DIMENSIONS, validate_vector
from .table_context import source_table_context

ROOT = Path(".local/cpai-m2")
PACK = struct.Struct(f"<{DIMENSIONS}f")


class ChunkSet(Contract):
    accession: str
    parsed: Digest
    chunks: tuple[Chunk, ...]
    statistics: dict[str, int]


class Receipt(Contract):
    accession: str
    parsed: Digest
    object_hash: Digest
    count: int


class Manifest(Contract):
    version: Literal[1] = 1
    corpus: Digest
    strategy: Strategy
    chunker: Digest
    tokenizer: Digest
    documents: tuple[Receipt, ...]

    @property
    def id(self) -> str:
        return digest(canonical(self))


def verify_chunks(
    doc: ParsedFiling, chunks: Sequence[Chunk], tokenizer: Tokenizer
) -> dict[str, int]:
    coverage: dict[int, list[tuple[int, int]]] = defaultdict(list)
    stats: Counter[str] = Counter()
    seen: set[str] = set()
    for position, chunk in enumerate(chunks):
        if (
            chunk.order != position
            or chunk.accession != doc.filing.accession
            or chunk.id in seen
            or len(chunk.spans) == 0
            or tokenizer.count(chunk.text) != chunk.tokens
        ):
            raise DataError("retrieval_chunk_verification_mismatch")
        seen.add(chunk.id)
        stats[f"kind_{chunk.kind}"] += 1
        if chunk.table_context:
            stats[f"table_{chunk.table_context}"] += 1
        for span in chunk.spans:
            if not 0 <= span.ordinal < len(doc.blocks):
                raise DataError("retrieval_chunk_span_ordinal")
            block = doc.blocks[span.ordinal]
            if (
                block.id != span.block
                or not 0 <= span.start < span.end <= len(block.text)
                or block.text[span.start : span.end] not in chunk.text
            ):
                raise DataError("retrieval_chunk_span_mismatch")
            coverage[span.ordinal].append((span.start, span.end))
            stats["provenance_references"] += 1
    for ordinal, block in enumerate(doc.blocks):
        if not block.text:
            stats["empty_blocks"] += 1
            continue
        cursor = 0
        for start, end in sorted(coverage[ordinal]):
            if start > cursor:
                break
            cursor = max(cursor, end)
        if cursor != len(block.text):
            raise DataError("retrieval_chunk_source_gap")
        stats["covered_nonempty_blocks"] += 1
    return dict(stats)


class ChunkStore:
    def __init__(self, root: Path = ROOT) -> None:
        self.root = safe_path(root)

    def _put(self, path: Path, data: bytes) -> None:
        if len(data) > MAX_SNAPSHOT:
            raise DataError("retrieval_checkpoint_too_large")
        safe_path(path.parent).mkdir(mode=0o700, parents=True, exist_ok=True)
        _store_once(path, data)

    def load(self, receipt: Receipt) -> ChunkSet:
        raw = read_file(self.root / "chunks" / receipt.object_hash, MAX_SNAPSHOT)
        if digest(raw) != receipt.object_hash:
            raise DataError("retrieval_chunk_digest_mismatch")
        result = ChunkSet.model_validate_json(raw)
        if (result.accession, result.parsed, len(result.chunks)) != (
            receipt.accession,
            receipt.parsed,
            receipt.count,
        ):
            raise DataError("retrieval_chunk_receipt_mismatch")
        return result

    def stage(
        self,
        sec: SecStore,
        snapshot: SecSnapshot,
        strategy: Strategy,
        tok: Tokenizer,
        *,
        accessions: frozenset[str] | None = None,
    ) -> Generator[tuple[Receipt, ChunkSet, bool], None, None]:
        scopes = {ref.accession for ref in snapshot.documents}
        if accessions is not None and (not accessions or accessions - scopes):
            raise DataError("retrieval_invalid_document_selection")
        issuers = {issuer.cik: issuer for issuer in snapshot.acquisition.issuers}
        filings = {filing.accession: filing for filing in snapshot.acquisition.filings}
        for ref in snapshot.documents:
            if accessions is not None and ref.accession not in accessions:
                continue
            marker = self.root / "checkpoints" / strategy_hash(strategy, tok) / ref.parsed
            try:
                receipt = Receipt.model_validate_json(read_file(marker, 1024))
            except FileNotFoundError:
                document = sec.document(ref)
                if document.filing != filings[ref.accession]:
                    raise DataError("retrieval_snapshot_filing_mismatch") from None
                chunks = tuple(
                    build(document, issuers[document.filing.cik], ref.parsed, strategy, tok)
                )
                stats = verify_chunks(document, chunks, tok)
                result = ChunkSet(
                    accession=ref.accession,
                    parsed=ref.parsed,
                    chunks=chunks,
                    statistics=stats,
                )
                data = canonical(result)
                receipt = Receipt(
                    accession=ref.accession,
                    parsed=ref.parsed,
                    object_hash=digest(data),
                    count=len(chunks),
                )
                self._put(self.root / "chunks" / receipt.object_hash, data)
                self._put(marker, canonical(receipt))
                yield receipt, result, False
            else:
                if (receipt.accession, receipt.parsed) != (ref.accession, ref.parsed):
                    raise DataError("retrieval_chunk_checkpoint_mismatch")
                yield receipt, self.load(receipt), True

    def seal(
        self,
        snapshot: SecSnapshot,
        strategy: Strategy,
        tok: Tokenizer,
        receipts: Sequence[Receipt],
    ) -> Manifest:
        if [(r.accession, r.parsed) for r in receipts] != [
            (r.accession, r.parsed) for r in snapshot.documents
        ] or any(not r.count for r in receipts):
            raise DataError("retrieval_incomplete_chunk_manifest")
        manifest = Manifest(
            corpus=snapshot.id,
            strategy=strategy,
            chunker=strategy_hash(strategy, tok),
            tokenizer=tok.fingerprint,
            documents=tuple(receipts),
        )
        self._put(self.root / "manifests" / manifest.id, canonical(manifest))
        return manifest

    def manifest(self, key: str) -> Manifest:
        if len(key) != 64 or any(char not in "0123456789abcdef" for char in key):
            raise DataError("retrieval_invalid_manifest_id")
        raw = read_file(self.root / "manifests" / key, MAX_SNAPSHOT)
        if digest(raw) != key:
            raise DataError("retrieval_manifest_digest_mismatch")
        return Manifest.model_validate_json(raw)


class Encoder(Protocol):
    profile: str

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]: ...


class Vectors:
    """Each transaction commits one batch. The content key is shared across generations."""

    def __init__(self, root: Path = ROOT) -> None:
        self.path = safe_path(root / "vectors.sqlite3")
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with closing(self.connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS vectors (
                    profile TEXT NOT NULL, text_hash TEXT NOT NULL, vector BLOB NOT NULL,
                    CHECK(length(profile) = 64 AND length(text_hash) = 64),
                    CHECK(length(vector) = 1536), PRIMARY KEY (profile,text_hash)
                ) WITHOUT ROWID
            """)
            db.commit()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=15)
        connection.execute("PRAGMA max_page_count=450000")
        return connection

    def load(
        self,
        profile: str,
        keys: Sequence[str],
        *,
        db: sqlite3.Connection,
    ) -> dict[str, tuple[float, ...]]:
        if not 1 <= len(keys) <= 64:
            raise DataError("retrieval_invalid_embedding_batch")
        slots = ",".join("?" for _ in keys)
        result = {
            key: PACK.unpack(body)
            for key, body in db.execute(
                f"SELECT text_hash,vector FROM vectors WHERE profile=? AND text_hash IN ({slots})",
                (profile, *keys),
            )
        }
        for vector in result.values():
            validate_vector(vector)
        return result

    def fill(
        self,
        encoder: Encoder,
        chunks: Sequence[Chunk],
        batch: int,
        *,
        before_batch: Callable[[], None] | None = None,
    ) -> tuple[int, int]:
        if not 1 <= batch <= 64:
            raise DataError("retrieval_invalid_embedding_batch")
        unique = {chunk.text_hash: chunk for chunk in chunks}
        ordered = sorted(unique.values(), key=lambda chunk: (chunk.tokens, chunk.text_hash))
        generated = 0
        with closing(self.connect()) as db:
            for start in range(0, len(ordered), batch):
                if before_batch:
                    before_batch()
                items = ordered[start : start + batch]
                existing = self.load(encoder.profile, [chunk.text_hash for chunk in items], db=db)
                pending = [chunk for chunk in items if chunk.text_hash not in existing]
                if not pending:
                    continue
                vectors = encoder.encode([chunk.text for chunk in pending])
                if len(vectors) != len(pending):
                    raise DataError("retrieval_batch_size_mismatch")
                writes = []
                for chunk, vector in zip(pending, vectors, strict=True):
                    validate_vector(vector)
                    payload = PACK.pack(*vector)
                    validate_vector(PACK.unpack(payload))
                    writes.append((encoder.profile, chunk.text_hash, payload))
                with db:
                    before = db.total_changes
                    db.executemany("INSERT OR IGNORE INTO vectors VALUES (?,?,?)", writes)
                    generated += db.total_changes - before
        return generated, len(chunks) - generated


def evidence(
    sec: SecStore,
    snapshot: SecSnapshot,
    ref: Document,
    chunk: Chunk,
    *,
    facts: bool = False,
) -> dict[str, object]:
    return evidence_batch(sec, snapshot, ref, [chunk], facts=facts)[chunk.id]


def evidence_batch(
    sec: SecStore,
    snapshot: SecSnapshot,
    ref: Document,
    chunks: Sequence[Chunk],
    *,
    facts: bool = False,
    surrounding: int = 0,
) -> dict[str, dict[str, object]]:
    if any(chunk.accession != ref.accession for chunk in chunks) or ref not in snapshot.documents:
        raise DataError("retrieval_evidence_outside_snapshot")
    doc = sec.document(ref)
    artifact = next((a for a in snapshot.acquisition.artifacts if a.url == doc.filing.url), None)
    if artifact is None or artifact.sha256 != ref.asset:
        raise DataError("retrieval_evidence_source_missing")
    try:
        sec.cache.raw(artifact)
    except FileNotFoundError as exc:
        raise DataError("retrieval_evidence_source_missing") from exc
    return {
        chunk.id: _resolved_evidence(doc, snapshot, ref, chunk, facts, surrounding)
        for chunk in chunks
    }


def _resolved_evidence(
    doc: ParsedFiling,
    snapshot: SecSnapshot,
    ref: Document,
    chunk: Chunk,
    facts: bool,
    surrounding: int = 0,
) -> dict[str, object]:
    resolved = []
    ids = set()
    for span in chunk.spans:
        if not 0 <= span.ordinal < len(doc.blocks):
            raise DataError("retrieval_chunk_span_ordinal")
        block = doc.blocks[span.ordinal]
        quote = block.text[span.start : span.end]
        if (
            block.id != span.block
            or not 0 <= span.start < span.end <= len(block.text)
            or quote not in chunk.text
        ):
            raise DataError("retrieval_chunk_span_mismatch")
        ids.add(block.id)
        coordinates = span.model_dump(mode="json")
        if surrounding and block.kind in ("paragraph", "footnote"):
            start = max(0, span.start - surrounding)
            end = min(len(block.text), span.end + surrounding)
            coordinates.update(
                start=start,
                end=end,
                indexed_start=span.start,
                indexed_end=span.end,
            )
            quote = block.text[start:end]
        resolved.append(
            {
                **coordinates,
                "locator": block.source.model_dump(mode="json"),
                "item": block.item,
                "table": block.table.model_dump(mode="json") if block.table else None,
                "row": block.row,
                "column": block.column,
                "row_span": block.row_span,
                "column_span": block.column_span,
                "headers": block.headers,
                "quote": quote,
            }
        )
    matched: list[Fact] = [fact for fact in doc.facts if fact.block_id in ids] if facts else []
    result: dict[str, object] = {
        "corpus": snapshot.id,
        "accession": ref.accession,
        "source_url": doc.filing.url,
        "source_digest": ref.asset,
        "parsed_digest": ref.parsed,
        "spans": resolved,
        "facts": [fact.model_dump(mode="json") for fact in matched],
    }
    if chunk.table_context in ("unresolved", "limited"):
        result["table_context"] = {
            "indexed_status": chunk.table_context,
            "source_context_by_cell": source_table_context(doc.blocks, chunk),
        }
    return result
