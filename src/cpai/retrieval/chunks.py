"""Section and table chunks anchored in immutable SEC parser blocks."""

import re
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from cpai.contracts import Contract
from cpai.data.models import DataError, Digest, Issuer, identifier
from cpai.sec.facts import ParsedFiling
from cpai.sec.html import ITEM, Block

Strategy = Literal["section-table", "fixed"]
Role = Literal["body", "heading", "header", "row_label", "footnote"]
Kind = Literal["narrative", "table", "fixed"]
TARGET = 384
WINDOW = 256
OVERLAP = 32
CHUNKER = "cpai-chunker-v2"
UNITS = re.compile(
    r"\b(?:in (?:millions|billions|thousands|dollars)|(?:dollars|amounts) in |"
    r"per share amounts|except per share)\b",
    re.I,
)
YEAR = re.compile(r"(?:FY\s*)?(?:19|20)[0-9]{2}", re.I)
AMOUNT = re.compile(r"\(?[-−+ ]*[$€£]?\s*\d[\d,. ]*[%)]*")
NOTE = re.compile(r"^\s*(\(\d{1,2}\)|\[\d{1,2}\]|[*†‡]+)\s*")
NOTE_MARKER = re.compile(r"\(\d{1,2}\)|\[\d{1,2}\]|[*†‡]+")
TITLE = re.compile(
    r"(?:consolidated|condensed|combined|interim)\s+(?:consolidated\s+)?"
    r"(?:statements?\b|balance sheets?\b)|(?:note\s+\d+\b|risk factors\b|"
    r"management.s discussion\b|financial statements\b|liquidity and capital resources\b)",
    re.I,
)


class Tokenizer(Protocol):
    fingerprint: str

    def count(self, text: str) -> int:
        """Count the complete encoder input, including special tokens."""
        ...

    def offsets(self, text: str) -> list[tuple[int, int]]:
        """Return character spans for content tokens without special tokens."""
        ...


class Span(Contract):
    block: Digest
    ordinal: int
    start: int
    end: int
    role: Role


class Chunk(Contract):
    id: Digest
    accession: str
    parent: Digest
    order: int
    kind: Kind
    item: str | None
    headings: tuple[str, ...]
    text: str
    text_hash: Digest
    tokens: int
    spans: tuple[Span, ...]
    table_context: Literal["headers", "unresolved", "layout", "limited"] | None


@dataclass(frozen=True, slots=True)
class Piece:
    ordinal: int
    block: Block
    start: int = 0
    end: int | None = None
    role: Role = "body"
    separator: str = "\n"

    @property
    def text(self) -> str:
        return self.block.text[self.start : self.end]

    def span(self) -> Span:
        return Span(
            block=self.block.id,
            ordinal=self.ordinal,
            start=self.start,
            end=len(self.block.text) if self.end is None else self.end,
            role=self.role,
        )

    def as_role(self, role: Role, separator: str = "\n") -> "Piece":
        return Piece(self.ordinal, self.block, self.start, self.end, role, separator)


def strategy_hash(strategy: Strategy, tok: Tokenizer) -> str:
    return identifier(CHUNKER, strategy, TARGET, WINDOW, OVERLAP, tok.fingerprint)


def _join(parts: Sequence[Piece]) -> str:
    return "".join(
        (part.separator if index else "") + part.text for index, part in enumerate(parts)
    )


def _split(piece: Piece, tok: Tokenizer, prefix: str, limit: int) -> Iterator[Piece]:
    if tok.count(prefix + piece.separator + piece.text) <= limit:
        yield piece
        return
    text = piece.text
    offsets = tok.offsets(text)
    start = 0
    first = 0
    while start < len(text):
        last = min(first + limit, len(offsets))
        end = len(text) if last == len(offsets) else offsets[last][0]
        while end <= start or tok.count(prefix + piece.separator + text[start:end]) > limit:
            last -= 1
            if last <= first:
                raise DataError("retrieval_unrepresentable_token_span")
            end = offsets[last][0]
        yield Piece(
            piece.ordinal,
            piece.block,
            start + piece.start,
            end + piece.start,
            piece.role,
            piece.separator,
        )
        start, first = end, last


def _pack(
    units: Iterable[Sequence[Piece]],
    prefix: Sequence[Piece],
    label: str,
    tok: Tokenizer,
    *,
    overlap: bool = False,
    table: bool = False,
) -> Iterator[tuple[Piece, ...]]:
    ready: tuple[Piece, ...] = tuple(prefix)
    prefix_text = label + "\n" + _join(ready)
    carry: tuple[Piece, ...] = ()
    previous: tuple[Piece, ...] = ()
    for unit in units:
        parts: Iterable[Sequence[Piece]] = (unit,)
        if tok.count(prefix_text + "\n" + _join(unit)) > TARGET:
            if table and _financial(unit) and not _header(unit):
                row_label = next(_split(unit[0], tok, prefix_text, 220)).as_role("row_label")
                repeated = prefix_text + "\n" + row_label.text
                parts = (
                    *((fragment,) for fragment in _split(unit[0], tok, prefix_text, TARGET)),
                    *(
                        (row_label, fragment)
                        for piece in unit[1:]
                        for fragment in _split(piece, tok, repeated, TARGET)
                    ),
                )
            else:
                parts = (
                    (fragment,)
                    for piece in unit
                    for fragment in _split(piece, tok, prefix_text, TARGET)
                )
        for part_seq in parts:
            part = tuple(part_seq)
            candidate = (*ready, *carry, *part)
            if carry and tok.count(label + "\n" + _join(candidate)) > TARGET:
                yield (*ready, *carry)
                use_previous = (
                    overlap
                    and tok.count(_join(previous)) <= 96
                    and tok.count(label + "\n" + _join((*ready, *previous, *part))) <= TARGET
                )
                carry = (*previous, *part) if use_previous else part
            else:
                carry = (*carry, *part)
            previous = part
    if carry:
        yield (*ready, *carry)


def _fixed(pieces: Sequence[Piece], tok: Tokenizer) -> Iterator[tuple[str, tuple[Piece, ...]]]:
    if not pieces:
        return
    content = _join(pieces)
    offsets = tok.offsets(content)
    if not offsets:
        yield content, tuple(pieces)
        return
    positions: list[int] = []
    cursor = 0
    for piece in pieces:
        positions.append(cursor)
        cursor += len(piece.text) + 1
    first = 0
    while first < len(offsets):
        last = min(first + WINDOW, len(offsets))
        start = 0 if not first else offsets[first][0]
        end = len(content) if last == len(offsets) else offsets[last][0]
        while tok.count(content[start:end]) > WINDOW + 2:
            last -= 1
            if last <= first + OVERLAP:
                raise DataError("retrieval_unrepresentable_token_span")
            end = offsets[last][0]
        text = content[start:end]
        spans = []
        for index in range(bisect_right(positions, start) - 1, len(pieces)):
            pos, piece = positions[index], pieces[index]
            if pos >= end:
                break
            low, high = max(start - pos, 0), min(end - pos, len(piece.text))
            if low < high:
                spans.append(Piece(piece.ordinal, piece.block, low, high))
        if spans:
            yield text, tuple(spans)
        if last == len(offsets):
            break
        first = last - OVERLAP


def _table_key(block: Block) -> tuple[int, int] | None:
    if block.table is None:
        return None
    return block.table.line, block.table.column


def _header(row: Sequence[Piece]) -> bool:
    texts = [piece.text for piece in row]
    return (
        all(piece.block.header or YEAR.fullmatch(piece.text) for piece in row)
        or (len(texts) == 1 and bool(UNITS.search(texts[0])))
        or (len(texts) > 1 and all(YEAR.fullmatch(t) for t in texts[1:]))
    )


def _financial(row: Sequence[Piece]) -> bool:
    return len(row) > 1 and any(AMOUNT.fullmatch(piece.text) for piece in row[1:])


def _rows(pieces: Sequence[Piece]) -> Iterator[tuple[Piece, ...]]:
    current: list[Piece] = []
    for piece in pieces:
        if current and (piece.block.row is None or current[-1].block.row != piece.block.row):
            yield tuple(current)
            current.clear()
        current.append(piece if not current else piece.as_role("body", " | "))
    if current:
        yield tuple(current)


TableContext = Literal["headers", "unresolved", "layout", "limited"]


def _table(
    pieces: Sequence[Piece],
    context: Sequence[Piece],
    notes: Sequence[Piece],
    label: str,
    tok: Tokenizer,
) -> Iterator[tuple[tuple[Piece, ...], TableContext]]:
    rows = list(_rows(pieces))
    data_table = any(_financial(row) for row in rows)
    headers: list[Piece] = []
    group: list[Sequence[Piece]] = []
    active_label: Piece | None = None
    footer = [
        note.as_role("footnote")
        for note in notes
        if (marker := NOTE.match(note.text))
        and any(marker[1] in NOTE_MARKER.findall(piece.text) for piece in pieces)
    ]

    def emit() -> Iterator[tuple[tuple[Piece, ...], TableContext]]:
        if not group:
            return
        budget = 144
        prefix: list[Piece] = []
        candidates = [*headers, *context]
        if active_label is not None:
            candidates.append(active_label.as_role("row_label"))
        candidates.extend(footer)
        for piece in candidates:
            if tok.count(label + "\n" + _join((*prefix, piece))) <= budget:
                prefix.append(piece)
        status: TableContext = "headers" if headers else "unresolved" if data_table else "layout"
        if len(prefix) != len(candidates):
            status = "limited"
        for packed in _pack(group, prefix, label, tok, table=True):
            yield packed, status

    last_header = False
    for row in rows:
        first = row[0]
        is_header = first.block.kind == "caption" or (data_table and _header(row))
        # A contiguous new header band replaces the prior column headers after a data band.
        if is_header and group and not last_header and any(_financial(r) for r in group):
            yield from emit()
            group.clear()
            headers.clear()
        if is_header:
            headers.extend(piece.as_role("header", piece.separator) for piece in row)
        elif data_table and len(row) == 1 and first.text.endswith(":"):
            yield from emit()
            group.clear()
            active_label = first
        group.append(row)
        last_header = is_header
    yield from emit()


@dataclass(frozen=True, slots=True)
class Draft:
    kind: Kind
    sections: tuple[Piece, ...]
    parts: tuple[Piece, ...]
    text: str
    table_context: TableContext | None = None

    @property
    def primary(self) -> Piece:
        return next(part for part in self.parts if part.role == "body")


def _structured(
    pieces: Sequence[Piece],
    label: str,
    tok: Tokenizer,
) -> Iterator[Draft]:
    tables: dict[tuple[int, int], list[Piece]] = defaultdict(list)
    for piece in pieces:
        key = _table_key(piece.block)
        if key is not None:
            tables[key].append(piece)
    ends = {group[-1].ordinal: key for key, group in tables.items()}
    nearby: dict[tuple[int, int], list[Piece]] = defaultdict(list)
    active_table = None
    for piece in pieces:
        key = _table_key(piece.block)
        if key is not None:
            active_table = ends.get(piece.ordinal)
        elif piece.block.kind == "footnote" and active_table is not None:
            nearby[active_table].append(piece)
        else:
            active_table = None

    headings: tuple[Piece, ...] = ()
    context: tuple[Piece, ...] = ()
    narrative: list[Piece] = []
    visited: set[tuple[int, int]] = set()

    def flush() -> Iterator[Draft]:
        for packed in _pack(((p,) for p in narrative), context, label, tok, overlap=True):
            yield Draft("narrative", headings, packed, label + "\n" + _join(packed))
        narrative.clear()

    for index, part in enumerate(pieces):
        block = part.block
        table = _table_key(block)
        if table is not None:
            if table in visited:
                continue
            yield from flush()
            visited.add(table)
            prelude = tuple(
                piece.as_role("header")
                for piece in pieces[max(0, index - 4) : index]
                if piece.block.table is None and len(piece.text) <= 180 and UNITS.search(piece.text)
            )
            for packed, status in _table(
                tables[table], (*context, *prelude), nearby[table], label, tok
            ):
                yield Draft("table", headings, packed, label + "\n" + _join(packed), status)
            continue
        heading = block.kind == "heading" or (len(part.text) <= 110 and TITLE.match(part.text))
        if heading or (headings and block.item != headings[-1].block.item):
            yield from flush()
            retained = (
                headings[:1]
                if headings
                and ITEM.match(headings[0].text)
                and block.item == headings[0].block.item
                else ()
            )
            if heading and ITEM.match(part.text):
                retained = ()
            headings = (*retained, part.as_role("heading")) if heading else retained
            context = tuple(p for p in headings if tok.count(label + "\n" + p.text) <= 75)
        narrative.append(part)
    yield from flush()


def build(
    doc: ParsedFiling, issuer: Issuer, parsed: str, strategy: Strategy, tok: Tokenizer
) -> Iterator[Chunk]:
    filing = doc.filing
    if filing.cik != issuer.cik:
        raise DataError("retrieval_issuer_mismatch")
    period = filing.reported
    label = f"{issuer.ticker} {filing.form} FY{period.fy} {period.fp} {period.end}"
    pieces = [Piece(i, block) for i, block in enumerate(doc.blocks) if block.text]
    version = strategy_hash(strategy, tok)
    drafts: Iterable[Draft]
    if strategy == "fixed":
        drafts = (Draft("fixed", (), spans, text) for text, spans in _fixed(pieces, tok))
    else:
        drafts = sorted(
            _structured(pieces, label, tok),
            key=lambda d: (d.primary.ordinal, d.primary.start),
        )
    for order, draft in enumerate(drafts):
        text_hash = identifier("cpai-embedding-text-v1", draft.text)
        spans = tuple(part.span() for part in draft.parts)
        item = draft.primary.block.item
        parent = identifier("cpai-section-v1", parsed, item, [p.block.id for p in draft.sections])
        chunk_id = identifier(
            "cpai-chunk-v1",
            parsed,
            version,
            order,
            parent,
            text_hash,
            [span.model_dump(mode="json") for span in spans],
        )
        tokens = tok.count(draft.text)
        if not 0 < tokens <= 512:
            raise DataError("retrieval_chunk_token_limit")
        yield Chunk(
            id=chunk_id,
            accession=filing.accession,
            parent=parent,
            order=order,
            kind=draft.kind,
            item=item,
            headings=tuple(p.text for p in draft.sections),
            text=draft.text,
            text_hash=text_hash,
            tokens=tokens,
            spans=spans,
            table_context=draft.table_context,
        )
