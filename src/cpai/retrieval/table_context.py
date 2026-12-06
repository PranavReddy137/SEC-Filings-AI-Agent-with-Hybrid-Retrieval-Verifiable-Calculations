"""Resolve explicit table context from the original parsed filing at read time."""

import re
from collections import defaultdict
from collections.abc import Sequence

from cpai.sec.html import DATE_HEADER, Block, Locator

from .chunks import AMOUNT, UNITS, Chunk

WEEK_BAND = re.compile(
    r"^(?:[1-9][0-9]?|twelve|thirteen|twenty[ -]six|thirty[ -]nine|fifty[ -]two|fifty[ -]three)"
    r"\s+weeks?\s+ended\b",
    re.I,
)


def _overlaps_columns(a: Block, b: Block) -> bool:
    return (
        a.column is not None
        and b.column is not None
        and a.column < b.column + b.column_span
        and b.column < a.column + a.column_span
    )


def source_table_context(
    blocks: Sequence[Block], chunk: Chunk
) -> dict[str, list[dict[str, object]]]:
    """Return same-table context, without changing a chunk or asserting a numeric fact."""
    if chunk.table_context not in ("unresolved", "limited"):
        return {}
    cells = [
        blocks[s.ordinal]
        for s in chunk.spans
        if s.role == "body" and blocks[s.ordinal].row is not None
    ]
    tables = {cell.table for cell in cells}
    rows: dict[Locator | None, dict[int, list[Block]]] = defaultdict(lambda: defaultdict(list))
    explicit: dict[tuple[Locator | None, str], list[Block]] = defaultdict(list)
    for block in blocks:
        if block.table not in tables or block.row is None or not block.text:
            continue
        rows[block.table][block.row].append(block)
        if block.source.html_id:
            explicit[block.table, block.source.html_id].append(block)

    def ref(block: Block, kind: str) -> dict[str, object]:
        return {
            "kind": kind,
            "block": block.id,
            "locator": block.source.model_dump(mode="json"),
            "row": block.row,
            "column": block.column,
            "row_span": block.row_span,
            "column_span": block.column_span,
            "quote": block.text,
        }

    context = {}
    for cell in cells:
        assert cell.row is not None
        if not AMOUNT.fullmatch(cell.text):
            continue
        links = {}
        for header_id in cell.headers:
            matches = explicit[cell.table, header_id]
            if len(matches) == 1 and matches[0].id != cell.id:
                links[matches[0].id] = ref(matches[0], "explicit_header")
        # Only an earlier band can describe this cell. A single duration marker is a
        # table-wide band; several markers must overlap the cell's physical columns.
        for row, items in reversed(rows[cell.table].items()):
            if row >= cell.row:
                continue
            periods = [b for b in items if DATE_HEADER.search(b.text) or WEEK_BAND.search(b.text)]
            matches = [
                b
                for b in periods
                if _overlaps_columns(b, cell)
                or (len(items) == 1 and bool(WEEK_BAND.search(b.text)))
            ]
            if not matches:
                continue
            for block in matches:
                links.setdefault(block.id, ref(block, "preceding_period"))
            for block in items:
                if len(block.text) <= 160 and UNITS.search(block.text):
                    links.setdefault(block.id, ref(block, "same_band_unit"))
            break
        if links:
            context[cell.id] = list(links.values())
    return context
