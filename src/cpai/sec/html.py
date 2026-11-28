"""Inert HTML tree, source coordinates, and ordered filing blocks."""

import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Final, Literal
from unicodedata import normalize

from cpai.contracts import Contract
from cpai.data.models import DataError, Digest, identifier

PARSER: Final = "cpai-sec-html-v2"
VOID = frozenset(
    [
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    ]
)
OMIT = frozenset(
    (
        "head",
        "script",
        "style",
        "template",
        "iframe",
        "object",
        "ix:header",
        "ix:hidden",
    )
)
BREAK_P = frozenset(
    ("p", "div", "table", "section", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol")
)
HEADINGS = frozenset(("h1", "h2", "h3", "h4", "h5", "h6"))
FOOTNOTE = re.compile(r"^\s*(?:\([0-9]{1,2}\)|\[[0-9]{1,2}\]|[*†‡])\s+")
DATE_HEADER = re.compile(
    r"^(?:three|six|nine|twelve|3|6|9|12) months ended\b|"
    r"^(?:fiscal )?years? ended\b|^as of\b|"
    r"^(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.? "
    r"[0-9]{1,2},? (?:19|20)[0-9]{2}$",
    re.I,
)
ITEM = re.compile(r"\s*(?:(?:part\s+[ivx]+\s*[-–.: ]+)?item\s+\d{1,2}[a-z]?)\b", re.I)


@dataclass(eq=False, slots=True)
class Node:
    tag: str
    attrs: dict[str, str]
    pos: tuple[int, int]
    parent: "Node | None" = field(repr=False)
    content: "list[str | Node]" = field(default_factory=list, repr=False)

    def ancestors(self) -> list["Node"]:
        items = [self]
        while items[-1].parent is not None:
            parent = items[-1].parent
            assert parent is not None
            items.append(parent)
        return items

    def inside(self, *tags: str) -> "Node | None":
        return next((n for n in self.ancestors() if n.tag in tags), None)

    def children(self, suffix: str) -> list["Node"]:
        return [n for n in self.content if isinstance(n, Node) and n.tag.split(":")[-1] == suffix]

    def qname(self, name: str) -> tuple[str, str] | None:
        if not re.fullmatch(r"(?:[\w.-]+:)?[\w.-]+", name):
            return None
        prefix, _, local = name.rpartition(":")
        key = f"xmlns:{prefix.lower()}" if prefix else "xmlns"
        uri = next((n.attrs[key] for n in self.ancestors() if key in n.attrs), "")
        return uri, local

    def locally_hidden(self) -> bool:
        return (
            self.tag in OMIT
            or "hidden" in self.attrs
            or bool(
                re.search(
                    r"(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*hidden)\b",
                    self.attrs.get("style", ""),
                    re.I,
                )
            )
        )

    def hidden(self) -> bool:
        return any(n.locally_hidden() for n in self.ancestors())

    def text(self, *, skip: frozenset[str] = frozenset(), visible: bool = False) -> str:
        def pieces(node: Node) -> list[str]:
            if node.tag in skip or node.tag in OMIT or (visible and node.locally_hidden()):
                return []
            result = []
            for child in node.content:
                if isinstance(child, str):
                    result.append(child)
                elif child.tag == "br":
                    result.append(" ")
                elif child.tag in BREAK_P:
                    result.extend((" ", *pieces(child), " "))
                else:
                    result.extend(pieces(child))
            return result

        return clean("".join(pieces(self)))


def clean(value: str) -> str:
    return normalize("NFC", " ".join(value.split()))


class FilingHTML(HTMLParser):
    def __init__(self, source: bytes) -> None:
        super().__init__(convert_charrefs=True)
        self.stack = [Node("root", {}, (0, 0), None)]
        self.nodes: list[Node] = []
        self.encoding = "utf-8"
        try:
            content = source.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            if not re.search(
                rb"charset\s*=\s*['\"]?(?:windows-1252|iso-8859-1)", source[:16384], re.I
            ):
                raise DataError("sec_html_encoding") from exc
            self.encoding = "windows-1252"
            content = source.decode("cp1252", errors="replace")
        try:
            self.feed(content)
            self.close()
        except (AssertionError, RecursionError) as exc:
            raise DataError("sec_invalid_html") from exc
        if not any(n.tag == "body" for n in self.nodes):
            raise DataError("sec_html_missing_body")

    def handle_data(self, data: str) -> None:
        self.stack[-1].content.append(data)

    def _close(self, tags: frozenset[str], boundary: frozenset[str] = frozenset()) -> None:
        for i in range(len(self.stack) - 1, 0, -1):
            tag = self.stack[i].tag
            if tag in tags:
                del self.stack[i:]
                break
            if tag in boundary:
                break

    def _start(self, tag: str, attrs: list[tuple[str, str | None]], single: bool = False) -> None:
        if len(self.stack) >= 160 or len(self.nodes) >= 250000:
            raise DataError("sec_html_complexity")
        if tag in BREAK_P:
            self._close(frozenset(("p",)), frozenset(("td", "th")))
        if tag in ("tr", "td", "th"):
            autoclose = {"td", "th"} | ({"tr"} if tag == "tr" else set())
            while self.stack[-1].inside(*autoclose, "table") is not None:
                nearest = self.stack[-1].inside(*autoclose, "table")
                if nearest is None or nearest.tag == "table":
                    break
                self._close(frozenset((nearest.tag,)), frozenset(("table",)))
        attrs_dict = {key: value or "" for key, value in attrs}
        line, column = self.getpos()
        node = Node(tag, attrs_dict, (line, column + 1), self.stack[-1])
        self.stack[-1].content.append(node)
        self.nodes.append(node)
        if not single and tag not in VOID:
            self.stack.append(node)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._start(tag, attrs)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._start(tag, attrs, single=True)

    def handle_endtag(self, tag: str) -> None:
        self._close(frozenset((tag,)))


class Locator(Contract):
    line: int
    column: int
    html_id: str | None = None


def locator(node: Node) -> Locator:
    return Locator(line=node.pos[0], column=node.pos[1], html_id=node.attrs.get("id") or None)


class Block(Contract):
    id: Digest
    kind: Literal["heading", "paragraph", "caption", "cell", "footnote"]
    item: str | None
    text: str
    source: Locator
    table: Locator | None = None
    row: int | None = None
    column: int | None = None
    row_span: int = 1
    column_span: int = 1
    header: bool = False
    headers: tuple[str, ...] = ()


def spans(node: Node, attr: str) -> int:
    raw = node.attrs.get(attr, "")
    return max(1, min(100, int(raw))) if re.fullmatch(r"[0-9]{1,3}", raw) else 1


def blocks(tree: FilingHTML, accession: str, asset_digest: str) -> tuple[Block, ...]:
    result = []
    seen: set[tuple[str | None, str, str]] = set()
    row_ids: dict[Node, int] = {}
    next_row: dict[Node, int] = {}
    next_column: dict[Node, int] = {}
    occupied: dict[Node, dict[int, int]] = {}
    item = None
    leaf_divs = {
        node.parent
        for node in tree.nodes
        if node.tag in ("div", "p", "table", *HEADINGS) and node.parent is not None
    }
    for node in tree.nodes:
        table = node.inside("table")
        if node.inside("body") is None or node.hidden():
            continue
        kind: Literal["heading", "paragraph", "caption", "cell", "footnote"]
        text = ""
        if node.tag in ("td", "th") and table is not None:
            row = node.inside("tr")
            if row is None or row.inside("table") is not table:
                continue
            if row not in row_ids:
                next_row[table] = next_row.get(table, 0) + 1
                row_ids[row] = next_row[table]
            row_num = row_ids[row]
            col_slots = occupied.setdefault(table, {})
            cursor = next_column.get(row, 1)
            width, height = spans(node, "colspan"), spans(node, "rowspan")
            while any(col_slots.get(col, 0) >= row_num for col in range(cursor, cursor + width)):
                cursor += 1
            for col in range(cursor, cursor + width):
                col_slots[col] = row_num + height - 1
            next_column[row] = cursor + width
            source = locator(node)
            text = node.text(skip=frozenset(("table",)), visible=True)
            result.append(
                Block(
                    id=identifier(PARSER, accession, asset_digest, node.pos, text),
                    kind="cell",
                    item=item,
                    text=text,
                    source=source,
                    table=locator(table),
                    row=row_num,
                    column=cursor,
                    row_span=height,
                    column_span=width,
                    header=(
                        node.tag == "th"
                        or node.attrs.get("scope") in ("row", "col")
                        or (len(text) < 80 and bool(DATE_HEADER.search(text)))
                    ),
                    headers=tuple(node.attrs.get("headers", "").split()),
                )
            )
            continue
        if node.tag == "caption" and table is not None:
            kind = "caption"
        elif node.tag in ("ix:footnote", "footnote") or node.attrs.get("role") == "doc-footnote":
            kind = "footnote"
        elif table is not None:
            continue
        elif node.tag in HEADINGS:
            kind = "heading"
        elif node.tag in ("p", "li", "blockquote") or (node.tag == "div" and node not in leaf_divs):
            kind = "paragraph"
        else:
            continue
        text = node.text(skip=frozenset(("table",)), visible=True)
        if not text:
            continue
        if kind == "paragraph" and FOOTNOTE.match(text):
            kind = "footnote"
        marker = ITEM.match(text)
        if (
            marker
            and len(text) <= 160
            and node.inside("a") is None
            and not re.search(r"\.{3,}", text)
        ):
            item = clean(marker.group()).upper()
            kind = "heading"
        key = (item, kind, text)
        if kind == "paragraph" and key in seen:
            continue
        seen.add(key)
        result.append(
            Block(
                id=identifier(PARSER, accession, asset_digest, node.pos, text),
                kind=kind,
                text=text,
                item=item,
                source=locator(node),
                table=locator(table) if table is not None else None,
            )
        )
    return tuple(result)
