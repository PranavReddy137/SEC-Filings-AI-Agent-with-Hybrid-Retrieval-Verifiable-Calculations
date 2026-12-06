import hashlib
import re
from collections.abc import Sequence
from pathlib import Path

import pytest
from sec_cases import APPLE, fill

from cpai.data.models import DataError, Issuer, digest
from cpai.retrieval.chunks import build
from cpai.retrieval.model import DIMENSIONS, validate_vector
from cpai.retrieval.store import ChunkStore, Vectors, evidence, verify_chunks
from cpai.sec.acquire import Cache
from cpai.sec.facts import ParsedFiling
from cpai.sec.html import FilingHTML, blocks

PATTERN = re.compile(r"[\w]+|[^\w\s]")


class TestTokenizer:
    __test__ = False
    fingerprint = "d" * 64

    def count(self, text: str) -> int:
        return len(self.offsets(text)) + 2

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return [match.span() for match in PATTERN.finditer(text)]


class TestEncoder:
    __test__ = False
    profile = "a" * 64

    def __init__(self, maximum: int | None = None) -> None:
        self.calls: list[str] = []
        self.maximum = maximum

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]:
        if self.maximum is not None and len(self.calls) >= self.maximum:
            raise RuntimeError("interrupted")
        self.calls.extend(texts)
        vectors = []
        for text in texts:
            key = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4]) % DIMENSIONS
            result = [0.0] * DIMENSIONS
            result[key] = 1.0
            vectors.append(result)
        return vectors


@pytest.fixture
def filing(tmp_path: Path) -> ParsedFiling:
    store = fill(Cache(tmp_path / "sec"))
    f = store.inventory().filings[0]
    rows = "".join(
        f"<tr><td>Category {i} (1)</td><td>{i + 100}</td><td>{i + 95}</td></tr>" for i in range(90)
    )
    wide_row = (
        "<tr><td>Wide revenue row</td>"
        + "".join(f"<td>{i + 10000:,}</td>" for i in range(130))
        + "</tr>"
    )
    long_paragraph = " ".join(f"word{i}" for i in range(1200))
    content = f"""<html><body>
        <h1>Item 1. Financial Statements</h1><h2>Consolidated Statements of Income</h2>
        <p>(In millions, except per share amounts)</p>
        <table><caption>Income statement</caption>
        <tr><th></th><th colspan="2">Three Months Ended</th></tr>
        <tr><th>Line item</th><th>September 28, 2025</th><th>September 29, 2024</th></tr>
        <tr><td>Product sales:</td></tr>
        {rows}{wide_row}
        </table><p>(1) Revenue amounts exclude sales taxes.</p>
        <h1>Item 2. Risk Factors</h1><p>{long_paragraph}</p>
        </body></html>""".encode()
    tree = FilingHTML(content)
    hashed = digest(content)
    return ParsedFiling(
        filing=f,
        blocks=blocks(tree, f.accession, hashed),
        asset=hashed,
        encoding="utf-8",
        facts=(),
        issues={},
    )


def test_section_table_provenance_and_token_limit(filing: ParsedFiling) -> None:
    issuer = Issuer(cik=APPLE, name="Apple Inc.", ticker="AAPL")
    tok = TestTokenizer()
    result = tuple(build(filing, issuer, "b" * 64, "section-table", tok))
    assert result == tuple(build(filing, issuer, "b" * 64, "section-table", tok))
    assert {chunk.item for chunk in result if chunk.kind == "narrative"} >= {"ITEM 1", "ITEM 2"}
    financial = [c for c in result if c.kind == "table" and "Category" in c.text]
    assert len(financial) >= 2
    assert all(
        all(
            s in chunk.text
            for s in (
                "Income statement",
                "In millions",
                "September 28, 2025",
                "September 29, 2024",
                "Product sales:",
                "Revenue amounts exclude sales taxes",
            )
        )
        for chunk in financial
    )
    wide_cell_id = next(b.id for b in filing.blocks if b.text == "10,129")
    tail = next(c for c in result if any(s.block == wide_cell_id for s in c.spans))
    assert "Wide revenue row" in tail.text
    stats = verify_chunks(filing, result, tok)
    assert stats["covered_nonempty_blocks"] == sum(bool(b.text) for b in filing.blocks)
    assert max(c.tokens for c in result) <= 384


def test_fixed_offsets_and_distinct_strategy(filing: ParsedFiling) -> None:
    issuer = Issuer(cik=APPLE, name="Apple Inc.", ticker="AAPL")
    tok = TestTokenizer()
    fixed = tuple(build(filing, issuer, "b" * 64, "fixed", tok))
    structured = tuple(build(filing, issuer, "b" * 64, "section-table", tok))
    assert not {c.id for c in fixed} & {c.id for c in structured}
    assert max(c.tokens for c in fixed) == 258
    assert len(PATTERN.findall(fixed[0].text)[-32:]) == 32
    assert PATTERN.findall(fixed[0].text)[-32:] == PATTERN.findall(fixed[1].text)[:32]
    assert verify_chunks(filing, fixed, tok)["covered_nonempty_blocks"]


def test_checkpoints_and_model_vector_reuse(tmp_path: Path) -> None:
    sec = fill(Cache(tmp_path / "sec"))
    path = tmp_path / "manifest.json"
    sec.prepare(path)
    snapshot, _ = sec.stage(path)
    chunks = ChunkStore(tmp_path / "retrieval")
    tok = TestTokenizer()
    stage = chunks.stage(sec, snapshot, "section-table", tok)
    receipt, first, cached = next(stage)
    assert not cached
    stage.close()
    with pytest.raises(DataError, match="retrieval_incomplete_chunk_manifest"):
        chunks.seal(snapshot, "section-table", tok, [receipt])
    output = list(chunks.stage(sec, snapshot, "section-table", tok))
    assert output[0] == (receipt, first, True)
    assert sum(cached for _, _, cached in output) == 1
    manifest = chunks.seal(snapshot, "section-table", tok, [item for item, _, _ in output])
    assert chunks.manifest(manifest.id) == manifest
    source = evidence(sec, snapshot, snapshot.documents[0], first.chunks[0])
    assert source["source_digest"] == snapshot.documents[0].asset
    assert source["spans"]
    vectors = Vectors(tmp_path / "retrieval")
    failing = TestEncoder(maximum=1)
    with pytest.raises(RuntimeError, match="interrupted"):
        vectors.fill(failing, first.chunks, 1)
    resumed = TestEncoder()
    generated, reused = vectors.fill(resumed, first.chunks, 1)
    assert failing.calls[0] not in resumed.calls
    assert generated == len(resumed.calls)
    assert generated + reused == len(first.chunks)
    assert vectors.fill(resumed, first.chunks, 2) == (0, len(first.chunks))


@pytest.mark.parametrize("value", ([0.0] * DIMENSIONS, [float("nan")] * DIMENSIONS, [1.0]))
def test_vector_rejects_invalid_payload(value: list[float]) -> None:
    with pytest.raises(DataError, match="retrieval_"):
        validate_vector(value)
