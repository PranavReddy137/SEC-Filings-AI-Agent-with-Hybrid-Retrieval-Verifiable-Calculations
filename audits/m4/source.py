"""Validate evaluation spans against the pinned parsed receipt and cached SEC HTML."""

from functools import lru_cache

from cpai.retrieval.evaluation import Anchor, EvidenceGroup
from cpai.sec.corpus import SecSnapshot, SecStore, filing_available
from cpai.sec.facts import ParsedFiling
from cpai.sec.html import Block, FilingHTML, Locator, Node

from .dataset import Case, Dataset, anchors


class Sources:
    def __init__(self, store: SecStore, snapshot: SecSnapshot):
        self.store = store
        self.snapshot = snapshot
        self.refs = {r.accession: r for r in snapshot.documents}
        self.artifacts = {a.url: a for a in snapshot.acquisition.artifacts}
        self.filings = {f.accession: f for f in snapshot.acquisition.filings}
        self.issuers = {i.cik: i.ticker for i in snapshot.acquisition.issuers}
        self.document = lru_cache(maxsize=4)(self._document)
        self.blocks = lru_cache(maxsize=4)(self._blocks)
        self.nodes = lru_cache(maxsize=2)(self._nodes)

    def _document(self, accession: str) -> ParsedFiling:
        return self.store.document(self.refs[accession])

    def _blocks(self, accession: str) -> dict[str, Block]:
        return {b.id: b for b in self.document(accession).blocks}

    def _nodes(self, accession: str) -> dict[tuple[int, int], Node]:
        filing = self.filings[accession]
        raw = self.store.cache.raw(self.artifacts[filing.url])
        return {n.pos: n for n in FilingHTML(raw).nodes}

    def anchor(
        self, accession: str, block: Block, start: int = 0, end: int | None = None
    ) -> Anchor:
        ref = self.refs[accession]
        return Anchor(
            accession=accession,
            asset=ref.asset,
            parsed=ref.parsed,
            locator=block.source,
            block=block.id,
            start=start,
            end=len(block.text) if end is None else end,
        )

    def resolve(self, anchor: Anchor) -> str:
        ref = self.refs[anchor.accession]
        if (anchor.asset, anchor.parsed) != (ref.asset, ref.parsed):
            raise ValueError("evaluation source receipt mismatch")
        block = self.blocks(anchor.accession)[anchor.block]
        return self.span(anchor.accession, block.id, anchor.locator, anchor.start, anchor.end)

    def span(self, accession: str, block_id: str, locator: Locator, start: int, end: int) -> str:
        block = self.blocks(accession)[block_id]
        if locator != block.source or not 0 <= start < end <= len(block.text):
            raise ValueError("evaluation source locator or offsets mismatch")
        text = block.text[start:end]
        node = self.nodes(accession)[locator.line, locator.column]
        if text not in node.text(skip=frozenset({"table"}), visible=True):
            raise ValueError("evaluation span missing in SEC HTML")
        return text

    def eligible(self, case: Case, accession: str) -> bool:
        filing = self.filings[accession]
        return filing_available(
            filing,
            self.artifacts[filing.url],
            min(case.as_of, self.snapshot.acquisition.coverage_through),
            case.availability,
        )

    def validate(self, dataset: Dataset) -> None:
        if dataset.corpus != self.snapshot.id:
            raise ValueError("evaluation dataset uses a different corpus")
        # Group by source to avoid reacquiring/parsing the same local filing for each question.
        source_anchors: dict[str, set[Anchor]] = {}
        for case in dataset.cases:
            for anchor in (a for group in case.groups for a in anchors(group)):
                if not self.eligible(case, anchor.accession):
                    raise ValueError(f"ineligible gold source for {case.id}")
                source_anchors.setdefault(anchor.accession, set()).add(anchor)
        for spans in source_anchors.values():
            for anchor in spans:
                self.resolve(anchor)


Span = tuple[str, str, int, int]


def matches(group: EvidenceGroup, spans: tuple[Span, ...]) -> bool:
    def covered(a: Anchor) -> bool:
        cursor = a.start
        for start, end in sorted(
            (s, e)
            for accession, block, s, e in spans
            if (accession, block) == (a.accession, a.block)
        ):
            if start > cursor:
                break
            cursor = max(cursor, end)
            if cursor >= a.end:
                return True
        return False

    return any(all(covered(anchor) for anchor in edition) for edition in group.equivalents)
