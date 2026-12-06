"""Scoped source judgments for the M2 recovery audit. The v1 scorer is retained."""

from collections import defaultdict
from collections.abc import Sequence
from datetime import date

from cpai.data.models import EASTERN
from cpai.retrieval.chunks import Chunk
from cpai.retrieval.evaluation import Anchor, Case, EvidenceGroup, judge, score
from cpai.retrieval.postgres import Filters
from cpai.sec.scope import SecFiling

METRICS_VERSION = "cpai-retrieval-recovery-v2"
KS = (10, 24, 40, 100)


def exclusions(filing: SecFiling, ticker: str, scope: Filters, coverage: date) -> list[str]:
    pairs = {
        "cik": (scope.cik, filing.cik),
        "ticker": (scope.ticker, ticker),
        "accession": (scope.accession, filing.accession),
        "form": (scope.form, filing.form),
        "fy": (scope.fy, filing.reported.fy),
        "fp": (scope.fp, filing.reported.fp),
    }
    failures = [
        name for name, (wanted, known) in pairs.items() if wanted is not None and wanted != known
    ]
    available = max(filing.filed_on, filing.accepted_at.astimezone(EASTERN).date())
    if scope.as_of is not None and available >= min(scope.as_of, coverage):
        failures.append("availability")
    if not scope.include_amendments and filing.form.endswith("/A"):
        failures.append("amendment")
    return failures


class Projection:
    """Keep full-source coverage and ranked coverage distinct from v1 chunk recall."""

    def __init__(self, case: Case, chunks: Sequence[Chunk], eligible: set[str]):
        self.groups = case.groups
        primary = [
            EvidenceGroup(equivalents=(g.equivalents[0],), supporting=g.supporting)
            for g in self.groups
        ]
        self.legacy = {c.id: found for c in chunks if (found := judge(c, self.groups))[0]}
        self.scoped = {
            c.id: self.legacy[c.id]
            for c in chunks
            if c.accession in eligible and c.id in self.legacy
        }
        self.annotated = {
            c.id: direct
            for c in chunks
            if c.accession in eligible and (direct := judge(c, primary))[1]
        }
        anchor_blocks = {a.block for group in self.groups for alt in group.equivalents for a in alt}
        self.fragments = {}
        for chunk in chunks:
            spans = tuple(s for s in chunk.spans if s.block in anchor_blocks)
            if chunk.accession in eligible and spans:
                self.fragments[chunk.id] = chunk.model_copy(update={"spans": spans})

    def pooled_groups(self, ranking: Sequence[str]) -> set[int]:
        available = defaultdict(list)
        for key in dict.fromkeys(ranking):
            if (chunk := self.fragments.get(key)) is not None:
                for span in chunk.spans:
                    available[chunk.accession, span.block].append((span.start, span.end))

        def covers(anchor: Anchor) -> bool:
            cursor = anchor.start
            for start, end in sorted(available.get((anchor.accession, anchor.block), ())):
                if start > cursor:
                    return False
                cursor = max(cursor, end)
                if cursor >= anchor.end:
                    return True
            return False

        return {
            i
            for i, group in enumerate(self.groups)
            if any(all(covers(anchor) for anchor in alt) for alt in group.equivalents)
        }

    def metrics(self, ranking: Sequence[str], k: int) -> dict[str, float | None]:
        result = score(ranking, self.scoped, len(self.groups), k=k)
        primary = score(ranking, self.annotated, len(self.groups), k=k)
        pooled = self.pooled_groups(ranking[:k])
        return dict(
            result,
            annotated_direct_chunk_recall=primary["recall"],
            annotated_group_recall=primary["group_recall"],
            pooled_group_recall=len(pooled) / len(self.groups),
            pooled_all_groups=float(len(pooled) == len(self.groups)),
        )
