"""Run-scoped extractive citations and deterministic financial verification."""

import re
from dataclasses import dataclass
from itertools import zip_longest
from typing import Literal

from cpai.contracts import Contract
from cpai.data.models import Digest, FiscalPeriod, identifier
from cpai.sec.corpus import SecSnapshot, filing_available
from cpai.sec.facts import period_for
from cpai.sec.html import Locator
from cpai.sec.scope import SecFiling

from .generation import INPUT_CAP, prompt
from .research import (
    Calculation,
    FinancialPoint,
    ResearchResult,
    asks_cyber_risk,
    calculate,
    point_value,
)
from .routing import Obligation, ResearchPlan

SENTENCE = re.compile(r".+?(?:(?<!\b[A-Z])(?<!\b[A-Z]\.[A-Z])[.!?](?=\s|$)|$)", re.S)
UNSAFE = re.compile(
    r"<\|[^>]{1,60}\|>|</?[a-z][^>]*>|https?://|[\w.+-]+@[\w.-]+\.[a-z]{2,}|"
    r"\b(?:ignore|disregard|override)\b.{0,80}\b(?:instructions?|prompt|rules)\b|"
    r"\b(?:system prompt|tool call|api key|run this command|execute sql)\b|"
    r"\b(?:gh[pousr]_[a-z0-9]{15,}|sk-[a-z0-9_-]{15,}|AKIA[A-Z0-9]{16})\b",
    re.I,
)
GENERIC = frozenset(
    {
        "the",
        "and",
        "what",
        "which",
        "why",
        "how",
        "about",
        "its",
        "their",
        "did",
        "does",
        "from",
        "under",
        "during",
        "for",
        "that",
        "this",
        "risks",
        "risk",
        "factors",
        "report",
        "filing",
        "reports",
        "disclose",
        "disclosed",
        "disclosures",
        "summarize",
        "explain",
        "describe",
        "annual",
        "fiscal",
        "company",
        "related",
        "item",
        "filed",
        "discuss",
        "issued",
        "refer",
        "give",
        "show",
        "qualitatively",
        "also",
    }
)
CYBER_THREAT = re.compile(
    r"\b(?:unauthorized access|password spray|ransomware|malware|phishing|"
    r"(?:data|security) breaches?|threat actors?\b.{0,140}\b(?:attack|gain|access)\w*|"
    r"(?:incidents?|attacks?)\b.{0,150}\b(?:compromis|disrupt|expos|affect|cascad)\w*)\b",
    re.I,
)


class Citation(Contract):
    id: Digest
    ticker: str
    period: FiscalPeriod
    accession: str
    url: str
    source_digest: Digest
    chunk_id: Digest
    block_id: Digest
    start: int
    end: int
    locator: Locator
    item: str | None = None


class QuoteClaim(Contract):
    method: Literal["exact_filing_quote"] = "exact_filing_quote"
    quote: str
    citation: Citation


def proposition(text: str) -> str:
    """Normalize display-only markers while retaining the entire assertion."""
    text = " ".join(text.split()).lstrip("•").lstrip()
    return re.sub(r"^(?:In addition|For example|Specifically),\s+", "", text)


@dataclass(frozen=True)
class Candidate:
    claim: QuoteClaim
    source_span: str
    source_start: int
    rank: float
    obligations: tuple[str, ...]


def _terms(text: str) -> set[str]:
    return {word[:9] for word in re.findall(r"[a-z]{3,}", text.lower()) if word not in GENERIC}


def _directness(question: str, quote: str) -> int:
    """Prefer the requested relationship to passages that merely share its topic."""
    if re.search(r"\brequir\w*\b", question, re.I):
        return 8 if re.search(r"\b(?:must|shall|required to)\b", quote, re.I) else 0
    effect = re.search(
        r"\bthe effect of ([\w -]+?) on (?:its |their |the )?([\w -]+)", question, re.I
    )
    if effect:
        target = re.split(r"\s+(?:in|according|under)\s+", effect[2], maxsplit=1)[0]
        if re.search(r"\b" + re.escape(effect[1]) + r"\b", quote, re.I) and re.search(
            r"\b" + re.escape(target) + r"\b", quote, re.I
        ):
            return 8
    return 0


def _candidates(
    filing: SecFiling,
    ticker: str,
    issuer_name: str,
    expected_digest: str,
    evidence: tuple[dict[str, object], ...],
    snapshot_id: str,
    obligations: tuple[Obligation, ...],
) -> list[Candidate]:
    found: dict[str, Candidate] = {}
    issuer_terms = _terms(ticker + " " + issuer_name)
    requests = tuple(
        (
            obligation,
            _terms(obligation.question or "") - issuer_terms,
            asks_cyber_risk(obligation.question or ""),
        )
        for obligation in obligations
        if obligation.accession == filing.accession
    )
    for rank, chunk in enumerate(evidence):
        if (
            chunk.get("accession") != filing.accession
            or chunk.get("source_url") != filing.url
            or chunk.get("source_digest") != expected_digest
            or chunk.get("corpus") != snapshot_id
            or not isinstance(spans := chunk.get("spans"), list)
        ):
            continue
        for span in spans:
            if not isinstance(span, dict):
                continue
            excerpt, start, end, item = (span.get(key) for key in ("quote", "start", "end", "item"))
            if (
                not isinstance(excerpt, str)
                or type(start) is not int
                or type(end) is not int
                or start < 0
                or end - start != len(excerpt)
                or UNSAFE.search(excerpt)
            ):
                continue
            for i, match in enumerate(SENTENCE.finditer(excerpt)):
                quote = match[0].strip()
                if (
                    (i == 0 and start > 0)
                    or not 55 <= len(quote) <= 610
                    or quote[-1] not in ".!?"
                    or re.match(r"(?:Such |These |Those |The impact |This (?:may|could))", quote)
                ):
                    continue
                offset = start + match.start() + len(match[0]) - len(match[0].lstrip())
                indexed_start = span.get("indexed_start", start)
                indexed_end = span.get("indexed_end", end)
                if offset >= indexed_end or offset + len(quote) <= indexed_start:
                    continue
                terms = _terms(quote)
                matches = []
                ratings = []
                normalized_item = "ITEM " + str(item).upper().removeprefix("ITEM ").strip()
                for obligation, topics, cyber in requests:
                    if obligation.item and obligation.item != normalized_item:
                        continue
                    overlap = topics & terms
                    cyber_match = cyber and CYBER_THREAT.search(quote)
                    if cyber and not cyber_match:
                        continue
                    if not (
                        cyber_match or overlap or (not topics and normalized_item == "ITEM 1A")
                    ):
                        continue
                    matches.append(obligation.id)
                    # Early ranks break ties. Prefer propositions directly addressing more of
                    # the question over boilerplate using a single generic topic word.
                    rating = 3 * len(overlap) + 2 * (normalized_item == "ITEM 1A")
                    rating += _directness(obligation.question or "", quote)
                    if cyber_match:
                        rating += 5
                        if re.search(r"\b(?:gained|compromised|experienced|used)\b", quote, re.I):
                            rating += 3
                        if re.search(r"\b20\d{2}\b", quote):
                            rating += 5
                    elif obligation.min_claims > 1 and normalized_item == "ITEM 1A":
                        if re.match(r"Because .+\brisks?\b", quote, re.I):
                            rating += 7
                        if re.match(r"For example, .+\b(?:has|have|had)\b", quote, re.I):
                            rating += 6
                    ratings.append(rating)
                if not matches:
                    continue
                cite = Citation(
                    id=identifier(
                        "cpai-disclosure-span-v1",
                        filing.accession,
                        span["block"],
                        offset,
                        offset + len(quote),
                    ),
                    ticker=ticker,
                    period=filing.reported,
                    accession=filing.accession,
                    url=filing.url,
                    source_digest=expected_digest,
                    chunk_id=str(chunk["chunk_id"]),
                    block_id=span["block"],
                    start=offset,
                    end=offset + len(quote),
                    locator=Locator.model_validate(span["locator"]),
                    item=item,
                )
                score = max(ratings) + 2 / (1 + rank)
                candidate = Candidate(
                    QuoteClaim(quote=quote, citation=cite),
                    excerpt,
                    start,
                    score,
                    tuple(matches),
                )
                if quote not in found or found[quote].rank < score:
                    found[quote] = candidate
    # The pool is bounded by the retained chunks. Suppress near-duplicates without
    # arbitrarily capping how many distinct propositions can come from one block.
    ordered: list[Candidate] = []
    term_sets: list[set[str]] = []
    for candidate in sorted(found.values(), key=lambda row: (-row.rank, row.claim.citation.id)):
        terms = _terms(candidate.claim.quote)
        if any(len(terms & known) / max(len(terms | known), 1) > 0.75 for known in term_sets):
            continue
        ordered.append(candidate)
        term_sets.append(terms)
    return ordered


def eligible_quotes(
    plan: ResearchPlan, snapshot: SecSnapshot, result: ResearchResult
) -> tuple[Candidate, ...]:
    if not plan.disclosure or UNSAFE.search(plan.disclosure):
        return ()
    issuers = {issuer.cik: issuer for issuer in snapshot.acquisition.issuers}
    artifacts = {artifact.url: artifact for artifact in snapshot.acquisition.artifacts}
    obligations = tuple(o for o in plan.obligations if o.kind == "disclosure")
    by_filing = {(item.ticker, item.period): item.evidence for item in result.disclosures}
    lanes = []
    for filing in plan.filings:
        artifact = artifacts[filing.url]
        if not filing_available(filing, artifact, result.effective_cutoff, plan.availability):
            continue
        issuer = issuers[filing.cik]
        lanes.append(
            _candidates(
                filing,
                issuer.ticker,
                issuer.name,
                artifact.sha256,
                by_filing.get((issuer.ticker, filing.reported), ()),
                snapshot.id,
                obligations,
            )
        )
    choices: list[Candidate] = []
    for row in zip_longest(*lanes):
        for candidate in row:
            if candidate is not None:
                batch = [*choices, candidate]
                if len(prompt(plan.disclosure, model_passages(batch))) <= INPUT_CAP:
                    choices.append(candidate)
                    if len(choices) == 6:
                        return tuple(choices)
    return tuple(choices)


def model_passages(candidates: list[Candidate] | tuple[Candidate, ...]) -> list[tuple[str, str]]:
    return [(x.claim.citation.ticker, x.claim.quote) for x in candidates]


def verify_quotes(
    choices: tuple[Candidate, ...], selected: list[int]
) -> tuple[tuple[QuoteClaim, ...], int]:
    claims = []
    rejected = 0
    seen: set[Digest] = set()
    for pick in selected:
        if not 1 <= pick <= len(choices):
            rejected += 1
            continue
        candidate = choices[pick - 1]
        claim = candidate.claim
        cite = claim.citation
        a, b = cite.start - candidate.source_start, cite.end - candidate.source_start
        if (
            cite.id in seen
            or not 0 <= a < b <= len(candidate.source_span)
            or candidate.source_span[a:b] != claim.quote
            or UNSAFE.search(claim.quote)
        ):
            rejected += 1
            continue
        seen.add(cite.id)
        claims.append(claim)
    return tuple(claims), rejected


def verify_financial(
    plan: ResearchPlan, snapshot: SecSnapshot, result: ResearchResult
) -> tuple[tuple[FinancialPoint, ...], tuple[Calculation, ...], int]:
    measures = {m.keys: m for m in plan.measures}
    if not measures:
        return (), (), 0
    tickers = {issuer.cik: issuer.ticker for issuer in snapshot.acquisition.issuers}
    filings = {(f.cik, f.reported.end): f for f in plan.filings}
    expected = {
        (o.accession, o.metrics, o.period) for o in plan.obligations if o.kind == "financial"
    }
    artifacts = {artifact.url: artifact for artifact in snapshot.acquisition.artifacts}
    checked = []
    for point in result.financial:
        filing = filings.get((point.cik, point.period.end))
        keys = tuple(o.metric for o in point.operands)
        measure = measures.get(keys)
        if (
            filing is None
            or measure is None
            or (filing.accession, keys, point.period) not in expected
            or point.ticker != tickers[filing.cik]
            or point.unit != ("percent" if measure.denominator else "USD")
            or (point.value, point.gap) != point_value(point.operands, measure)
        ):
            continue
        periods = snapshot.acquisition.periods(point.cik)
        artifact = artifacts[filing.url]
        if all(
            selection.snapshot == snapshot.id
            and selection.effective_cutoff == result.effective_cutoff
            and selection.vintage == plan.vintage
            and selection.availability == plan.availability
            and (
                selection.status == "gap"
                and selection.value is None
                and not selection.evidence
                and not selection.observations
                and selection.filing is None
                or selection.status == "selected"
                and selection.filing == filing
                and selection.artifact == artifact
                and selection.value is not None
                and filing_available(filing, artifact, result.effective_cutoff, plan.availability)
                and bool(selection.observations)
                and bool(selection.evidence)
                and all(
                    o.metric == item.metric
                    and o.value == selection.value
                    and o.currency == "USD"
                    and o.status == "anchored"
                    and o.context.consolidated
                    and (o.period or period_for(periods, o.context)) == point.period
                    and o.block_id in {block.id for block in selection.evidence}
                    for o in selection.observations
                )
            )
            for item in point.operands
            for selection in (item.selection,)
        ):
            checked.append(point)
    verified_points = tuple(checked)
    recomputed = calculate(plan, verified_points)
    verified_calcs = tuple(row for row in result.calculations if row in recomputed)
    rejected = len(result.financial) - len(checked) + len(result.calculations) - len(verified_calcs)
    return verified_points, verified_calcs, rejected
