"""Bounded, opt-in lexical formulations for filing retrieval."""

import re
from collections.abc import Iterable
from typing import Literal

from cpai.contracts import MAX_QUERY_CHARS

LexicalQuery = Literal["strict", "or", "focus"]

# Exploratory source-independent vocabulary for the six supported financial metrics.
# The first pattern identifies the requested metric, the query uses statement labels.
FINANCIAL = (
    (r"\btotal[ -]assets?\b", '"total assets"'),
    (r"\btotal[ -]liabilit\w*\b", '"total liabilities"'),
    (r"\bnet (?:income|earnings|loss)\b", '"net income" OR "net earnings" OR "net loss"'),
    (r"\b(?:revenue|net sales)\b", 'revenue OR "net sales"'),
    (r"\bcash (?:and|&) cash equivalents\b", '"cash equivalents"'),
    (r"\boperating cash flow\b", '"operating activities"'),
)
WORD = re.compile(r"[^\W_]+", re.UNICODE)
FILLER = frozenset(
    [
        "according",
        "affect",
        "annual",
        "compare",
        "did",
        "disclose",
        "does",
        "end",
        "ended",
        "exposure",
        "factors",
        "fiscal",
        "fiscalyear",
        "find",
        "how",
        "locate",
        "much",
        "posted",
        "quarter",
        "report",
        "risk",
        "sentence",
        "using",
        "which",
        "year",
    ]
)


def _disjunction(terms: Iterable[str]) -> str:
    quoted: list[str] = []
    size = 0
    for term in terms:
        addition = len(term) + 2 + (4 if quoted else 0)
        if size + addition > MAX_QUERY_CHARS:
            break
        quoted.append(f'"{term}"')
        size += addition
    return " OR ".join(quoted)


def lexical_query(text: str, mode: LexicalQuery) -> str:
    if mode == "strict":
        return text
    words = list(dict.fromkeys(WORD.findall(text.casefold())))
    if mode == "focus":
        financial = next(
            (query for pattern, query in FINANCIAL if re.search(pattern, text, re.I)), None
        )
        if financial:
            return financial
        if focused := _disjunction(term for term in words if term not in FILLER):
            return focused
    return _disjunction(words) or text
