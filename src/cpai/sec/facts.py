"""Decode inline XBRL using actual intervals and visible filing evidence."""

import re
from collections import Counter, defaultdict
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Final, Literal

from cpai.contracts import Contract
from cpai.data.models import DataError, Digest, FiscalPeriod, identifier
from cpai.sec.html import PARSER, Block, FilingHTML, Locator, Node, blocks, locator
from cpai.sec.scope import SecFiling, calendar

MAP: Final = "cpai-sec-us-gaap-v2"
METRICS = {
    "RevenueFromContractWithCustomerExcludingAssessedTax": ("revenue", "duration"),
    "SalesRevenueNet": ("revenue", "duration"),
    "Revenues": ("revenue", "duration"),
    "NetIncomeLoss": ("net_income", "duration"),
    "OperatingIncomeLoss": ("operating_income", "duration"),
    "Assets": ("total_assets", "instant"),
    "CashAndCashEquivalentsAtCarryingValue": ("cash", "instant"),
    "NetCashProvidedByUsedInOperatingActivities": ("operating_cash_flow", "duration"),
    "ResearchAndDevelopmentExpense": ("research_development", "duration"),
    "CostOfRevenue": ("cost_of_revenue", "duration"),
    "GrossProfit": ("gross_profit", "duration"),
    "AssetsCurrent": ("current_assets", "instant"),
    "Liabilities": ("total_liabilities", "instant"),
}
METRIC_KINDS = dict(METRICS.values())
XBRL = "http://www.xbrl.org/2003/instance"
ISO = "http://www.xbrl.org/2003/iso4217"
GAAP = re.compile(r"https?://fasb\.org/us-gaap/[0-9]{4}(?:-[0-9]{2}-[0-9]{2})?")
DEI = re.compile(r"https?://xbrl\.sec\.gov/dei/[0-9]{4}(?:q[1-4]|-[0-9]{2}-[0-9]{2})?")
IX = {"http://www.xbrl.org/2013/inlineXBRL", "http://www.xbrl.org/2008/inlineXBRL"}
NUM_FORMAT = re.compile(r"http://www\.xbrl\.org/inlineXBRL/transformation/[0-9-]+")
SEC_FORMAT = "http://www.sec.gov/inlineXBRL/transformation/2015-08-31"


class Context(Contract):
    identifier: str
    scheme: str
    start: date | None
    end: date
    qualifiers: tuple[tuple[str, ...], ...]

    @property
    def consolidated(self) -> bool:
        return not self.qualifiers


class Fact(Contract):
    id: Digest
    taxonomy: str
    tag: str
    concept: str
    metric: str | None
    context_id: str
    context: Context
    period: FiscalPeriod | None
    unit_id: str
    numerator: tuple[tuple[str, str], ...]
    denominator: tuple[tuple[str, str], ...]
    currency: str | None
    raw: str
    scale: int
    sign: str | None
    decimals: str | None
    precision: str | None
    transform: str | None
    value: Decimal | None
    nil: bool
    inline: Locator
    block_id: Digest | None
    status: Literal["anchored", "unverified", "conflicting"]
    company_facts: Literal["agree", "absent", "different", "not_applicable"]


class ParsedFiling(Contract):
    filing: SecFiling
    asset: Digest
    encoding: str
    blocks: tuple[Block, ...]
    facts: tuple[Fact, ...]
    issues: dict[str, int]


def _one(node: Node, name: str) -> Node:
    matches = node.children(name)
    if len(matches) != 1:
        raise DataError("sec_invalid_context_or_unit")
    result = matches[0]
    if result.qname(result.tag) != (XBRL, name):
        raise DataError("sec_invalid_context_or_unit")
    return result


def _context(node: Node) -> Context:
    entity = _one(node, "entity")
    ident = _one(entity, "identifier")
    period = _one(node, "period")
    if period.children("instant"):
        start, end = None, date.fromisoformat(_one(period, "instant").text())
        if len(period.children("startdate")) or len(period.children("enddate")):
            raise DataError("sec_invalid_context_or_unit")
    else:
        start = date.fromisoformat(_one(period, "startdate").text())
        end = date.fromisoformat(_one(period, "enddate").text())
    if start and start > end:
        raise DataError("sec_invalid_context_or_unit")
    qualifiers: list[tuple[str, ...]] = []
    for container in (*entity.children("segment"), *node.children("scenario")):
        qualifiers.append((container.tag,))
        for child in container.content:
            if isinstance(child, Node):
                name = child.qname(child.attrs.get("dimension", "")) or ("", "")
                member = child.qname(child.text()) or ("", "")
                # Keep explicit QNames and typed member markup-derived attributes/text.
                payload = []
                pending = [child]
                while pending:
                    part = pending.pop()
                    payload.append((part.tag, sorted(part.attrs.items()), part.text()))
                    pending.extend(reversed([p for p in part.content if isinstance(p, Node)]))
                qualifiers.append(
                    (child.tag, *name, *member, identifier("cpai-sec-dimension-v1", payload))
                )
    scheme = ident.attrs.get("scheme", "")
    return Context(
        identifier=ident.text(), scheme=scheme, start=start, end=end, qualifiers=tuple(qualifiers)
    )


Measures = tuple[tuple[str, str], ...]
Index = dict[tuple[str, str, str, str | None, str, str], set[Decimal]]


def _unit(node: Node) -> tuple[Measures, Measures]:
    def measures(base: Node) -> Measures:
        children = [n for n in base.content if isinstance(n, Node)]
        if any(n.qname(n.tag) != (XBRL, "measure") for n in children):
            raise DataError("sec_invalid_context_or_unit")
        result = tuple(n.qname(n.text()) for n in children)
        if not result or any(q is None or not q[0] for q in result):
            raise DataError("sec_invalid_context_or_unit")
        return tuple(q for q in result if q is not None)

    if node.children("divide"):
        div = _one(node, "divide")
        if (
            sum(isinstance(n, Node) for n in node.content) != 1
            or sum(isinstance(n, Node) for n in div.content) != 2
        ):
            raise DataError("sec_invalid_context_or_unit")
        return measures(_one(div, "unitnumerator")), measures(_one(div, "unitdenominator"))
    return measures(node), ()


def _value(node: Node, raw: str, nil: bool, scale: int) -> Decimal | None:
    if nil:
        return None
    compact = raw.replace("\u00a0", " ")
    format_name = node.attrs.get("format")
    if format_name:
        fmt = node.qname(format_name)
        if fmt is None:
            raise DataError("sec_unsupported_transform")
        uri, name = fmt
        if NUM_FORMAT.fullmatch(uri) and name in ("num-dot-decimal", "numdotdecimal"):
            if not re.fullmatch(
                r"(?:[0-9]+|[0-9]{1,3}(?:[, ][0-9]{3})+)(?:\.[0-9]+)?|\.[0-9]+", compact
            ):
                raise DataError("sec_invalid_financial_number")
            compact = compact.replace(",", "").replace(" ", "")
        elif NUM_FORMAT.fullmatch(uri) and name in ("num-comma-decimal", "numcommadecimal"):
            if not re.fullmatch(
                r"(?:[0-9]+|[0-9]{1,3}(?:[. ][0-9]{3})+)(?:,[0-9]+)?|,[0-9]+", compact
            ):
                raise DataError("sec_invalid_financial_number")
            compact = compact.replace(".", "").replace(" ", "").replace(",", ".")
        elif (
            (NUM_FORMAT.fullmatch(uri) and name in ("zerodash", "fixed-zero"))
            or (uri == SEC_FORMAT and name == "numdash")
        ) and compact in ("—", "–", "-", "−", "0"):
            compact = "0"
        else:
            raise DataError("sec_unsupported_transform")
    if len(compact) > 60 or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?|\.[0-9]+", compact):
        raise DataError("sec_invalid_financial_number")
    sign = node.attrs.get("sign")
    if sign not in (None, "-"):
        raise DataError("sec_invalid_financial_number")
    parts = Decimal(compact).as_tuple()
    return Decimal((int(sign == "-"), parts.digits, int(parts.exponent) + scale))


def company_index(facts: dict[str, Any]) -> Index:
    index: Index = defaultdict(set)
    gaap = facts.get("us-gaap", {})
    if not isinstance(gaap, dict):
        raise DataError("invalid_sec_company_facts")
    try:
        for tag in METRICS.keys() & gaap.keys():
            for unit, records in gaap[tag]["units"].items():
                for row in records:
                    value = row["val"]
                    if type(value) is int or isinstance(value, Decimal):
                        index[
                            tag, row["accn"], unit, row.get("start"), row["end"], row["form"]
                        ].add(Decimal(value))
    except (KeyError, AttributeError, TypeError) as exc:
        raise DataError("invalid_sec_company_facts") from exc
    return index


def period_for(periods: tuple[FiscalPeriod, ...], ctx: Context) -> FiscalPeriod | None:
    for p in periods:
        if ctx.end != p.end:
            continue
        if ctx.start is None:
            return FiscalPeriod(kind="instant", start=None, end=p.end, fy=p.fy, fp=p.fp)
        if ctx.start == p.start:
            return p
        if p.fp in ("Q2", "Q3"):
            first = next((x.start for x in periods if x.fy == p.fy and x.fp == "Q1"), None)
            if first is not None and ctx.start == first:
                return p.model_copy(update={"start": first, "fp": "YTD"})
    return None


def _validate_dei(filing: SecFiling, tree: FilingHTML, contexts: dict[str, Context]) -> None:
    required = {
        "DocumentType": filing.form,
        "DocumentFiscalYearFocus": str(filing.reported.fy),
        "DocumentFiscalPeriodFocus": filing.reported.fp,
        "DocumentPeriodEndDate": filing.reported.end.isoformat(),
        "EntityCentralIndexKey": filing.cik,
    }
    values: dict[str, set[str]] = defaultdict(set)
    for node in tree.nodes:
        name = node.qname(node.attrs.get("name", ""))
        tag = node.qname(node.tag)
        ctx = contexts.get(node.attrs.get("contextref", ""))
        if (
            tag is not None
            and tag[0] in IX
            and tag[1] == "nonnumeric"
            and name is not None
            and DEI.fullmatch(name[0])
            and name[1] in required
            and ctx
            and ctx.identifier.zfill(10) == filing.cik
            and ctx.consolidated
        ):
            raw = node.text()
            if name[1] == "DocumentPeriodEndDate" and raw != required[name[1]]:
                raw = _dei_date(node, raw)
            if name[1] == "EntityCentralIndexKey":
                raw = raw.zfill(10)
            values[name[1]].add(raw)
    if any(values[key] != {value} for key, value in required.items()):
        raise DataError("sec_filing_dei_mismatch")


def _dei_date(node: Node, raw: str) -> str:
    fmt = node.qname(node.attrs.get("format", ""))
    if fmt is None or not NUM_FORMAT.fullmatch(fmt[0]):
        return raw
    try:
        if fmt[1] in ("datemonthdayyearen", "date-monthname-day-year-en"):
            return datetime.strptime(raw.replace(".", ""), "%B %d, %Y").date().isoformat()
        if fmt[1] in ("datemonthdayyear", "date-month-day-year"):
            parts = [int(x) for x in re.split(r"[-/. ]+", raw)]
            if len(parts) == 3 and parts[2] >= 1900:
                return date(parts[2], parts[0], parts[1]).isoformat()
    except ValueError:
        pass
    return raw


def _anchor(node: Node, raw: str, anchors: dict[tuple[int, int], Block]) -> Digest | None:
    if not raw or node.hidden():
        return None
    cell = node.inside("td", "th")
    if cell is None and node.inside("table") is not None:
        return None
    # A paragraph can be coalesced with an enclosing inline-continuation wrapper.
    candidates = (cell,) if cell is not None else node.ancestors()[1:]
    for candidate in candidates:
        block = anchors.get(candidate.pos)
        if block is not None and raw in block.text:
            return block.id
    return None


def parse(
    filing: SecFiling,
    data: bytes,
    sha: str,
    index: Index,
    *,
    periods: tuple[FiscalPeriod, ...] | None = None,
) -> ParsedFiling:
    periods = calendar(filing.cik) if periods is None else periods
    issues: Counter[str] = Counter()
    tree = FilingHTML(data)
    doc_blocks = blocks(tree, filing.accession, sha)
    anchors = {(b.source.line, b.source.column): b for b in doc_blocks}
    contexts: dict[str, Context] = {}
    units: dict[str, tuple[Measures, Measures]] = {}
    invalid_ids = set()
    numeric = []
    for node in tree.nodes:
        name = node.qname(node.tag)
        if name is None:
            continue
        if name[0] in IX and name[1] == "nonfraction":
            numeric.append(node)
        key = node.attrs.get("id")
        if not key or name not in ((XBRL, "context"), (XBRL, "unit")):
            continue
        if key in contexts or key in units or key in invalid_ids:
            raise DataError("sec_duplicate_resource_id")
        try:
            if name[1] == "context":
                contexts[key] = _context(node)
            else:
                units[key] = _unit(node)
        except (DataError, ValueError):
            invalid_ids.add(key)
            issues["invalid_context_or_unit"] += 1
    if not filing.form.endswith("/A"):
        _validate_dei(filing, tree, contexts)
    else:
        issues["unlinked_amendment"] += 1
    records = []
    for node in numeric:
        attrs = node.attrs
        name = node.qname(attrs.get("name", ""))
        context_id, unit_id = attrs.get("contextref", ""), attrs.get("unitref", "")
        ctx, unit = contexts.get(context_id), units.get(unit_id)
        if (
            not name
            or not name[0]
            or not ctx
            or not unit
            or ctx.identifier.zfill(10) != filing.cik
            or ctx.scheme not in ("http://www.sec.gov/CIK", "https://www.sec.gov/CIK")
        ):
            issues["unresolved_fact_resource"] += 1
            continue
        currency = (
            unit[0][0][1] if len(unit[0]) == 1 and not unit[1] and unit[0][0][0] == ISO else None
        )
        taxonomy, tag = name
        binding = METRICS.get(tag) if GAAP.fullmatch(taxonomy) else None
        if binding and binding[1] != ("duration" if ctx.start else "instant"):
            issues["concept_period_mismatch"] += 1
            binding = None
        raw = node.text(skip=frozenset(("ix:exclude",)))
        block_id = _anchor(node, raw, anchors)
        try:
            if not re.fullmatch(r"-?[0-9]{1,2}", attrs.get("scale", "0")):
                raise DataError("sec_invalid_financial_scale")
            scale = int(attrs.get("scale", "0"))
            if not -18 <= scale <= 18:
                raise DataError("sec_invalid_financial_scale")
            for field in ("decimals", "precision"):
                if field in attrs and not re.fullmatch(r"INF|-?[0-9]{1,3}", attrs[field]):
                    raise DataError("sec_invalid_financial_precision")
            nil = any(
                value in ("true", "1")
                and node.qname(key) == ("http://www.w3.org/2001/XMLSchema-instance", "nil")
                for key, value in attrs.items()
                if key.endswith(":nil")
            )
            value = _value(node, raw, nil, scale)
        except DataError as exc:
            issues[str(exc)] += 1
            continue
        cf: Literal["agree", "absent", "different", "not_applicable"] = "not_applicable"
        if binding and ctx.consolidated and currency and value is not None:
            hits = index.get(
                (
                    tag,
                    filing.accession,
                    currency,
                    ctx.start.isoformat() if ctx.start else None,
                    ctx.end.isoformat(),
                    filing.form,
                )
            )
            cf = "absent" if not hits else "agree" if hits == {value} else "different"
        status: Literal["anchored", "unverified", "conflicting"] = (
            "conflicting" if cf == "different" else "anchored" if block_id else "unverified"
        )
        issues[status] += 1
        records.append(
            Fact(
                id=identifier(
                    PARSER, MAP, filing.accession, sha, node.pos, attrs.get("id"), taxonomy, tag
                ),
                taxonomy=taxonomy,
                tag=tag,
                concept=attrs["name"],
                metric=binding[0] if binding else None,
                context_id=context_id,
                context=ctx,
                period=period_for(periods, ctx),
                unit_id=unit_id,
                numerator=unit[0],
                denominator=unit[1],
                currency=currency,
                raw=raw,
                scale=scale,
                sign=attrs.get("sign"),
                decimals=attrs.get("decimals"),
                precision=attrs.get("precision"),
                transform=attrs.get("format"),
                value=value,
                nil=nil,
                inline=locator(node),
                block_id=block_id,
                status=status,
                company_facts=cf,
            )
        )
    if not doc_blocks or (not filing.form.endswith("/A") and not records):
        raise DataError("sec_empty_parsed_document")
    return ParsedFiling(
        filing=filing,
        asset=sha,
        encoding=tree.encoding,
        blocks=doc_blocks,
        facts=tuple(records),
        issues=dict(issues),
    )
