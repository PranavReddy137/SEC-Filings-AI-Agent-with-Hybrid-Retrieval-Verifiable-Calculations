"""Freeze source-cell review inputs, then compare the pinned offline and database selections."""

import argparse
import json
import re
from collections import Counter
from decimal import Decimal

from audits.m1.checkpoint import ROOT, emit
from audits.m1.source_rows import NUM, StatementHTML, collect, statement_candidates
from cpai.data.models import FiscalPeriod
from cpai.sec.acquire import Cache
from cpai.sec.corpus import Request, SecSnapshot, SecStore, select
from cpai.sec.postgres import active, verify_facts
from cpai.sec.scope import SecFiling

# Reviewed table starts, in the order income, balance sheet, cash flow.
REVIEWED_TABLES = {
    ("COST", 2023, "FY"): (500245, 561047, 728866),
    ("COST", 2024, "Q3"): (112097, 178679, 404340),
    ("COST", 2025, "FY"): (510842, 563263, 716580),
    ("JPM", 2023, "FY"): (5588668, 5679043, 5812923),
    ("JPM", 2024, "Q3"): (5053457, 5085109, 5236681),
    ("JPM", 2025, "FY"): (5259958, 5349236, 5481651),
    ("NKE", 2023, "FY"): (1260531, 1314231, 1365104),
    ("NKE", 2024, "Q3"): (343850, 413956, 467045),
    ("NKE", 2025, "FY"): (1350142, 1403454, 1453769),
}
SCALES = {"thousands": 1000, "millions": 1000000, "billions": 1000000000}
BALANCE = {"total_assets", "total_liabilities", "cash"}
TITLES = {
    "operating_cash_flow": r"(?:statements?|summary) of cash flows",
    "net_income": r"statements? of (?:income|operations|earnings)",
    "revenue": r"statements? of (?:income|operations|earnings)",
    "total_assets": r"balance sheets?|statements? of financial position",
    "total_liabilities": r"balance sheets?|statements? of financial position",
}

# Statement and note locations reviewed where issuer presentation differs.
# Select these cells from source HTML before comparing their amounts with cpai.
SOURCE_CHOICES = {
    ("WMT", 2025, "Q2", "revenue"): (
        "net_income",
        164295,
        "Consolidated net income attributable to Walmart",
    ),
    ("HD", 2023, "FY", "net_income"): ("net_income", 807637, "Net earnings"),
    ("V", 2023, "FY", "net_income"): ("net_income", 2161267, "Net income"),
    ("XOM", 2025, "Q2", "revenue"): ("revenue", 249484, "Total revenues and other income"),
    ("CVX", 2025, "Q2", "revenue"): ("total_liabilities", 344361, "Total Liabilities*"),
    ("CAT", 2023, "FY", "net_income"): ("total_assets", 2263198, "Total assets"),
    ("CAT", 2023, "FY", "operating_cash_flow"): (
        "operating_cash_flow",
        2490563,
        "Net cash provided by (used for) operating activities",
    ),
}


def chosen_cell(cache, entry, metric, table_column, label):
    table = next(t for t in entry["tables"] if t["position"][1] == table_column)
    row = next(r for r in table["matches"] if r["metric"] == metric and r["label"] == label)
    return case(cache, entry, metric, table, row)


def rounded_cash_cases():
    cache = Cache()
    _, filings = cache.discover("0000104169", expanded=True)
    columns = (1250418, 1081412, 1085247)
    for filing, col in zip((f for f in filings if f.form == "10-K"), columns, strict=True):
        ref = cache.require(filing.url)
        entry = {
            "ticker": "WMT",
            "filing": filing.model_dump(mode="json"),
            "url": ref.url,
            "sha256": ref.sha256,
            "tables": list(statement_candidates(StatementHTML(cache.raw(ref)))),
        }
        yield chosen_cell(cache, entry, "cash", col, "Cash and cash equivalents")


def statement_score(table, metric, year):
    heading = " ".join(" ".join(row) for row in table["headers"]).lower()
    prefix = table["preceding"].lower()
    title = max((m.end() for m in re.finditer(TITLES[metric], prefix)), default=0)
    score = (6 if title > len(prefix) - 180 else 0) + (3 if str(year) in heading else 0)
    score += 2 if 10 <= table["row_count"] <= 100 else 0
    if re.search(
        r"\bchange\b|segment|taxable.equivalent|selected|parent company|unaudited pro forma",
        heading,
    ):
        score -= 8
    kinds = {r["metric"] for r in table["matches"]}
    if metric in BALANCE and {"total_assets", "total_liabilities"} <= kinds:
        score += 4
    if metric in BALANCE and kinds & {"revenue", "net_income"}:
        score -= 6
    if metric in ("net_income", "revenue"):
        score += 4 if {"net_income", "revenue"} <= kinds else 0
        score -= 12 if "operating_cash_flow" in kinds or "total_assets" in kinds else 0
        score -= 7 if "comprehensive" in heading and "income" in heading else 0
    if metric == "operating_cash_flow":
        score += 3 if re.search(r"operating activities|operations", heading) else 0
    return score


def suggest(entries):
    """Choose source cells from the visible financial statements, without iXBRL."""
    cache = Cache()
    for entry in entries:
        period = entry["filing"]["reported"]
        year, fp = period["fy"], period["fp"]
        metrics = (
            ("net_income", "operating_cash_flow")
            if fp == "FY"
            else ("total_assets", "revenue", "total_liabilities")
        )
        if entry["ticker"] == "BAC" and fp != "FY":
            metrics = ("total_assets", "total_liabilities")
        found = 0
        for metric in metrics:
            choice = SOURCE_CHOICES.get((entry["ticker"], year, fp, metric))
            if choice:
                yield chosen_cell(cache, entry, *choice)
                found += 1
                if found == 2:
                    break
                continue
            ranked = []
            for table in entry["tables"]:
                if not (table["units"] or table["preceding_units"]):
                    continue
                rows = [r for r in table["matches"] if r["metric"] == metric]
                if metric == "revenue" and len(rows) > 1:
                    rows = [r for r in rows if r["label"].casefold().startswith("total ")]
                if metric == "net_income" and len(rows) > 1:
                    rows = [r for r in rows if " attributable to " in r["label"].casefold()]
                if len(rows) != 1:
                    continue
                score = statement_score(
                    table, metric, year if fp == "FY" else int(period["end"][:4])
                )
                if metric == "net_income" and " attributable to " in rows[0]["label"].casefold():
                    score += 3
                if score > 2:
                    ranked.append((score, table, rows[0]))
            if not ranked:
                continue
            _, table, row = max(ranked, key=lambda item: item[0])
            yield case(cache, entry, metric, table, row)
            found += 1
            if found == 2:
                break
        if found != 2:
            raise ValueError((entry["ticker"], year, fp, "independent source row needs review"))


def case(cache, entry, metric, table, row, index=0):
    filing = SecFiling.model_validate_json(json.dumps(entry["filing"]))
    period = filing.reported
    if metric in BALANCE:
        period = FiscalPeriod(
            kind="instant", start=None, end=period.end, fy=period.fy, fp=period.fp
        )
    if metric == "operating_cash_flow" and filing.form == "10-Q":
        start = next(
            item.reported.start
            for item in cache.discover(filing.cik, expanded=True)[1]
            if item.reported.fy == period.fy and item.reported.fp == "Q1"
        )
        period = period.model_copy(update={"fp": "YTD", "start": start})
    cells = row["cells"]
    nums = [(i, cell) for i, cell in enumerate(cells[1:], 1) if NUM.fullmatch(cell[2])]
    i, (line, col, printed) = nums[index]
    numeric = printed.lstrip("$ ").replace(" ", "")
    sign = (
        numeric.startswith(("(", "-"))
        or (i > 1 and cells[i - 1][2] in ("(", "$ (", "($"))
        or (i + 1 < len(cells) and cells[i + 1][2] == ")")
    )
    unit = (table["units"] or table["preceding_units"])[0].lower()
    amount = Decimal(numeric.strip("()-").replace(",", "")) * SCALES[unit]
    return {
        "ticker": entry["ticker"],
        "cik": filing.cik,
        "accession": filing.accession,
        "metric": metric,
        "period": period.model_dump(mode="json"),
        "url": entry["url"],
        "asset": entry["sha256"],
        "position": [line, col],
        "table": table["position"],
        "headers": table["headers"],
        "label": row["label"],
        "printed": printed,
        "unit": unit,
        "value": str(-amount if sign else amount),
    }


def reviewed_cases(entries):
    cache = Cache()
    for entry in entries:
        p = entry["filing"]["reported"]
        key = (entry["ticker"], p["fy"], p["fp"])
        if key not in REVIEWED_TABLES:
            continue
        income, balance, cash = (
            next(t for t in entry["tables"] if t["position"][1] == col)
            for col in REVIEWED_TABLES[key]
        )
        matrix = {
            "net_income": income,
            "total_assets": balance,
            "operating_cash_flow": cash,
            "revenue" if entry["ticker"] == "NKE" else "total_liabilities": income
            if entry["ticker"] == "NKE"
            else balance,
        }
        for metric, table in matrix.items():
            rows = [r for r in table["matches"] if r["metric"] == metric]
            if len(rows) != 1:
                raise ValueError((key, metric, [r["label"] for r in rows]))
            yield case(cache, entry, metric, table, rows[0])


def load(count):
    store = ReviewStore(Cache())
    report = json.loads((ROOT / f"candidate-{count}.json").read_text())
    snapshot = SecSnapshot.model_validate_json(store._read("snapshots", report["snapshot"]))
    return store, snapshot


class ReviewStore(SecStore):
    """Retain one verified immutable parsed document across a run of source checks."""

    current_ref = None
    current_document = None

    def document(self, ref):
        if self.current_ref != ref:
            self.current_document = super().document(ref)
            self.current_ref = ref
        return self.current_document


def compare(count, cases, *, postgres=False):
    store, snapshot = load(count)
    if postgres and active().id != snapshot.id:
        raise ValueError("database checkpoint is not active")
    results = []
    for expected in cases:
        request = Request(
            cik=expected["cik"],
            metric=expected["metric"],
            period=FiscalPeriod.model_validate_json(json.dumps(expected["period"])),
            as_of=snapshot.acquisition.coverage_through,
        )
        for vintage in ("original", "known_as_of"):
            request = request.model_copy(update={"vintage": vintage})
            result = select(store, snapshot, request)
            if postgres and result != select(store, snapshot, request, verify_facts):
                raise ValueError("postgres financial result differs")
            matching = [
                b.id
                for b in result.evidence
                if [b.source.line, b.source.column] == expected["position"]
            ]
            conditions = [
                result.value == Decimal(expected["value"]),
                result.filing is not None and result.filing.accession == expected["accession"],
                result.artifact is not None and result.artifact.sha256 == expected["asset"],
                any(
                    f.block_id in matching
                    and f.currency == "USD"
                    and f.context.consolidated
                    and (f.context.start, f.context.end)
                    == (request.period.start, request.period.end)
                    and f.value == Decimal(expected["value"])
                    for f in result.observations
                ),
            ]
            results.append(
                {
                    "ticker": expected["ticker"],
                    "metric": request.metric,
                    "vintage": vintage,
                    "period": expected["period"],
                    "accession": expected["accession"],
                    "status": "pass" if all(conditions) else "fail",
                    "checks": conditions,
                    "gap": result.reason,
                    "actual_value": str(result.value),
                    "evidence": matching,
                }
            )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=int, choices=(5, 10, 20), required=True)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--phase", default="initial")
    args = parser.parse_args()
    path = ROOT / f"expected-{args.checkpoint}.json"
    if args.freeze:
        if path.exists():
            raise FileExistsError(path)
        start = {5: 2, 10: 5, 20: 10}[args.checkpoint]
        entries = collect(args.checkpoint, start)
        cases = list(reviewed_cases(entries) if args.checkpoint == 5 else suggest(entries))
        if args.checkpoint == 20:
            cases.extend(rounded_cash_cases())
        emit(path, cases)
        print(json.dumps({"transcriptions": len(cases)}))
    else:
        cases = json.loads(path.read_text())
        results = compare(args.checkpoint, cases)
        emit(ROOT / f"checks-{args.checkpoint}-{args.phase}.json", results)
        print(json.dumps(dict(Counter(x["status"] for x in results))))
        if any(r["status"] != "pass" for r in results):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
