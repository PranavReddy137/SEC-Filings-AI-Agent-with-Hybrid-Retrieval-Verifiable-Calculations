"""Check the FY2024 transcription against inert source cells and pinned cpai results."""

import argparse
import json
import re
from decimal import Decimal
from html import unescape
from pathlib import Path

from cpai.sec.acquire import Cache
from cpai.sec.corpus import Request, SecStore, select
from cpai.sec.postgres import active, verify_facts

ROOT = Path(__file__).parent
# The row coordinates are 1-based decoded HTML positions. The financial columns
# below come from the original statement headings, independently of XBRL contexts.
SOURCES = [
    (
        "AAPL",
        "0000320193-24-000123",
        "10-K",
        "2023-10-01",
        "2024-09-28",
        [
            (8, 491178, "391,035"),
            (8, 518049, "93,736"),
            (8, 509990, "123,216"),
            (8, 580855, "364,980"),
            (8, 564436, "29,943"),
            (8, 681109, "118,254"),
        ],
    ),
    (
        "AAPL",
        "0000320193-24-000081",
        "10-Q",
        "2024-03-31",
        "2024-06-29",
        [
            (8, 132738, "85,777"),
            (8, 167392, "21,448"),
            (8, 157037, "25,352"),
            (8, 241925, "331,612"),
            (8, 225666, "25,565"),
            (8, 346502, "91,443"),
        ],
    ),
    (
        "MSFT",
        "0000950170-24-087843",
        "10-K",
        "2023-07-01",
        "2024-06-30",
        [
            (4261, 4, "245,122"),
            (4600, 4, "88,136"),
            (4492, 4, "109,433"),
            (5268, 4, "512,163"),
            (5074, 4, "18,315"),
            (6002, 4, "118,548"),
        ],
    ),
    (
        "MSFT",
        "0000950170-24-048288",
        "10-Q",
        "2024-01-01",
        "2024-03-31",
        [
            (673, 4, "61,858"),
            (1111, 4, "21,939"),
            (971, 4, "27,581"),
            (1951, 4, "484,275"),
            (1760, 4, "19,634"),
            (2808, 4, "81,353"),
        ],
    ),
]
METRICS = (
    "revenue",
    "net_income",
    "operating_income",
    "total_assets",
    "cash",
    "operating_cash_flow",
)


def visible(markup):
    return " ".join(unescape(re.sub(r"<[^>]*>", "", markup)).split())


def verify(postgres, store=None, snapshot=None):
    store = SecStore(Cache()) if store is None else store
    snapshot = store.active() if snapshot is None else snapshot
    if postgres:
        assert active().id == snapshot.id
        fixture = active("synthetic_sec_fixture")
        assert fixture.id != snapshot.id and fixture.source_kind == "synthetic_sec_fixture"
    results = []
    for issuer, accession, form, start, end, transcribed in SOURCES:
        filing = next(f for f in snapshot.acquisition.filings if f.accession == accession)
        ref = store.cache.require(filing.url)
        raw = store.cache.raw(ref).decode()
        offsets = [0, *(m.end() for m in re.finditer("\n", raw))]
        for metric, (line, col, printed) in zip(METRICS, transcribed, strict=True):
            first = offsets[line - 1] + col - 1
            row = raw[first : raw.lower().index("</tr>", first)]
            assert row.lower().startswith("<tr")
            cells = list(re.finditer(r"<td\b[^>]*>.*?</td>", row, re.S | re.I))
            nums = [c for c in cells if re.fullmatch(r"\$?\s*[\d,]+", visible(c[0]))]
            cashflow = metric == "operating_cash_flow"
            balance = metric in ("cash", "total_assets")
            quarter = form == "10-Q"
            idx = 2 if issuer == "MSFT" and quarter and cashflow else 0
            cell = nums[idx]
            assert visible(cell[0]).lstrip("$ ") == printed
            left, right = first + cell.start(), first + cell.end()
            fp = "FY" if not quarter else "YTD" if cashflow else "Q3"
            begin = None if balance else start
            if quarter and cashflow:
                begin = "2023-10-01" if issuer == "AAPL" else "2023-07-01"
            period = dict(
                kind="instant" if balance else "duration", start=begin, end=end, fy=2024, fp=fp
            )
            req = Request.model_validate_json(
                json.dumps(dict(cik=filing.cik, metric=metric, as_of="2026-11-28", period=period))
            )
            expected = Decimal(printed.replace(",", "")) * 1000000
            for vintage in ("original", "known_as_of"):
                query = req.model_copy(update={"vintage": vintage})
                selected = select(store, snapshot, query, verify_facts if postgres else None)
                if postgres:
                    assert selected == select(store, snapshot, query)
                anchors = [
                    o.block_id
                    for o in selected.observations
                    if o.period == req.period
                    and o.currency == "USD"
                    and o.context.consolidated
                    and o.value == expected
                    and left <= offsets[o.inline.line - 1] + o.inline.column - 1 < right
                    and any(
                        b.id == o.block_id
                        and offsets[b.source.line - 1] + b.source.column - 1 == left
                        for b in selected.evidence
                    )
                ]
                ok = bool(
                    anchors
                    and selected.filing == filing
                    and selected.status == "selected"
                    and selected.vintage == vintage
                    and filing.form == form
                    and next(i.ticker for i in snapshot.acquisition.issuers if i.cik == filing.cik)
                    == issuer
                    and selected.artifact == ref
                    and selected.value == expected
                )
                results.append(
                    dict(
                        issuer=issuer,
                        accession=accession,
                        form=form,
                        metric=metric,
                        statement="balance sheet"
                        if balance
                        else "cash flows"
                        if cashflow
                        else "income",
                        row_label=visible(cells[0][0]),
                        row=[line, col],
                        column_index=idx + 1,
                        cell_offset=left,
                        source_sha256=ref.sha256,
                        source_url=filing.url,
                        displayed=printed,
                        units="USD millions",
                        scale=6,
                        expected=str(expected),
                        actual=format(selected.value, "f") if selected.value is not None else None,
                        period=period,
                        vintage=vintage,
                        evidence=anchors,
                        status="PASS" if ok else "FAIL",
                    )
                )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--postgres", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = verify(args.postgres)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(sum(r["status"] == "PASS" for r in results), "/", len(results), "vintage checks")
    raise SystemExit(any(r["status"] != "PASS" for r in results))
