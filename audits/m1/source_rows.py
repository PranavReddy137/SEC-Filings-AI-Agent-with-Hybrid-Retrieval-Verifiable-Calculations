"""Extract visible statement rows independently of cpai's iXBRL parser."""

import argparse
import json
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser

from cpai.sec.acquire import ISSUERS, Cache
from cpai.sec.scope import EXPANSION, PILOT


@dataclass
class Cell:
    line: int
    column: int
    text: list[str] = field(default_factory=list)

    @property
    def printed(self) -> str:
        return " ".join("".join(self.text).split())


@dataclass
class Table:
    line: int
    column: int
    rows: list[list[Cell]] = field(default_factory=list)
    row: list[Cell] | None = None
    cell: Cell | None = None


class StatementHTML(HTMLParser):
    def __init__(self, raw: bytes):
        super().__init__(convert_charrefs=True)
        self.tables: list[Table] = []
        self.stack: list[Table] = []
        self.prefix: dict[tuple[int, int], str] = {}
        self.context = ""
        self.hidden = False
        self.feed(raw.decode("utf-8-sig"))
        self.close()

    def handle_starttag(self, tag, attrs):
        if tag == "ix:hidden":
            self.hidden = True
        if self.hidden:
            return
        line, col = self.getpos()
        if tag == "table":
            self.prefix[line, col + 1] = self.context[-1300:]
            table = Table(line, col + 1)
            self.tables.append(table)
            self.stack.append(table)
        elif self.stack:
            table = self.stack[-1]
            if tag == "tr":
                table.row = []
                table.rows.append(table.row)
            elif tag in ("td", "th") and table.row is not None:
                table.cell = Cell(line, col + 1)
                table.row.append(table.cell)
            elif tag == "br" and table.cell:
                table.cell.text.append(" ")

    def handle_endtag(self, tag):
        if tag == "ix:hidden":
            self.hidden = False
        if not self.stack or self.hidden:
            return
        table = self.stack[-1]
        if tag == "table":
            self.stack.pop()
        elif tag == "tr":
            table.row = None
            table.cell = None
        elif tag in ("td", "th"):
            table.cell = None

    def handle_data(self, data):
        if self.hidden:
            return
        text = " ".join(data.split())
        if text:
            self.context = (self.context + " " + text)[-1300:]
        if self.stack and self.stack[-1].cell:
            self.stack[-1].cell.text.append(data)


LABELS = {
    "revenue": (
        r"(?:total )?(?:net (?:sales|revenues?)|sales|revenues?|sales to customers"
        r"|sales and other operating revenues?|revenues and other income)"
    ),
    "net_income": (
        r"(?:consolidated )?(?:net (?:income|earnings|loss)|profit)"
        r"(?:\s*\((?:loss|income)\))?(?: attributable to .+)?"
    ),
    "total_assets": r"total assets",
    "total_liabilities": r"total liabilities",
    "cash": r"cash and cash equivalents",
    "operating_cash_flow": (
        r"(?:net cash (?:flows? from|provided by|used in|\(used in\)"
        r"|provided by/?\s*\(used (?:in|for)\)|\(used in\)/provided by|from|provided from)"
        r" operating activities"
        r"|cash flows? from operating activities|cash provided \(used\) by operations"
        r"|total operating activities)"
    ),
}
NUM = re.compile(r"\$?\s*\(?-?\s*\d[\d,]*(?:\.\d+)?\s*\)?")
UNIT = re.compile(r"\b(?:in )?(thousands|millions|billions)(?=\b)", re.I)


def text(row):
    return [c.printed for c in row if c.printed]


def metric_of(row):
    values = text(row)
    if values:
        label = re.sub(r"\s*(?:\([a-z]\)|\*)$", "", values[0].casefold().strip(" :"))
        if "noncontrolling" in label:
            return None
        return next((k for k, pattern in LABELS.items() if re.fullmatch(pattern, label)), None)
    return None


def statement_candidates(parsed):
    for table in parsed.tables:
        kinds = {metric_of(row) for row in table.rows}
        if not any(kinds):
            continue
        shown = [text(row) for row in table.rows if text(row)]
        pre = parsed.prefix[table.line, table.column]
        units = UNIT.findall(" ".join(str(row) for row in shown[:6]))
        preceding = UNIT.findall(pre)
        rows = []
        for row in table.rows:
            metric = metric_of(row)
            if metric and any(NUM.fullmatch(cell.printed) for cell in row):
                rows.append(
                    {
                        "metric": metric,
                        "label": text(row)[0],
                        "cells": [
                            [cell.line, cell.column, cell.printed] for cell in row if cell.printed
                        ],
                    }
                )
        if rows:
            yield {
                "position": [table.line, table.column],
                "row_count": len(shown),
                "headers": shown[:5],
                "units": units,
                "preceding_units": preceding[-1:],
                "preceding": pre[-260:],
                "matches": rows,
            }


def collect(checkpoint, first=2):
    cache = Cache()
    for idx, cik in enumerate(ISSUERS[first:checkpoint], first):
        ticker = (PILOT | EXPANSION)[cik][0]
        _, filings = cache.discover(cik, expanded=True)
        periods = (
            ((2023, "FY"), (2024, "Q3"), (2025, "FY"))
            if idx < 5
            else (
                # IBM's primary annual filing incorporates the statements by reference.
                (2023, "Q3" if ticker == "IBM" else "FY"),
                (2025, "Q2"),
            )
        )
        for filing in filings:
            if (
                filing.form.endswith("/A")
                or (filing.reported.fy, filing.reported.fp) not in periods
            ):
                continue
            artifact = cache.require(filing.url)
            yield {
                "ticker": ticker,
                "filing": filing.model_dump(mode="json"),
                "sha256": artifact.sha256,
                "url": artifact.url,
                "tables": list(statement_candidates(StatementHTML(cache.raw(artifact)))),
            }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--checkpoint", type=int, choices=(5, 10, 20), required=True)
    args = cli.parse_args()
    for entry in collect(args.checkpoint):
        print(json.dumps(entry))
