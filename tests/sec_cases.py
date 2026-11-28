"""Generated SEC-shaped fixtures. Every amount and accession here is synthetic."""

import json
from datetime import UTC, date, datetime, time, timedelta

from cpai.sec.acquire import Cache
from cpai.sec.corpus import SecStore
from cpai.sec.scope import PILOT, SecFiling, calendar, facts_url, submissions_url

APPLE, MICROSOFT = PILOT
STAMP = datetime(2026, 11, 28, 17, tzinfo=UTC)


def submission(cik: str) -> bytes:
    ticker, name, _, _ = PILOT[cik]
    columns: dict[str, list[object]] = {
        key: []
        for key in (
            "reportDate",
            "form",
            "accessionNumber",
            "filingDate",
            "acceptanceDateTime",
            "primaryDocument",
            "isInlineXBRL",
        )
    }
    for n, period in enumerate(calendar(cik)):
        filed = period.end + timedelta(days=26)
        row = (
            period.end.isoformat(),
            "10-K" if period.fp == "FY" else "10-Q",
            f"{cik}-{filed.year % 100:02d}-{n + 1:06d}",
            filed.isoformat(),
            datetime.combine(filed, time(20), UTC).isoformat(),
            f"cpai-{n}.htm",
            1,
        )
        for key, value in zip(columns, row, strict=True):
            columns[key].append(value)
    return json.dumps(
        {"cik": cik, "name": name, "tickers": [ticker], "filings": {"recent": columns}}
    ).encode()


def context(cik: str, key: str, end: date, start: date | None, extra: str = "") -> str:
    interval = (
        f"<xbrli:startDate>{start}</xbrli:startDate><xbrli:endDate>{end}</xbrli:endDate>"
        if start
        else f"<xbrli:instant>{end}</xbrli:instant>"
    )
    return (
        f'<xbrli:context id="{key}"><xbrli:entity>'
        f'<xbrli:identifier scheme="http://www.sec.gov/CIK">{cik}</xbrli:identifier>'
        f"{extra}</xbrli:entity><xbrli:period>{interval}</xbrli:period></xbrli:context>"
    )


def number(tag: str, raw: str, key: str = "now", extra: str = "") -> str:
    return (
        f'<ix:nonFraction name="us-gaap:{tag}" contextRef="{key}" unitRef="USD" '
        f'format="ixt:num-dot-decimal" scale="6" decimals="-6" {extra}>{raw}</ix:nonFraction>'
    )


def html(f: SecFiling, revenue: str = "1,234") -> bytes:
    p = f.reported
    previous = next((x for x in calendar(f.cik) if x.fy == p.fy - 1 and x.fp == p.fp), p)
    ytd_start = next(x.start for x in calendar(f.cik) if x.fy == p.fy and x.fp == "Q1")
    report_end = p.end.strftime("%B %d, %Y")
    return f"""<html xmlns:ix="http://www.xbrl.org/2013/inlineXBRL"
      xmlns:xbrli="http://www.xbrl.org/2003/instance"
      xmlns:iso4217="http://www.xbrl.org/2003/iso4217"
      xmlns:us-gaap="http://fasb.org/us-gaap/2025"
      xmlns:xbrldi="http://xbrl.org/2006/xbrldi" xmlns:dei="http://xbrl.sec.gov/dei/2025"
      xmlns:ixt="http://www.xbrl.org/inlineXBRL/transformation/2020-02-12">
    <head><title>cpai synthetic test</title><script src="https://example.invalid"></script></head>
    <body>
    <div style="display:none"><ix:header><ix:hidden>
    <ix:nonNumeric name="dei:EntityCentralIndexKey" contextRef="now">{f.cik}</ix:nonNumeric>
    <ix:nonNumeric name="dei:DocumentType" contextRef="now">{f.form}</ix:nonNumeric>
    <ix:nonNumeric name="dei:DocumentFiscalYearFocus" contextRef="now">{p.fy}</ix:nonNumeric>
    <ix:nonNumeric name="dei:DocumentFiscalPeriodFocus" contextRef="now">{p.fp}</ix:nonNumeric>
    <ix:nonNumeric name="dei:DocumentPeriodEndDate" contextRef="now"
         format="ixt:date-monthname-day-year-en">{report_end}</ix:nonNumeric>
    </ix:hidden><ix:resources>
    {context(f.cik, "now", p.end, p.start)}
    {context(f.cik, "prev", previous.end, previous.start)}
    {context(f.cik, "ytd", p.end, ytd_start)}
    {context(f.cik, "instant", p.end, None)}
    {
        context(
            f.cik,
            "segment",
            p.end,
            p.start,
            "<xbrli:segment><xbrldi:explicitMember"
            ' dimension="us-gaap:SegmentAxis">us-gaap:TestMember</xbrldi:explicitMember>'
            "</xbrli:segment>",
        )
    }
    <xbrli:unit id="USD"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>
    </ix:resources></ix:header></div>
    <h2>Item 1. Financial Statements</h2>
    <p>Present as millions of dollars.
    <p>Present as millions of dollars.
    <table id="statement"><caption>Consolidated Statements</caption>
    <tr><th rowspan="2">Metric<th colspan="2" id="date">Reporting date
    <tr><th>Current<th>Previous
    <tr><td>Revenue<td headers="date">{
        number("RevenueFromContractWithCustomerExcludingAssessedTax", revenue)
    }
    <td>{
        number(
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            revenue if p.fy == 2024 else "1,100",
            "prev",
        )
    }
    <tr><td>Income<td>{number("NetIncomeLoss", "15", extra='sign="-"')}
    <tr><td>Operating income<td>{number("OperatingIncomeLoss", "25")}
    <tr><td>Assets<td>{number("Assets", "75", "instant")}
    <tr><td>Cash<td>{number("CashAndCashEquivalentsAtCarryingValue", "27", "instant")}
    <tr><td>Operating cash<td>{number("NetCashProvidedByUsedInOperatingActivities", "88", "ytd")}
    <tr><td>Qualifier<table><tr><td>nested label</table><td>{
        number("OperatingIncomeLoss", "1", "segment")
    }
    </table>
    <div style="visibility:hidden">{number("GrossProfit", "98")}</div>
    <div role="doc-footnote">1. Period labels refer to the fiscal calendar.</div>
    </body></html>""".encode()


def fill(cache: Cache, *, reuse_apple_submissions: bool = False) -> SecStore:
    for cik in PILOT:
        if cik != APPLE or not reuse_apple_submissions:
            cache.put(submissions_url(cik), "application/json", submission(cik), STAMP)
        cache.put(
            facts_url(cik),
            "application/json",
            json.dumps({"cik": cik, "facts": {}}).encode(),
            STAMP,
        )
    for filing in cache.plan():
        cache.put(filing.url, "text/html", html(filing), STAMP)
    return SecStore(cache, "synthetic_sec_fixture")
