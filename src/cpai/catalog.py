"""Read-only indexes of issuer, filing and source-backed financial data."""

from datetime import date
from typing import Any

from cpai.agent.answer import _amount, company_name
from cpai.agent.routing import Measure, financial_period
from cpai.sec.corpus import Request, SecSnapshot, SecStore, select
from cpai.sec.scope import SecFiling

METRICS = {
    "revenue": "Revenue",
    "net_income": "Net income",
    "operating_income": "Operating income",
    "operating_cash_flow": "Operating cash flow",
    "total_assets": "Total assets",
    "total_liabilities": "Total liabilities",
}


def catalog(snapshot: SecSnapshot) -> dict[str, Any]:
    issuers = {i.cik: i for i in snapshot.acquisition.issuers}
    artifacts = {a.url: a for a in snapshot.acquisition.artifacts}
    return {
        "snapshot": snapshot.id,
        "cutoff": snapshot.acquisition.coverage_through.isoformat(),
        "metrics": METRICS,
        "companies": [
            {"ticker": i.ticker, "name": company_name(i.name), "cik": cik}
            for cik, i in issuers.items()
        ],
        "filings": [
            {
                "accession": f.accession,
                "ticker": issuers[f.cik].ticker,
                "form": f.form,
                "filed": f.filed_on.isoformat(),
                "observed": artifacts[f.url].acquired_at.date().isoformat(),
                "period": f.reported.model_dump(mode="json"),
                "url": f.url,
            }
            for f in snapshot.acquisition.filings
        ],
    }


def observations(
    store: SecStore, snapshot: SecSnapshot, filing: SecFiling, cutoff: date
) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for key in METRICS:
        result = select(
            store,
            snapshot,
            Request(
                cik=filing.cik,
                metric=key,
                period=financial_period(filing, Measure(numerator=key)),
                as_of=cutoff,
            ),
        )
        rows[key] = {
            "gap": result.reason,
            "period": result.observations[0].period.model_dump(mode="json")
            if result.observations and result.observations[0].period
            else None,
            "exact": str(result.value) if result.value is not None else None,
            "display": _amount(result.value, "USD") if result.value is not None else None,
            "cells": [
                {
                    "id": c.id,
                    "text": c.text,
                    "item": c.item,
                    "line": c.source.line,
                    "column": c.source.column,
                    "html_id": c.source.html_id,
                    "row": c.row,
                    "cell": c.column,
                }
                for c in result.evidence
            ],
        }
    return rows


def sections(store: SecStore, snapshot: SecSnapshot, accession: str) -> list[str]:
    document = next(d for d in snapshot.documents if d.accession == accession)
    return list(
        dict.fromkeys(block.item for block in store.document(document).blocks if block.item)
    )
