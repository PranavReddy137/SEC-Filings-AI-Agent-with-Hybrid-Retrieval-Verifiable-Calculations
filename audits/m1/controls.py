"""Accession-scoped typed gap and vintage controls on the real candidates."""

import argparse
import json

from audits.m1.checkpoint import ROOT, emit
from audits.m1.verify import load
from cpai.sec.corpus import Request, select
from cpai.sec.postgres import verify_facts


def run(count, *, postgres=False):
    store, snapshot = load(count)
    issuers = {i.ticker: i.cik for i in snapshot.acquisition.issuers}
    results = []

    def check(
        label, ticker, metric, year, fp, expected, *, request_updates=None, period_updates=None
    ):
        cik = issuers[ticker]
        period = next(p for p in snapshot.acquisition.periods(cik) if p.fy == year and p.fp == fp)
        if period_updates:
            period = period.model_copy(update=period_updates)
        request = Request(
            cik=cik, metric=metric, period=period, as_of=snapshot.acquisition.coverage_through
        )
        if request_updates:
            request = request.model_copy(update=request_updates)
        offline = select(store, snapshot, request)
        if postgres and offline != select(store, snapshot, request, verify_facts):
            raise ValueError(f"{label} postgres parity failed")
        actual = offline.reason or offline.status
        results.append(
            dict(label=label, expected=expected, actual=actual, passed=actual == expected)
        )

    check("bank operating income", "JPM", "operating_income", 2025, "FY", "missing_observation")
    check(
        "quarter cash flow without derivation",
        "COST",
        "operating_cash_flow",
        2024,
        "Q3",
        "missing_observation",
    )
    check(
        "no discrete Q4",
        "AAPL",
        "revenue",
        2025,
        "FY",
        "period_mismatch",
        period_updates={"fp": "Q4"},
    )
    check(
        "incompatible currency",
        "NKE",
        "revenue",
        2025,
        "FY",
        "incompatible_unit",
        request_updates={"currency": "EUR"},
    )
    if count >= 10:
        check(
            "incorporated annual statement", "IBM", "net_income", 2023, "FY", "missing_observation"
        )
        check("AMD original remains eligible", "AMD", "net_income", 2025, "FY", "selected")
        check(
            "unlinked AMD amendment",
            "AMD",
            "net_income",
            2025,
            "FY",
            "unlinked_amendment",
            request_updates={"vintage": "known_as_of"},
        )
    if count == 20:
        check(
            "Walmart sales and total revenue",
            "WMT",
            "revenue",
            2025,
            "Q2",
            "conflicting_observations",
        )
        check(
            "Chevron sales and total revenue",
            "CVX",
            "revenue",
            2025,
            "Q2",
            "conflicting_observations",
        )
        check(
            "Caterpillar unbound annual profit",
            "CAT",
            "net_income",
            2023,
            "FY",
            "missing_observation",
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=int, choices=(5, 10, 20), required=True)
    args = parser.parse_args()
    rows = run(args.checkpoint)
    emit(ROOT / f"controls-{args.checkpoint}.json", rows)
    print(json.dumps(rows))
    if not all(row["passed"] for row in rows):
        raise SystemExit(1)
