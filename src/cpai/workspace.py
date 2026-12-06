"""Compose a read-only research workspace from verified agent responses."""

from decimal import Decimal
from functools import lru_cache
from typing import Any
from urllib.parse import urlsplit

from cpai.agent.answer import _amount, company_name, metric_label
from cpai.sec.corpus import SecSnapshot, SecStore


def _source(url: str) -> str:
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.netloc != "www.sec.gov"
        or not parsed.path.startswith("/Archives/edgar/data/")
    ):
        raise ValueError("unexpected research source URL")
    return url


def compose_workspace(
    record: dict[str, Any], store: SecStore, snapshot: SecSnapshot
) -> dict[str, Any]:
    """Project recorded evidence and exact values into tables, charts and findings."""
    response = record["response"]
    answer = response["answer"]
    if record["trace"]["snapshot"] != snapshot.id:
        raise ValueError("research output does not match the evidence snapshot")
    names = {i.ticker: company_name(i.name) for i in snapshot.acquisition.issuers}
    filings = {f.accession: f for f in snapshot.acquisition.filings}
    documents = {d.accession: d for d in snapshot.documents}
    evidence: dict[str, Any] = {}
    series: dict[str, Any] = {}

    @lru_cache(maxsize=12)
    def blocks(accession: str) -> dict[str, Any]:
        return {block.id: block for block in store.document(documents[accession]).blocks}

    def source(
        id: str,
        accession: str,
        ticker: str,
        url: str,
        item: str | None,
        text: str,
        label: str,
        locator: dict[str, Any],
        period: dict[str, Any],
    ) -> None:
        filing = filings[accession]
        if _source(url) != filing.url:
            raise ValueError("citation URL does not match the pinned filing")
        evidence[id] = {
            "issuer": names[ticker],
            "accession": accession,
            "url": url,
            "form": filing.form,
            "filed": filing.filed_on.isoformat(),
            "period": period,
            "item": item,
            "excerpt": text,
            "label": label,
            "locator": locator,
        }

    for point in response.get("financial", []):
        if point["value"] is None:
            continue
        ticker = point["ticker"]
        metric = metric_label(point["operands"][0]["metric"], bool(point.get("formula")))
        group = series.setdefault(
            metric, {"label": metric.capitalize(), "unit": point["unit"], "rows": []}
        )
        ids = []
        for operand in point["operands"]:
            selection = operand["selection"]
            for block in selection["evidence"]:
                accession = selection["filing"]["accession"]
                if documents[accession].asset != selection["artifact"]["sha256"]:
                    raise ValueError("financial evidence does not match the filing digest")
                if blocks(accession)[block["id"]].text != block["text"]:
                    raise ValueError("financial excerpt does not match the pinned statement")
                ids.append(block["id"])
                source(
                    block["id"],
                    accession,
                    ticker,
                    selection["artifact"]["url"],
                    block["item"],
                    block["text"],
                    operand["metric"].replace("_", " ").capitalize()
                    + " · "
                    + _amount(Decimal(selection["value"]), "USD"),
                    block["source"] | {"row": block["row"], "cell": block["column"]},
                    point["period"],
                )
                evidence[block["id"]]["exact"] = selection["value"]
        group["rows"].append(
            {
                "id": point["id"],
                "formula": point.get("formula"),
                "ticker": ticker,
                "issuer": names[ticker],
                "period": point["period"],
                "exact": point["value"],
                "unit": point["unit"],
                "display": _amount(Decimal(point["value"]), point["unit"]),
                "evidence": ids,
            }
        )

    for claim in response.get("narrative_claims", []):
        c = claim["citation"]
        ref = documents[c["accession"]]
        block = blocks(c["accession"])[c["block_id"]]
        if ref.asset != c["source_digest"] or block.text[c["start"] : c["end"]] != claim["quote"]:
            raise ValueError("narrative excerpt does not match the pinned filing")
        source(
            c["id"],
            c["accession"],
            c["ticker"],
            c["url"],
            c["item"],
            claim["quote"],
            "Filing disclosure",
            c["locator"],
            c["period"],
        )

    for group in series.values():
        rows = group["rows"]
        same_company = len({p["ticker"] for p in rows}) == 1
        same_fiscal = len({(p["period"]["fy"], p["period"]["fp"]) for p in rows}) == 1
        if same_company:
            rows.sort(key=lambda p: p["period"]["end"])
        group["chart"] = (
            "line"
            if same_company and len(rows) >= 3
            else "bar"
            if same_fiscal and len(rows) > 1
            else None
        )

    findings = []
    for finding in answer["findings"]:
        if not set(finding["evidence_ids"]) <= evidence.keys():
            raise ValueError("finding lacks inspectable source evidence")
        ids = finding["obligations"]
        if finding.get("citation") or any(key.startswith("C") for key in ids):
            findings.append(
                {
                    "text": finding["text"],
                    "evidence": finding["evidence_ids"],
                    "kind": "disclosure" if finding.get("citation") else "calculation",
                }
            )
    highlights = answer.get("highlights", [])
    summary_ids = list(
        dict.fromkeys(key for finding in highlights for key in finding["evidence_ids"])
    )
    return {
        "id": record["id"],
        "question": record["question"],
        "status": response["status"],
        "cutoff": response.get("effective_cutoff"),
        "availability": response.get("availability"),
        "conclusion": answer["conclusion"],
        "highlights": [{"text": f["text"], "evidence": f["evidence_ids"]} for f in highlights],
        "calculations": response.get("calculations", []),
        "reason": response["reason"],
        "findings": findings,
        "series": list(series.values()),
        "evidence": evidence,
        "coverage": answer["coverage"],
        "trace": record["trace"],
        "evidence_summary": summary_ids,
    }
