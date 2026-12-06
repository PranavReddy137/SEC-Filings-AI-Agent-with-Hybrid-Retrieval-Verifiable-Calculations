"""Check and list the delivered canonical recordings without rerunning retrieval."""

import json
from collections import Counter
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from pathlib import Path

from cpai.data.models import digest

ROOT = Path(".local/cpai-final")
COVERAGE = {
    "comparison": 4,
    "history": 4,
    "fundamentals": 4,
    "disclosure": 4,
    "mixed": 3,
    "point-in-time": 1,
    "reliability": 6,
}


def rounded(number: Decimal) -> Decimal:
    return number.quantize(Decimal("0.0001"), rounding=ROUND_HALF_EVEN)


def main():
    data = (ROOT / "preview/data.js").read_text().removeprefix("globalThis.CPAI_RESEARCH = ")
    records = json.loads(data)
    assert Counter(r["category"] for r in records.values()) == COVERAGE
    assert len({r["question"].strip().casefold() for r in records.values()}) == 26
    assert len({r["trace"]["run_id"] for r in records.values()}) == 26
    catalog = json.loads((ROOT / "catalog.json").read_bytes())
    assert len(catalog["companies"]) == 20 and len(catalog["filings"]) == 241
    assert sum(f["form"].endswith("/A") for f in catalog["filings"]) == 1
    assert sum(len(f.get("facts", {})) for f in catalog["filings"]) == 1440
    counts: Counter[str] = Counter()
    lines = [
        "# cpai recorded research",
        "",
        "Conclusions are copied from the saved executions.",
        "",
    ]
    for key, record in records.items():
        content = (ROOT / "recordings" / f"{key}.json").read_bytes()
        receipt = json.loads(content)
        assert digest(content) == record["receipt_digest"]
        assert receipt["trace"]["run_id"] == record["trace"]["run_id"]
        assert receipt["trace"]["snapshot"] == catalog["snapshot"]
        answer = receipt["response"]["answer"]
        if record["category"] != "reliability":
            assert record["status"] == "answered" and answer["coverage"]
            assert all(c["covered"] for c in answer["coverage"])
            assert record["highlights"] and all(f["evidence"] for f in record["highlights"])
        points = {}
        for point in receipt["response"].get("financial", []):
            if point["value"] is None:
                continue
            points[point["id"]] = point
            selections = [op["selection"] for op in point["operands"]]
            assert all(s["evidence"] and s["status"] == "selected" for s in selections)
            for s in selections:
                for fact in s["observations"]:
                    assert fact["currency"] == "USD"
                    if fact["period"] is not None:
                        assert fact["period"] == point["period"]
                if s["availability"] == "acceptance_approximation":
                    assert s["filing"]["filed_on"] < s["effective_cutoff"]
                else:
                    assert s["artifact"]["acquired_at"][:10] <= s["effective_cutoff"]
            values = [Decimal(s["value"]) for s in selections]
            with localcontext() as context:
                context.prec = 50
                calculated = rounded(values[0] / values[1] * 100) if point["formula"] else values[0]
            assert calculated == Decimal(point["value"])
            counts["financial_points"] += 1
        for calc in record["calculations"]:
            if calc["value"] is None:
                continue
            first, second = (Decimal(points[id]["value"]) for id in calc["inputs"])
            with localcontext() as context:
                context.prec = 50
                change = second - first
                expected = rounded(change / first * 100) if calc["unit"] == "percent" else change
            assert expected == Decimal(calc["value"])
            counts["calculations"] += 1
        for finding in answer["findings"]:
            assert set(finding["evidence_ids"]) <= record["evidence"].keys()
            if finding["citation"]:
                counts["disclosure_findings"] += 1
        lines.extend(
            [
                f"## {record['question']}",
                "",
                record["category"].replace("-", " ").title()
                + " · "
                + record["status"].replace("_", " "),
                "",
                record["conclusion"] or (record["reason"] or "").replace("_", " "),
                "",
                f"Run `{record['trace']['run_id']}` · [Recorded result](preview/index.html#{key})",
                "",
            ]
        )
        for gap in filter(lambda coverage: not coverage["covered"], record["coverage"]):
            label = gap["obligation"]["period"] or {}
            lines.extend(
                [f"Coverage gap · {label.get('fp', '')} {gap['gap'].replace('_', ' ')}", ""]
            )
    (ROOT / "RECORDED_RESEARCH.md").write_text("\n".join(lines))
    (ROOT / "recording-review.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(dict(counts))


if __name__ == "__main__":
    main()
