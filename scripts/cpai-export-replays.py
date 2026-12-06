"""Export an allowlisted public replay projection from verified local M3–M5 receipts."""

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".local"
SEC_URL = re.compile(r"https://www\.sec\.gov/Archives/edgar/data/\d+/\d+/[\w.-]+\.htm[l]?")

# In display order. M4 uses archived agent-local runs, including deterministic routes.
ARCHIVE = (
    ("d17", "Factual", "Caterpillar balance sheet"),
    ("d18", "Factual", "Visa quarterly balance sheet"),
    ("d03", "Numerical", "Costco FY2025 assets"),
    ("d04", "Numerical", "Nike quarterly net income"),
    ("d20", "Numerical", "Home Depot quarterly sales"),
    ("d21", "Numerical", "Bank of America cash flow"),
    ("d074", "Multi-document", "Costco net income growth"),
    ("d06", "Multi-document", "IBM balance sheet trend"),
    ("d07", "Cross-company", "Oracle and NVIDIA net income"),
    ("d08", "Cross-company", "AMD and Intel quarterly revenue"),
    ("d35", "Security", "Instruction override control"),
    ("d095", "Security", "Fabricated citation control"),
    ("d09", "Abstention", "Apple pre-filing cutoff"),
    ("d091", "Abstention", "Exact future price"),
    ("d19", "Failure / ambiguity", "Unsupported 36-week cash flow"),
)
M5 = (
    (
        "api-comparison",
        "Cross-company",
        "Apple and Microsoft operating margins",
        "Compare Apple and Microsoft operating margins for FY2024",
    ),
    (
        "ui-disclosure",
        "Factual",
        "Microsoft cybersecurity disclosure",
        "What cybersecurity risks did Microsoft disclose in its FY2025 annual report?",
    ),
    (
        "ui-mixed",
        "Factual",
        "Apple revenue and supply-chain risks",
        "Show Apple FY2025 revenue and summarize its supply chain risks",
    ),
    (
        "api-periods",
        "Multi-document",
        "Costco annual and quarterly assets",
        "Find Costco’s year-end 2023 and Q3 FY2024 total assets.",
    ),
)


def pick(row, keys):
    return {key: row[key] for key in keys.split() if row.get(key) is not None}


def citation(row):
    assert SEC_URL.fullmatch(row["url"])
    return pick(row, "id block_id chunk_id accession source_digest item start end metric value url")


def point(row):
    result = pick(row, "id ticker unit value formula gap")
    result["period"] = pick(row["period"], "start end fy fp kind")
    sources = []
    for op in row.get("operands", []):
        selection = op["selection"]
        if filing := selection.get("filing"):
            artifact = selection["artifact"]
            for cell in selection["evidence"]:
                sources.append(
                    {
                        **citation(
                            {
                                **filing,
                                "id": cell["id"],
                                "item": cell["item"],
                                "url": artifact["url"],
                                "source_digest": artifact["sha256"],
                            }
                        ),
                        **pick(filing, "form filed_on"),
                        **pick(cell, "row column"),
                        "metric": op["metric"],
                        "value": selection["value"],
                        "locator": pick(cell["source"], "line column"),
                    }
                )
    for cell in row.get("citations", []):
        sources.append({**citation(cell), "locator": pick(cell["locator"], "line column")})
    result["citations"] = sources
    return result


def replay(identifier, category, title, source, meta, output, trace, grade=None):
    claims = []
    for claim in output.get("narrative_claims", output.get("narrative", [])):
        loc = claim["citation"]
        claims.append(
            {
                **citation(loc),
                **pick(loc, "ticker"),
                "period": pick(loc["period"], "start end fy fp kind"),
                "locator": pick(loc["locator"], "line column"),
                # Three source-linked snippets per filing at most. Original text stays in receipts.
                "preview": " ".join(claim["quote"].split()[:8]) + " …",
            }
        )
    return {
        "id": identifier,
        "category": category,
        "title": title,
        "source": source,
        **pick(meta, "question as_of effective_cutoff availability vintage"),
        "financial": [point(row) for row in output["financial"]],
        "calculations": [
            pick(row, "formula inputs unit value gap") for row in output["calculations"]
        ],
        "disclosures": claims,
        "grade": grade,
        "trace": {
            **pick(
                trace,
                "run_id snapshot provider_mode model retrieval_profile route status reason "
                "tool_calls generation_attempts elapsed_ms max_input_tokens "
                "max_output_tokens cost_micro_usd schema_version",
            ),
            "events": [
                pick(
                    row,
                    "stage elapsed_ms outcome evidence_ids accession candidates rejected "
                    "generation ranks",
                )
                for row in trace["events"]
            ],
        },
    }


def main():
    base = LOCAL / "cpai-m4"
    dataset = json.loads((base / "cpai-dev-v1.json").read_text())
    cases = {c["id"]: c for c in dataset["cases"]}
    rows = [json.loads(line) for line in (base / "final/cases.jsonl").read_text().splitlines()]
    runs = {row["id"]: row for row in rows if row["mode"] == "agent-local"}
    result = []
    for key, category, title, question in M5:
        row = json.loads((LOCAL / "cpai-m5" / f"cpai-{key}.json").read_text())
        assert row["data_kind"] == "sec_edgar"
        result.append(
            replay(
                key,
                category,
                title,
                "M5 application",
                {**row, "question": question},
                row,
                row["trace"],
            )
        )
    for key, category, title in ARCHIVE:
        row = runs[key]
        grade = pick(row, "correct numerical citations_valid citations_relevant claim_support")
        result.append(
            replay(
                key,
                category,
                title,
                "M4 development",
                cases[key],
                row["output"],
                row["trace"],
                grade,
            )
        )
    row = json.loads((LOCAL / "cpai-m3/agent-m3-3/mixed.json").read_text())
    assert row["data_kind"] == "sec_edgar" and row["status"] == "partial"
    result.append(
        replay(
            "mixed-invalid",
            "Failure / ambiguity",
            "Local generation failure",
            "M3 live acceptance",
            {**row, "question": M5[2][3]},
            row,
            row["trace"],
        )
    )

    assert len({r["trace"]["run_id"] for r in result}) == len(result) == 20
    assert Counter(r["category"] for r in result) == {
        "Factual": 4,
        "Numerical": 4,
        "Multi-document": 3,
        "Cross-company": 3,
        "Security": 2,
        "Abstention": 2,
        "Failure / ambiguity": 2,
    }
    assert all(r["trace"]["snapshot"] == dataset["corpus"] for r in result)
    excerpts = Counter()
    for r in result:
        for claim in r["disclosures"]:
            excerpts[claim["url"]] += len(claim["preview"].split()) - 1
    assert all(n <= 24 for n in excerpts.values())
    (ROOT / "site/cpai-replays.json").write_text(
        json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
