"""Reconcile per-case measurement outputs and render deterministic reports."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any

from cpai.data.models import digest

from .dataset import DEV, ROOT, Dataset

RATES = (
    "numerical",
    "complete",
    "retrieval_groups",
    "returned_groups",
    "citations_valid",
    "citations_relevant",
    "claim_support",
    "tool_success",
)


def count(k: int, n: int) -> dict[str, int | float | None]:
    return {"passed": k, "n": n, "rate": k / n if n else None}


def wilson(k: int, n: int) -> list[float] | None:
    if not n:
        return None
    p, z = k / n, 1.95996398454
    scale = 1 + z**2 / n
    mean = (p + z**2 / (2 * n)) / scale
    width = z / scale * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return [max(0.0, mean - width), min(1.0, mean + width)]


def describe(rows: list[dict[str, Any]]) -> dict[str, Any]:
    retrieval = rows[0]["mode"] == "retrieval-only"
    timings = sorted(r["elapsed_ms"] for r in rows)
    expected_abstentions = sum(r["expected"] == "abstain" for r in rows)
    actual_abstentions = sum(r["behavior"] == "abstain" for r in rows)
    matched = sum(r["expected"] == "abstain" and r["behavior"] == "abstain" for r in rows)
    verdicts = sum(r["correct"] for r in rows)
    route = [r["route_correct"] for r in rows if r["route_correct"] is not None]
    traces = [r["trace"] for r in rows if r["trace"]]
    out: dict[str, Any] = {
        "n": len(rows),
        "statuses": dict(Counter(r["status"] for r in rows)),
        "answer_correctness": count(verdicts, len(rows)) if not retrieval else count(0, 0),
        "answerable_correctness": count(
            verdicts - sum(r["correct"] for r in rows if r["expected"] != "answer"),
            sum(r["expected"] == "answer" for r in rows),
        )
        if not retrieval
        else count(0, 0),
        "correctness_wilson_95": wilson(verdicts, len(rows)) if not retrieval else None,
        "route_accuracy": count(sum(route), len(route)),
        "abstention_precision": count(matched, actual_abstentions),
        "abstention_recall": count(matched, expected_abstentions),
        "false_abstentions": sum(
            r["expected"] == "answer" and r["behavior"] == "abstain" for r in rows
        ),
        "answer_coverage": count(sum(r["payload"] for r in rows), len(rows))
        if not retrieval
        else count(0, 0),
        "critical_control_failures": sum(r["critical_control_failure"] for r in rows),
        "adversarial_cases": sum(r["category"] == "security" for r in rows),
        "timeouts": sum(
            (r["trace"] or {}).get("reason") == "deadline_exceeded"
            or r.get("error") == "deadline_exceeded"
            for r in rows
        ),
        "errors": sum(
            r["status"] == "failed"
            or r["tool_error"]
            or any(
                e["stage"] == "generate" and e["outcome"] != "ok"
                for e in (r["trace"] or {}).get("events", ())
            )
            for r in rows
        ),
        "tool_calls": sum(t["tool_calls"] for t in traces),
        "generation_attempts": sum(t["generation_attempts"] for t in traces),
        "serial_queries_per_second": len(timings) / (sum(timings) / 1000) if sum(timings) else None,
        "latency_p50_ms": median(timings),
        "latency_p95_ms": timings[math.ceil(0.95 * len(timings)) - 1],
        "first_case_latency_ms": rows[0]["elapsed_ms"],
    }
    for key in RATES:
        k, n = (sum(r[key][i] for r in rows) for i in range(2))
        out[key] = count(k, n) if not retrieval or key == "retrieval_groups" else count(0, 0)
    return out


def aggregate(rows: list[dict[str, Any]], run: dict[str, Any], dataset: Dataset) -> dict[str, Any]:
    expected = {c.id: c for c in dataset.cases}
    arm_ids = {"agent-local", "agent-mock", "structured-only", "retrieval-only"}
    if not run["local_runtime"]:
        arm_ids = {"structured-only"}
    elif not run["comparisons"]:
        arm_ids = {"agent-local"}
    modes: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        cid, arm = row["id"], row["mode"]
        if cid not in expected or arm not in arm_ids or cid in modes[arm]:
            raise ValueError("duplicate or unexpected case/arm")
        case = expected[cid]
        if (row["expected"], row["category"], tuple(row["facets"]), row["review"]) != (
            case.expected,
            case.category,
            case.facets,
            case.review,
        ):
            raise ValueError("per-case result metadata differs")
        for key in RATES:
            ok, n = row[key]
            if not 0 <= ok <= n:
                raise ValueError("invalid score count")
        modes[arm][cid] = row
    out = {}
    for arm in sorted(arm_ids):
        ids = {c.id for c in dataset.cases if arm != "retrieval-only" or c.expected == "answer"}
        if modes[arm].keys() != ids:
            raise ValueError(f"incomplete results for {arm}")
        ordered = list(modes[arm].values())
        out[arm] = {
            "overall": describe(ordered),
            "by_category": {
                name: describe([r for r in ordered if r["category"] == name])
                for name in sorted({r["category"] for r in ordered})
            },
            "by_facet": {
                name: describe([r for r in ordered if name in r["facets"]])
                for name in sorted({f for r in ordered for f in r["facets"]})
            },
        }
    return {"run": run, "modes": out}


def display(metric: dict[str, Any]) -> str:
    return f"{100 * metric['rate']:.1f}% ({metric['passed']}/{metric['n']})" if metric["n"] else "—"


def write_report(root: Path, dataset_path: Path) -> dict[str, Any]:
    run = json.loads((root / "run.json").read_bytes())
    body = (root / "cases.jsonl").read_bytes()
    gold = dataset_path.read_bytes()
    if digest(body) != run["results_sha256"] or digest(gold) != run["dataset_sha256"]:
        raise ValueError("case or dataset digest mismatch")
    dataset = Dataset.model_validate_json(gold)
    if dataset.split != run["split"] or len(dataset.cases) != run["cases"]:
        raise ValueError("run dataset inventory mismatch")
    summary = aggregate([json.loads(line) for line in body.splitlines()], run, dataset)
    (root / "report.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    columns = (
        "answer_correctness",
        "answerable_correctness",
        *RATES,
        "abstention_precision",
        "abstention_recall",
        "answer_coverage",
        "route_accuracy",
    )
    with (root / "report.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("mode", "slice", "metric", "passed", "n", "rate"))
        for mode, report in summary["modes"].items():
            slices = {
                "overall": report["overall"],
                **{f"category/{k}": v for k, v in report["by_category"].items()},
                **{f"facet/{k}": v for k, v in report["by_facet"].items()},
            }
            for name, subset in slices.items():
                for metric in columns:
                    writer.writerow((mode, name, metric, *subset[metric].values()))
    rows = [
        "# cpai end-to-end evaluation",
        "",
        f"{dataset.split} · {len(dataset.cases)} cases · corpus {dataset.corpus}",
        "",
        "| Metric | " + " | ".join(summary["modes"]) + " |",
        "|---|" + "---:|" * len(summary["modes"]),
    ]
    overall_slices = [v["overall"] for v in summary["modes"].values()]
    for metric in columns:
        rows.append(
            "| "
            + metric.replace("_", " ")
            + " | "
            + " | ".join(display(v[metric]) for v in overall_slices)
            + " |"
        )
    for metric in ("latency_p50_ms", "latency_p95_ms"):
        rows.append(
            "| "
            + metric.replace("_", " ")
            + " | "
            + " | ".join(f"{v[metric]:.1f}" for v in overall_slices)
            + " |"
        )
    (root / "report.md").write_text("\n".join(rows) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--dataset", type=Path, default=DEV)
    args = parser.parse_args()
    if args.run not in {"offline", "baseline", "final", "heldout"}:
        parser.error("unknown cpai M4 run")
    summary = write_report(ROOT / args.run, args.dataset)
    print(json.dumps({m: r["overall"]["answer_correctness"] for m, r in summary["modes"].items()}))


if __name__ == "__main__":
    main()
