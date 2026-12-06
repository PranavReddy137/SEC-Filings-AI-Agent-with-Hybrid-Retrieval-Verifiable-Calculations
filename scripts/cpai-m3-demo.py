"""Run the owner-approved real CLI pilot and one consolidated regression checkpoint."""

import json
import os
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

from cpai.agent.generation import INPUT_CAP, OUTPUT_CAP, PRICE, REVISION_ID, SCOPE_DIGEST
from cpai.budget import Approval, Tokens
from cpai.retrieval.postgres import active
from cpai.sec.acquire import Cache
from cpai.sec.corpus import SecStore

QUESTIONS = (
    ("calculation", "Calculate Apple's operating margin for FY2024", "2026-11-30"),
    ("comparison", "Compare Apple and Microsoft operating margins for FY2024", "2026-11-30"),
    (
        "disclosure",
        "What cybersecurity risks did Microsoft disclose in its FY2025 annual report?",
        "2026-11-30",
    ),
    (
        "mixed",
        "Show Apple FY2025 revenue and summarize its supply chain risks",
        "2026-11-30",
    ),
    (
        "unanswerable",
        "What cybersecurity risks did Microsoft disclose in its FY2025 annual report?",
        "2025-01-01",
    ),
)


def main(run_id, *, replay=False):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,31}", run_id):
        raise SystemExit("Invalid cpai run ID")
    os.umask(0o077)
    root = Path(".local/cpai-m3") / run_id
    root.mkdir(mode=0o700)
    seconds = int(time.time())
    scope = f"cpai-m3-{run_id}"
    request_cap = 2 if replay else 4
    grant = Approval(
        scope_id=scope,
        approval_ref="cpai-m3-local-pilot",
        status="approved",
        provider="llama-cpp",
        revision=REVISION_ID,
        task="generate",
        scope_digest=SCOPE_DIGEST,
        price_id=PRICE.price_id,
        effective_at=seconds,
        expires_at=seconds + (95 if replay else 265),
        max_per_call=Tokens(input=INPUT_CAP, output=OUTPUT_CAP, reasoning=0),
        max_total=Tokens(
            input=request_cap * INPUT_CAP, output=request_cap * OUTPUT_CAP, reasoning=0
        ),
        max_requests=request_cap,
        max_retries=0,
        max_concurrent=1,
        wall_seconds=30,
        batch_limit=0,
    )
    if not replay:
        subprocess.run(["sh", "scripts/test-cpai-db.sh", "all"], check=True, timeout=105)
    approval = Path(".local/approvals") / f"{scope}.json"
    with approval.open("x") as file:
        file.write(f"[{grant.model_dump_json()}]\n")
    baseline = (SecStore(Cache()).active().id, active())
    rows = []
    for name, question, cutoff in QUESTIONS[2:4] if replay else QUESTIONS:
        run = subprocess.run(
            [
                sys.executable,
                "-m",
                "cpai.cli",
                "research",
                "--mode",
                "local",
                "--retrieval",
                "scoped-fixed",
                "--local-scope",
                scope,
                "--text",
                question,
                "--as-of",
                cutoff,
                "--save-trace",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=35,
            check=False,
        )
        result = json.loads(run.stdout)
        (root / f"{name}.json").write_bytes(run.stdout)
        rows.append(
            {
                "case": name,
                "exit_code": run.returncode,
                "status": result["status"],
                "reason": result.get("reason"),
                "trace": result.get("trace", {}),
                "claims": len(result.get("narrative_claims", [])),
                "financial": [
                    [point["ticker"], point["value"], point["unit"]]
                    for point in result.get("financial", [])
                ],
            }
        )
    if baseline != (SecStore(Cache()).active().id, active()):
        raise RuntimeError("active corpus or retrieval changed during the pilot")
    report = {
        "cases": rows,
        "cash_usd": 0,
        "max_child_rss_bytes_macos": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        "active_snapshot": baseline[0],
        "active_generation": baseline[1].id,
    }
    (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    for row in rows:
        print(json.dumps({k: v for k, v in row.items() if k != "trace"}))
    expected = ["answered"] * 2 if replay else ["answered"] * 4 + ["abstained"]
    if [row["status"] for row in rows] != expected:
        raise RuntimeError("one or more pilot cases did not meet the planned outcome")


if __name__ == "__main__":
    if not (len(sys.argv) == 2 or sys.argv[2:] == ["--replay"]):
        raise SystemExit("Usage: cpai-m3-demo.py run-id [--replay]")
    try:
        main(sys.argv[1], replay=sys.argv[2:] == ["--replay"])
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        raise SystemExit("cpai M3 pilot did not pass. See the local case receipts.") from None
