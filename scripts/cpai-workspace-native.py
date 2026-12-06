"""Bounded real-corpus API verification. Run only with a current owner approval."""

import json
import os
import signal
import subprocess
from pathlib import Path
from time import monotonic

from fastapi.testclient import TestClient

from cpai.api import create_app
from cpai.retrieval import postgres
from cpai.sec.acquire import Cache
from cpai.sec.corpus import SecStore

ROOT = Path(".local/cpai-final")
STATE = Path(".local/cpai-pg")
PID = STATE / "cluster/postmaster.pid"
SOCKET = Path(".local/cpai-db/.s.PGSQL.5432")
POSTGRES = ["sh", "scripts/cpai-postgres.sh"]
BASE = "http://127.0.0.1:8000"
PIN = "38c65082c0e50a30a8a631902b8157b7c2d54e6e856729aa77a0c723688f7680"
CORPUS = "c672d5276428e63a7fb0b3189a414773f42ebd00ff246fd217b3681e6e636150"
QUESTIONS = (
    ("financial", "Compare Apple and Microsoft FY2024 revenue and net income", "answered"),
    (
        "disclosure",
        "What cybersecurity risks did Microsoft disclose in its FY2025 annual report?",
        "answered",
    ),
    ("clarification", "What was Apple's revenue?", "clarification_required"),
    (
        "partial",
        "Show Costco FY2024 Q3 standalone operating cash flow and the 36-week operating cash flow",
        "partial",
    ),
)


def interrupt(*_):
    raise TimeoutError("Native verification stopped")


def main():
    if PID.exists() or SOCKET.exists() or not (STATE / "provisioned").is_file():
        raise RuntimeError("Expected the provisioned and stopped workspace server")
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGALRM):
        signal.signal(sig, interrupt)
    start = monotonic()
    results = []
    signal.alarm(185)
    try:
        subprocess.run([*POSTGRES, "start"], timeout=25, check=True)
        if postgres.active().id != PIN or SecStore(Cache()).active().id != CORPUS:
            raise RuntimeError("Unexpected pinned data identity")
        with TestClient(create_app(), base_url=BASE) as client:
            assert client.get("/workspace/").status_code == 200
            for name, question, expected in QUESTIONS:
                response = client.post(
                    "/v1/workspace/research",
                    headers={"Origin": BASE},
                    json={"question": question, "as_of": "2026-11-30"},
                )
                payload = response.json()
                assert response.status_code == 200 and payload["status"] == expected, name
                assert payload["trace"]["generation_attempts"] == 0, name
                results.append(
                    {
                        "case": name,
                        "status": payload["status"],
                        "ms": payload["trace"]["elapsed_ms"],
                        "run_id": payload["trace"]["run_id"],
                    }
                )
        assert postgres.active().id == PIN and SecStore(Cache()).active().id == CORPUS
    finally:
        signal.alarm(0)
        if PID.exists():
            subprocess.run([*POSTGRES, "stop"], timeout=25, check=True)
        stopped = not PID.exists() and not SOCKET.exists()
        (ROOT / "native-receipt.json").write_text(
            json.dumps(
                {
                    "seconds": round(monotonic() - start, 3),
                    "stopped": stopped,
                    "cost_usd": 0,
                    "cases": results,
                },
                indent=2,
            )
            + "\n"
        )
        assert stopped


if __name__ == "__main__":
    os.umask(0o077)
    main()
