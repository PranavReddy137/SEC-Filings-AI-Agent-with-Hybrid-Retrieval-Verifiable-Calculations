"""Bound and clean up an owner-approved M2 PostgreSQL window."""

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

LOCAL = Path(".local")
ROOT = LOCAL / "cpai-m2"
CLUSTER = LOCAL / "cpai-pg/cluster"
SOCKET = LOCAL / "cpai-db/.s.PGSQL.5432"
LAUNCH = ["sh", "scripts/cpai-postgres.sh"]
DEADLINE = 20 * 60
DISK_CAP = 5 * 1024**3


def disk_bytes() -> int:
    output = subprocess.check_output(["du", "-sk", str(LOCAL)], timeout=8, text=True)
    return int(output.split()[0]) * 1024


def interrupted(_signal: int, _frame: object) -> None:
    raise InterruptedError("cpai PostgreSQL session interrupted")


def compare(run_id: str) -> None:
    subprocess.run(["make", "test-db"], check=True, timeout=120)
    split = os.environ.get("CPAI_M2_COMPARE_SPLIT", "dev")
    worker = [sys.executable, "-m", "audits.m2.benchmark", "--split", split, "--run-id", run_id]
    if not (ROOT / "reranker/cpai-assets.json").is_file():
        worker.append("--skip-reranker")
    subprocess.run(worker, check=True)
    subprocess.run([sys.executable, "-m", "audits.m2.table_probes", "--query"], check=True)


def session(phase: str, run_id: str | None = None) -> int:
    deadline = 5 * 60 if phase in ("scoped", "m3") else DEADLINE
    disk_cap = 512 * 1024**2 if phase in ("scoped", "m3") else DISK_CAP
    if phase == "m3-replay":
        deadline = 120
        disk_cap = 128 * 1024**2
    if SOCKET.exists() or (CLUSTER / "postmaster.pid").exists():
        raise RuntimeError("expected the project PostgreSQL server to be stopped")
    if not (LOCAL / "cpai-pg/provisioned").is_file():
        raise RuntimeError("expected the preexisting project cluster")
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    approvals = LOCAL / "approvals"
    approvals.mkdir(mode=0o700, exist_ok=True)
    label = f"{phase}-{run_id}" if run_id else phase
    ledger_path = approvals / f"cpai-m2-db-{label}.jsonl"
    with ledger_path.open("x") as ledger:
        ledger.write(
            json.dumps(
                {
                    "scope": phase,
                    "seconds_cap": deadline,
                    "incremental_disk_cap": disk_cap,
                    "cost_usd": 0,
                    "status": "started",
                }
            )
            + "\n"
        )
        ledger.flush()
        started = time.monotonic()
        baseline = disk_bytes()
        exit_code = 1
        worker = None
        try:
            subprocess.run([*LAUNCH, "start"], check=True, timeout=30)
            if phase in ("fixtures", "fixtures-retry"):
                worker_args = ["make", "test-db"]
            elif phase == "compare":
                os.environ["PYTHONPATH"] = str((ROOT / "site-packages").absolute())
                worker_args = [sys.executable, __file__, "_compare-worker", run_id or "compare"]
            elif phase in ("recovery", "scoped"):
                os.environ["PYTHONPATH"] = str((ROOT / "site-packages").absolute())
                os.environ["TOKENIZERS_PARALLELISM"] = "false"
                worker_args = [sys.executable, "-m", f"audits.m2.{phase}", run_id]
            elif phase in ("m3", "m3-replay"):
                os.environ["PYTHONPATH"] = str((ROOT / "site-packages").absolute())
                os.environ["TOKENIZERS_PARALLELISM"] = "false"
                worker_args = [sys.executable, "scripts/cpai-m3-demo.py", run_id]
                if phase == "m3-replay":
                    worker_args.append("--replay")
            else:
                worker_args = [sys.executable, "scripts/cpai-m2-accept.py"]
                os.environ["PYTHONPATH"] = str((ROOT / "site-packages").absolute())
            with (ROOT / f"db-{label}.log").open("w") as log:
                worker = subprocess.Popen(
                    worker_args, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )
                while True:
                    try:
                        exit_code = worker.wait(timeout=4)
                        break
                    except subprocess.TimeoutExpired:
                        if time.monotonic() - started >= deadline - 35:
                            raise RuntimeError("cpai PostgreSQL session deadline") from None
                        if disk_bytes() - baseline >= disk_cap:
                            raise RuntimeError("cpai PostgreSQL session disk limit") from None
            if exit_code:
                print(f"cpai PostgreSQL {phase} worker exited {exit_code}. See its local log.")
        finally:
            if worker is not None and worker.poll() is None:
                os.killpg(worker.pid, signal.SIGKILL)
                worker.wait()
            if (CLUSTER / "postmaster.pid").exists():
                subprocess.run([*LAUNCH, "stop"], check=True, timeout=25)
            stopped = not SOCKET.exists() and not (CLUSTER / "postmaster.pid").exists()
            if not stopped:
                raise RuntimeError("cpai PostgreSQL cleanup could not be confirmed")
            growth = disk_bytes() - baseline
            report = {
                "phase": phase,
                "exit_code": exit_code,
                "server_stopped": stopped,
                "incremental_disk_bytes": growth,
                "seconds": time.monotonic() - started,
            }
            summary = json.dumps(report, sort_keys=True)
            ledger.write(summary + "\n")
            (ROOT / f"db-{label}-session.json").write_text(summary + "\n")
            print(summary)
        return exit_code


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "_compare-worker":
        compare(sys.argv[2])
        sys.exit(0)
    if (
        not 2 <= len(sys.argv) <= 3
        or sys.argv[1]
        not in (
            "fixtures",
            "fixtures-retry",
            "accept",
            "compare",
            "recovery",
            "scoped",
            "m3",
            "m3-replay",
        )
        or sys.argv[1] in ("recovery", "scoped", "m3", "m3-replay")
        and len(sys.argv) != 3
        or len(sys.argv) == 3
        and not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,31}", sys.argv[2])
    ):
        raise SystemExit(
            "Usage: sh scripts/cpai-m2-db.sh "
            "fixtures|fixtures-retry|accept|compare|recovery|scoped|m3|m3-replay [run-id]"
        )
    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    sys.exit(session(*sys.argv[1:]))
