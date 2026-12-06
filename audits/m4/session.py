"""Start and always stop the project database for an explicitly approved M4 window."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from cpai.agent.generation import INPUT_CAP, OUTPUT_CAP, PRICE, REVISION_ID, SCOPE_DIGEST
from cpai.budget import Approval, Tokens
from cpai.data.models import digest
from cpai.data.store import safe_path

from .prepare import DEV, ROOT

DEADLINE = 12 * 60
DISK_CAP = 512 * 1024**2
REQUEST_CAP = 16
PID = Path(".local/cpai-pg/cluster/postmaster.pid")
SOCKET = Path(".local/cpai-db/.s.PGSQL.5432")
POSTGRES = ["sh", "scripts/cpai-postgres.sh"]


def disk_bytes():
    output = subprocess.check_output(["du", "-sk", ".local"], timeout=10)
    return int(output.split()[0]) * 1024


def interrupt(_signal, _frame):
    raise InterruptedError("cpai M4 session interrupted")


def session(phase, dataset_path=DEV, *, request_cap=REQUEST_CAP, approved_until=None):
    if PID.exists() or SOCKET.exists() or not Path(".local/cpai-pg/provisioned").is_file():
        raise RuntimeError("expected the preexisting project cluster to be stopped")
    os.umask(0o077)
    out = safe_path(ROOT / phase)
    if not dataset_path.is_file():
        raise ValueError("missing prepared dataset")
    out.mkdir(mode=0o700)
    scope = "cpai-m4-" + phase
    start = time.monotonic()
    baseline = disk_bytes()
    now = int(time.time())
    budget = Approval(
        scope_id=scope,
        approval_ref="cpai-m4-owner-bounded-" + phase,
        status="approved",
        provider="llama-cpp",
        revision=REVISION_ID,
        task="generate",
        scope_digest=SCOPE_DIGEST,
        price_id=PRICE.price_id,
        effective_at=now,
        expires_at=min(now + DEADLINE - 30, approved_until or now + DEADLINE),
        max_per_call=Tokens(input=INPUT_CAP, output=OUTPUT_CAP, reasoning=0),
        max_total=Tokens(
            input=INPUT_CAP * request_cap, output=OUTPUT_CAP * request_cap, reasoning=0
        ),
        max_requests=request_cap,
        max_retries=0,
        max_concurrent=1,
        wall_seconds=30,
        batch_limit=0,
    )
    approval = safe_path(Path(".local/approvals") / (scope + ".json"))
    with approval.open("x") as file:
        file.write(f"[{budget.model_dump_json()}]\n")
    worker = None
    code = 1
    try:
        subprocess.run([*POSTGRES, "start"], check=True, timeout=30)
        environment = {
            **os.environ,
            "UV_OFFLINE": "true",
            "UV_PYTHON_DOWNLOADS": "never",
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HUB_OFFLINE": "1",
            "LANGSMITH_TRACING": "false",
            "LANGCHAIN_TRACING_V2": "false",
        }
        with (out / "cpai-session.log").open("x") as log:
            worker = subprocess.Popen(
                [sys.executable, "-m", "audits.m4.session", "_worker", phase, str(dataset_path)],
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            while True:
                try:
                    code = worker.wait(timeout=4)
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic() - start >= DEADLINE - 35:
                        raise TimeoutError("cpai M4 session wall-clock cap") from None
                    if disk_bytes() - baseline >= DISK_CAP:
                        raise RuntimeError("cpai M4 session allocation cap") from None
    finally:
        if worker is not None and worker.poll() is None:
            os.killpg(worker.pid, signal.SIGKILL)
            worker.wait()
        if PID.exists():
            subprocess.run([*POSTGRES, "stop"], check=True, timeout=25)
        stopped = not PID.exists() and not SOCKET.exists()
        receipt = {
            "phase": phase,
            "exit_code": code,
            "stopped": stopped,
            "cost_usd": 0,
            "seconds": time.monotonic() - start,
            "incremental_disk_bytes": disk_bytes() - baseline,
            "disk_cap_bytes": DISK_CAP,
            "wall_cap_seconds": DEADLINE,
            "request_cap": request_cap,
        }
        (out / "cpai-session.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt), flush=True)
        if not stopped:
            raise RuntimeError("cpai cluster did not stop")
    return code


def main():
    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    args = sys.argv[1:]
    if len(args) == 3 and args[0] == "_worker":
        from .run import measure

        _, phase, filename = args
        if not SOCKET.is_socket():
            raise RuntimeError("missing private PostgreSQL socket")
        if phase == "final":
            subprocess.run(["sh", "scripts/test-cpai-db.sh", "all"], check=True, timeout=180)
        if phase == "heldout":
            from .freeze import SEALED, load

            if digest(Path(filename).read_bytes()) != load(SEALED)["heldout_sha256"]:
                raise ValueError("held-out input changed after preflight")
        elif phase not in ("baseline", "final"):
            raise ValueError("invalid worker phase")
        measure(ROOT / phase, Path(filename), "cpai-m4-" + phase, comparisons=phase != "heldout")
        return 0
    if len(args) == 1 and args[0] in ("baseline", "final"):
        return session(args[0])
    if len(args) == 3 and args[0] == "heldout":
        from .freeze import check_seal, load

        path = safe_path(Path(args[1]))
        approval = load(Path(args[2]))
        requests = approval.get("max_requests")
        expires = approval.get("expires_at")
        if (
            approval.get("decision") != "approved"
            or approval.get("phase") != "heldout"
            or approval.get("dataset_sha256") != digest(path.read_bytes())
            or approval.get("cost_usd") != 0
            or approval.get("wall_seconds") != DEADLINE
            or approval.get("disk_cap_bytes") != DISK_CAP
            or type(expires) is not int
            or expires < int(time.time()) + DEADLINE
            or type(requests) is not int
            or not 1 <= requests <= 100
        ):
            raise ValueError("fresh bounded owner approval is required")
        check_seal(path)
        return session("heldout", path, request_cap=requests, approved_until=expires)
    raise SystemExit("Use an explicitly approved baseline, final or sealed held-out M4 window")


if __name__ == "__main__":
    sys.exit(main())
