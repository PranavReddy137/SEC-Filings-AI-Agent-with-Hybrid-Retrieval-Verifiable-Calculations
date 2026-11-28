"""Run the bounded, project-local M1 PostgreSQL validation on the existing socket."""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audits.m1.checkpoint import BASELINE, ROOT, emit  # noqa: E402
from audits.m1.controls import run as controls  # noqa: E402
from audits.m1.verify import compare, load  # noqa: E402
from audits.m1d.verify import verify as baseline_checks  # noqa: E402
from cpai.data.models import DataError  # noqa: E402
from cpai.data.postgres import _run  # noqa: E402
from cpai.sec.postgres import activate, active, document_sql, registration_sql, stage  # noqa: E402

LAUNCH = ["sh", "scripts/cpai-postgres.sh"]
CLUSTER = Path(".local/cpai-pg/cluster")
SOCKET = Path(".local/cpai-db/.s.PGSQL.5432")
DEADLINE = 900
DISK_CAP = 8 * 1024**3


def disk_bytes(path):
    output = subprocess.check_output(["du", "-sk", str(path)], timeout=8, text=True)
    return int(output.split()[0]) * 1024


def live_gate():
    with (ROOT / "test-db.log").open("w") as log:
        subprocess.run(["make", "test-db"], stdout=log, stderr=subprocess.STDOUT, check=True)
    if active().id != BASELINE:
        raise DataError("m1_database_baseline_changed")
    fixture_before = active("synthetic_sec_fixture").id
    cases = []
    for count in (5, 10, 20):
        start = time.monotonic()
        cases.extend(json.loads((ROOT / f"expected-{count}.json").read_text()))
        store, snapshot = load(count)
        previous = active()
        offline = compare(count, cases)
        if not offline or any(r["status"] != "pass" for r in offline):
            raise DataError("m1_checkpoint_review_failed")
        _run("cpai_ingest", registration_sql(snapshot))
        first = document_sql(store, snapshot, snapshot.documents[0].accession)
        if _run("cpai_ingest", f"BEGIN; {first}") != "t":
            raise DataError("m1_database_rollback_probe_not_fresh")
        if active().id != previous.id:
            raise DataError("m1_database_staging_visible")
        if _run("cpai_ingest", first) != "t":
            raise DataError("m1_database_uncommitted_insert_survived")
        try:
            activate(snapshot)
        except DataError as exc:
            if str(exc) != "database_command_failed":
                raise
        else:
            raise DataError("m1_database_accepted_incomplete_snapshot")
        staged = stage(store, snapshot)
        if staged != len(snapshot.documents) - 1 or active().id != previous.id:
            raise DataError("m1_database_resume_mismatch")
        if stage(store, snapshot) != 0:
            raise DataError("m1_database_snapshot_not_idempotent")

        try:
            activate(snapshot)
            if active().id != snapshot.id or active("synthetic_sec_fixture").id != fixture_before:
                raise DataError("m1_database_slot_mismatch")
            live_counts = _run(
                "cpai_query",
                "SELECT (SELECT count(*) FROM cpai.active_sec_document "
                "WHERE source_kind='sec_edgar'), "
                "(SELECT count(*) FROM cpai.active_sec_fact WHERE source_kind='sec_edgar');",
            )
            if (
                live_counts
                != f"{len(snapshot.documents)}|{sum(d.facts for d in snapshot.documents)}"
            ):
                raise DataError("m1_database_fact_inventory")
            results = compare(count, cases, postgres=True)
            if results != offline:
                raise DataError("m1_database_parity_mismatch")
            gaps = controls(count, postgres=True)
            if not all(gap["passed"] for gap in gaps):
                raise DataError("m1_database_typed_gap_mismatch")
            if count == 20:
                pilot = baseline_checks(True, store, snapshot)
                preserved = json.loads(Path("audits/m1d/final.json").read_text())
                if pilot != preserved:
                    raise DataError("m1_database_pilot_parity_mismatch")
                emit(ROOT / "postgres-pilot-checks.json", pilot)
            emit(ROOT / f"postgres-checks-{count}.json", results)
            emit(
                ROOT / f"postgres-{count}.json",
                {
                    "snapshot": snapshot.id,
                    "documents_and_facts": live_counts,
                    "recovered_documents": staged,
                    "idempotent_documents": 0,
                    "results": dict(Counter(r["status"] for r in results)),
                    "typed_controls": gaps,
                    "subtotal_seconds": round(time.monotonic() - start, 3),
                    "database_bytes": int(
                        _run("cpai_migrator", "SELECT pg_database_size(current_database());")
                    ),
                },
            )
        except BaseException:
            activate(previous)
            raise


def session():
    if (CLUSTER / "postmaster.pid").exists() or SOCKET.exists():
        raise DataError("m1_database_already_running")
    # Load all frozen reports before opening the native session.
    for count in (5, 10, 20):
        load(count)
        (ROOT / f"expected-{count}.json").stat()
    disk_before = disk_bytes(Path(".local"))
    if shutil.disk_usage(".local").free < DISK_CAP:
        raise DataError("m1_insufficient_database_disk")
    started = time.monotonic()
    proc = None
    try:
        subprocess.run([*LAUNCH, "start"], timeout=25, check=True)
        proc = subprocess.Popen([sys.executable, __file__, "--worker"], start_new_session=True)
        while True:
            try:
                code = proc.wait(timeout=4)
                if code:
                    raise SystemExit(code)
                break
            except subprocess.TimeoutExpired:
                if time.monotonic() - started >= DEADLINE - 35:
                    raise DataError("m1_database_deadline") from None
                if disk_bytes(Path(".local")) - disk_before >= DISK_CAP:
                    raise DataError("m1_database_disk_cap") from None
    finally:
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        if (CLUSTER / "postmaster.pid").exists():
            subprocess.run([*LAUNCH, "stop"], timeout=25, check=True)
    if SOCKET.exists() or (CLUSTER / "postmaster.pid").exists():
        raise DataError("m1_database_cleanup_failed")
    emit(
        ROOT / "postgres-session.json",
        {
            "seconds": round(time.monotonic() - started, 3),
            "incremental_disk_bytes": disk_bytes(Path(".local")) - disk_before,
            "server_stopped": True,
        },
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        live_gate()
    elif not sys.argv[1:]:
        session()
    else:
        raise SystemExit("unexpected arguments")
