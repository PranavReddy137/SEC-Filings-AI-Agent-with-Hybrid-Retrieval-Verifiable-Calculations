"""Activate the final offline snapshot after recorded offline and PostgreSQL gates agree."""

import json
import subprocess
from collections import Counter
from pathlib import Path

from audits.m1.checkpoint import BASELINE, ROOT, emit
from audits.m1.verify import load
from cpai.data.models import DataError


def read(filename):
    return json.loads((ROOT / filename).read_text())


def accept():
    subprocess.run(["shasum", "-a", "256", "-c", "scripts/context.sha256"], check=True)
    store, snapshot = load(20)
    if store.active().id not in {BASELINE, snapshot.id}:
        raise DataError("m1_unexpected_local_serving_snapshot")
    if (
        Path(".local/cpai-pg/cluster/postmaster.pid").exists()
        or Path(".local/cpai-db/.s.PGSQL.5432").exists()
    ):
        raise DataError("m1_database_cleanup_pending")
    if not read("postgres-session.json")["server_stopped"]:
        raise DataError("m1_database_cleanup_pending")
    expected = []
    for count, minimum in ((5, 36), (10, 20), (20, 40)):
        batch = read(f"expected-{count}.json")
        per_issuer = Counter(c["ticker"] for c in batch)
        if len(batch) < minimum or len(per_issuer) != (
            3 if count == 5 else 5 if count == 10 else 10
        ):
            raise DataError("m1_independent_check_count")
        if min(per_issuer.values()) < (12 if count == 5 else 4):
            raise DataError("m1_independent_issuer_check_count")
        expected.extend(batch)
        _, candidate = load(count)
        database = read(f"postgres-{count}.json")
        if (
            candidate.id != database["snapshot"]
            or database["results"] != {"pass": 2 * len(expected)}
            or not all(row["passed"] for row in database["typed_controls"])
        ):
            raise DataError("m1_database_acceptance_mismatch")
    if read("profile-20.json")["snapshot"] != snapshot.id:
        raise DataError("m1_profile_snapshot_mismatch")
    if read("postgres-pilot-checks.json") != json.loads(Path("audits/m1d/final.json").read_text()):
        raise DataError("m1_pilot_acceptance_mismatch")
    report = {
        "snapshot": snapshot.id,
        "original_filings": sum(f.form in ("10-K", "10-Q") for f in snapshot.acquisition.filings),
        "amendments": sum(f.form.endswith("/A") for f in snapshot.acquisition.filings),
        "independent_observations": 24 + len(expected),
        "live_vintage_checks": 48 + 2 * len(expected),
        "issuer_source_checks": dict(Counter(c["ticker"] for c in expected)),
    }
    store.activate(snapshot)
    if store.active().id != snapshot.id:
        raise DataError("m1_local_activation_failed")
    emit(ROOT / "acceptance.json", report)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    accept()
