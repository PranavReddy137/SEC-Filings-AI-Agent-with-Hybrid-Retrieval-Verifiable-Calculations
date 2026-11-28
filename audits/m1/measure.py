"""Profile a pinned M1 candidate using the existing document-structure estimator."""

import argparse
import json
import resource
import subprocess
import time
from pathlib import Path

from audits.m1.checkpoint import ROOT, emit
from audits.m1.verify import load
from audits.m1d.profile import profile


def disk_kib(path):
    usage = subprocess.check_output(["du", "-sk", str(path)], timeout=20, text=True)
    return int(usage.split()[0])


def run(count):
    store, snapshot = load(count)
    started = time.monotonic()
    result = profile(store, snapshot)
    report = {
        "snapshot": snapshot.id,
        "total_blocks": result["total_blocks"],
        "regex_tokens": result["total_tokens"],
        "sections": result["structure"]["with_item"],
        "tables": result["structure"]["tables"],
        "table_rows": result["structure"]["rows"],
        "chunk_estimate": result["chunk_estimate"],
        "profile_seconds": round(time.monotonic() - started, 3),
        "profile_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "allocated_cache_kib": disk_kib(store.cache.root),
        "allocated_database_cluster_kib": disk_kib(Path(".local/cpai-pg/cluster")),
    }
    emit(ROOT / f"profile-{count}.json", result)
    emit(ROOT / f"resources-{count}.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=int, choices=(5, 10, 20), required=True)
    args = parser.parse_args()
    run(args.checkpoint)
