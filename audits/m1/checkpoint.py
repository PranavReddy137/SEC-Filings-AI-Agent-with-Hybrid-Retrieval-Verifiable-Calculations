"""Stage and validate a real SEC checkpoint without moving either serving pointer."""

import argparse
import json
import resource
import time
from collections import Counter
from pathlib import Path

from cpai.data.models import DataError
from cpai.sec.acquire import Cache, _replace
from cpai.sec.corpus import SecSnapshot, SecStore, report

ROOT = Path(".local/cpai-m1")
BASELINE = "c9796bf871d3b37973887cc02fd5704824a8a197becca9029006d582e4ef8659"


def emit(path, value):
    _replace(path, (json.dumps(value, sort_keys=True, indent=2) + "\n").encode())


def validate(store, snapshot, reused):
    baseline = SecSnapshot.model_validate_json(store._read("snapshots", BASELINE))
    docs = {d.accession: d for d in snapshot.documents}
    if any(docs.get(d.accession) != d for d in baseline.documents):
        raise DataError("m1_pilot_document_changed")
    receipts = set(snapshot.acquisition.artifacts)
    if not set(baseline.acquisition.artifacts) <= receipts:
        raise DataError("m1_pilot_receipt_changed")
    coverage = Counter()
    seen_facts = set()

    def validate_document(doc):
        blocks = {b.id for b in doc.blocks}
        if len(blocks) != len(doc.blocks):
            raise DataError("m1_duplicate_block")
        for fact in doc.facts:
            if fact.id in seen_facts:
                raise DataError("m1_duplicate_fact")
            seen_facts.add(fact.id)
            if fact.block_id is not None and fact.block_id not in blocks:
                raise DataError("m1_invalid_evidence_anchor")
            if fact.status == "anchored" and not fact.block_id:
                raise DataError("m1_missing_evidence_anchor")
            coverage["consolidated" if fact.context.consolidated else "dimensional"] += 1
            coverage["valued" if fact.value is not None else "no_value"] += 1
            coverage["has_evidence" if fact.block_id else "no_evidence"] += 1
            if fact.value is not None and fact.block_id:
                coverage["valued_with_evidence"] += 1

    result = report(store, snapshot, reused, on_document=validate_document)
    result["evidence"] = dict(coverage)
    return result


def run(count):
    store = SecStore(Cache())
    manifest = Path(f".local/manifests/cpai-m1-{count}.json")
    ROOT.mkdir(mode=0o700, exist_ok=True)
    serving_before = store.active().id
    start = time.monotonic()
    cpu_start = time.process_time()
    store.prepare(manifest, count)
    with (ROOT / f"stage-{count}.log").open("a") as log:
        snapshot, reused = store.stage(
            manifest,
            lambda ref: print(ref.accession, ref.blocks, ref.facts, file=log, flush=True),
        )
    staged = time.monotonic()
    result = validate(store, snapshot, reused)
    if store.active().id != serving_before:
        raise DataError("m1_serving_pointer_changed")
    result["stage_seconds"] = round(staged - start, 3)
    result["validation_seconds"] = round(time.monotonic() - staged, 3)
    result["cpu_seconds"] = round(time.process_time() - cpu_start, 3)
    result["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    emit(ROOT / f"candidate-{count}.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=int, choices=(5, 10, 20), required=True)
    args = parser.parse_args()
    run(args.checkpoint)
