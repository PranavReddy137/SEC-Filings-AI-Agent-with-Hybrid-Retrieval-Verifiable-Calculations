"""Commit to an independently held test split before opening its questions."""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from audits.m2.benchmark import read_dataset
from cpai.data.models import digest
from cpai.data.store import safe_path
from cpai.retrieval.evaluation import Dataset as RetrievalDataset
from cpai.sec.acquire import Cache
from cpai.sec.corpus import SecStore

from .dataset import HELDOUT_MINIMUM, HELDOUT_TARGET, Dataset, check_holdout
from .prepare import DEV, M2, ROOT, retrieval_sources, write_once
from .run import fingerprint
from .source import Sources

CANDIDATE = ROOT / "cpai-config-candidate.json"
SEALED = ROOT / "cpai-heldout-freeze.json"
REVIEW_IDS = {
    "d01",
    "d02",
    "d06",
    "d12",
    "d13",
    "d15",
    "d16",
    "d19",
    "d24",
    "d27",
    "d43",
    "d44",
    "d45",
    "d46",
    "d47",
    "d48",
    "d49",
}


def load(path):
    return json.loads(safe_path(path).read_bytes())


def encode(data):
    return (json.dumps(data, sort_keys=True, indent=2) + "\n").encode()


def candidate():
    final = load(ROOT / "final/run.json")
    result = safe_path(ROOT / "final/cases.jsonl").read_bytes()
    repo = fingerprint()
    if (
        not final["local_runtime"]
        or final["split"] != "dev"
        or final["dataset_sha256"] != digest(DEV.read_bytes())
        or final["results_sha256"] != digest(result)
        or any(final.get(k) != v for k, v in repo.items())
        or not load(ROOT / "final/cpai-session.json")["stopped"]
    ):
        raise ValueError("final development run and current configuration differ")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, timeout=5).strip()
    write_once(
        CANDIDATE,
        encode(
            {
                "configuration": repo,
                "dev_dataset_sha256": final["dataset_sha256"],
                "dev_run_sha256": digest(result),
                "git_head": head,
                "status": "development configuration frozen",
            }
        ),
    )


def seal(review_path, commitment_path):
    frozen = load(CANDIDATE)
    dev_bytes = DEV.read_bytes()
    review = load(review_path)
    commitment = load(commitment_path)
    if frozen["configuration"] != fingerprint() or frozen["dev_dataset_sha256"] != digest(
        dev_bytes
    ):
        raise ValueError("candidate configuration or development dataset changed")
    if (
        review.get("dev_dataset_sha256") != frozen["dev_dataset_sha256"]
        or review.get("independent_source_review") is not True
        or review.get("unresolved_disputes") != []
        or not set(review.get("reviewed_cases", ())) >= REVIEW_IDS
    ):
        raise ValueError("development review or dispute adjudication is incomplete")
    counts = commitment.get("strata")
    if counts not in (HELDOUT_TARGET, HELDOUT_MINIMUM):
        raise ValueError("held-out inventory does not match the target or pilot slate")
    commitment_hash = commitment.get("heldout_sha256", "")
    if (
        len(commitment_hash) != 64
        or any(c not in "0123456789abcdef" for c in commitment_hash)
        or commitment.get("independent_source_review") is not True
        or commitment.get("semantic_family_separation") is not True
    ):
        raise ValueError("held-out review, separation attestation or commitment is incomplete")
    if commitment_hash == frozen["dev_dataset_sha256"]:
        raise ValueError("duplicated held-out commitment")
    write_once(
        SEALED,
        encode(
            {
                **frozen,
                "status": "sealed",
                "owner_review_sha256": digest(safe_path(review_path).read_bytes()),
                "commitment_sha256": digest(safe_path(commitment_path).read_bytes()),
                "heldout_sha256": commitment_hash,
                "heldout_strata": counts,
                "comparison": "local complete agent on fresh held-out cases",
            }
        ),
    )


def check_seal(dataset_path):
    frozen = load(SEALED)
    if frozen["status"] != "sealed" or frozen["configuration"] != fingerprint():
        raise ValueError("held-out configuration does not match the seal")
    body = safe_path(dataset_path).read_bytes()
    dev = DEV.read_bytes()
    if digest(body) != frozen["heldout_sha256"] or digest(dev) != frozen["dev_dataset_sha256"]:
        raise ValueError("held-out or development bytes do not match the seal")
    heldout = Dataset.model_validate_json(body)
    if Counter(c.category for c in heldout.cases) != frozen["heldout_strata"]:
        raise ValueError("held-out stratum counts changed")
    historical, _ = read_dataset("heldout")
    expanded = RetrievalDataset.model_validate_json(
        (M2 / "review-recovery-v2/cpai-dev-v2-candidate.json").read_bytes()
    )
    original_dev, _ = read_dataset("dev")
    historical_accessions = retrieval_sources(historical) | retrieval_sources(original_dev)
    historical_families = {
        c.family.casefold() for ds in (historical, original_dev, expanded) for c in ds.cases
    }
    check_holdout(
        Dataset.model_validate_json(dev),
        heldout,
        historical_accessions=historical_accessions,
        historical_families=historical_families,
        expanded_dev_accessions=retrieval_sources(expanded),
    )
    store = SecStore(Cache())
    Sources(store, store.active()).validate(heldout)
    return heldout


def main():
    args = sys.argv[1:]
    if args == ["candidate"]:
        candidate()
    elif len(args) == 3 and args[0] == "seal":
        seal(Path(args[1]), Path(args[2]))
    elif len(args) == 2 and args[0] == "check":
        check_seal(Path(args[1]))
    else:
        raise SystemExit("Usage: freeze candidate | seal REVIEW COMMITMENT | check DATASET")


if __name__ == "__main__":
    main()
