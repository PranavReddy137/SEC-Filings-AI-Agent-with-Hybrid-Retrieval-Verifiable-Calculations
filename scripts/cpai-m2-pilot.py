"""Compare local encoder providers on a deterministic filing sample."""

import argparse
import json
import math
import resource
import time
from pathlib import Path

from cpai.retrieval.model import BgeEncoder, BgeTokenizer
from cpai.retrieval.store import ROOT, ChunkStore
from cpai.sec.acquire import Cache
from cpai.sec.corpus import SecStore


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("cpu", "coreml"), required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    sec = SecStore(Cache())
    snapshot = sec.active()
    indexes = (0, 11, 22, 23, 44, 80, 240)
    selected = {snapshot.documents[i].accession for i in indexes}
    selected.update(f.accession for f in snapshot.acquisition.filings if f.form.endswith("/A"))
    chunker = ChunkStore()
    tokenizer = BgeTokenizer()
    workloads = []
    for strategy in ("section-table", "fixed") if args.backend == "cpu" else ("section-table",):
        for receipt, contents, reused in chunker.stage(
            sec, snapshot, strategy, tokenizer, accessions=frozenset(selected)
        ):
            counts = sorted(contents.chunks, key=lambda c: (c.tokens, c.id))
            workloads.append(
                {
                    "strategy": strategy,
                    "accession": receipt.accession,
                    "chunks": receipt.count,
                    "min_tokens": counts[0].tokens,
                    "max_tokens": counts[-1].tokens,
                    "statistics": contents.statistics,
                    "reused": reused,
                }
            )
    candidates = [
        chunk
        for _, content, _ in chunker.stage(
            sec, snapshot, "section-table", tokenizer, accessions=frozenset(selected)
        )
        for chunk in content.chunks
    ]
    candidates.sort(key=lambda chunk: (chunk.tokens, chunk.id))
    sample = candidates[:: max(1, len(candidates) // 96)][:96]
    start = time.perf_counter()
    encoder = BgeEncoder(backend=args.backend, threads=args.threads)
    initialized = time.perf_counter() - start
    warmed = encoder.encode([sample[-1].text])
    run_path = ROOT / f"pilot-{args.backend}-{args.threads}.json"
    reports = []
    reference = None
    for batch in (8, 16, 32):
        vectors = []
        start = time.perf_counter()
        for offset in range(0, len(sample), batch):
            vectors.extend(
                encoder.encode([chunk.text for chunk in sample[offset : offset + batch]])
            )
        duration = time.perf_counter() - start
        if reference is None:
            reference = vectors
        max_delta = max(
            abs(a - b)
            for actual, baseline in zip(vectors, reference, strict=True)
            for a, b in zip(actual, baseline, strict=True)
        )
        reports.append(
            {
                "batch": batch,
                "seconds": duration,
                "per_second": len(sample) / duration,
                "max_abs_delta_vs_batch_8": max_delta,
            }
        )
        print(
            f"{args.backend} threads={args.threads} batch={batch} {len(sample) / duration:.1f}/s",
            flush=True,
        )
    comparisons = ROOT / f"pilot-vectors-{args.backend}-{args.threads}.json"
    comparisons.write_text(json.dumps({"ids": [c.id for c in sample], "vectors": reference}))
    report = {
        "backend": args.backend,
        "threads": args.threads,
        "init_seconds": initialized,
        "corpus": snapshot.id,
        "encoder_profile": encoder.profile,
        "sample_count": len(sample),
        "batch_results": reports,
        "pilot_documents": workloads,
        "max_abs_delta_singleton": max(
            abs(a - b) for a, b in zip(vectors[-1], warmed[0], strict=True)
        ),
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "float32_payload_bytes": len(sample) * 384 * 4,
    }
    if args.backend == "coreml" and (peer := ROOT / "pilot-vectors-cpu-4.json").exists():
        other = json.loads(peer.read_text())
        if other["ids"] != [chunk.id for chunk in sample]:
            raise ValueError("different CPU and Core ML pilot inputs")
        report["min_cpu_coreml_cosine"] = min(
            math.fsum(a * b for a, b in zip(left, right, strict=True))
            for left, right in zip(reference, other["vectors"], strict=True)
        )
    Path(run_path).write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "pilot_documents"}))


if __name__ == "__main__":
    main()
