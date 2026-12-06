"""Measure flagged chunks against source table coordinates and normalized facts."""

import json
import resource
import time
from collections import Counter, defaultdict

from cpai.retrieval.store import ROOT, ChunkStore
from cpai.sec.acquire import Cache
from cpai.sec.corpus import SecStore

MANIFEST = "b5479e59a26fafd02e2f22eeb2845730210da09e9a389e9558f434f1066ac1d0"


def main():
    start = time.perf_counter()
    sec, store = SecStore(Cache()), ChunkStore()
    snapshot = sec.active()
    manifest = store.manifest(MANIFEST)
    if manifest.corpus != snapshot.id:
        raise ValueError("table audit requires its original source snapshot")
    refs = {ref.accession: ref for ref in snapshot.documents}
    tickers = {issuer.cik: issuer.ticker for issuer in snapshot.acquisition.issuers}
    totals = defaultdict(Counter)
    locations = defaultdict(set)
    samples = defaultdict(list)
    for receipt in manifest.documents:
        affected = [
            chunk
            for chunk in store.load(receipt).chunks
            if chunk.table_context in ("unresolved", "limited")
        ]
        if not affected:
            continue
        doc = sec.document(refs[receipt.accession])
        facts = defaultdict(list)
        for fact in doc.facts:
            if fact.block_id and fact.status == "anchored" and fact.value is not None:
                facts[fact.block_id].append(fact)
        for chunk in affected:
            category = chunk.table_context
            totals[category]["flagged_chunks"] += 1
            body = {s.block for s in chunk.spans if s.role == "body"}
            tables = {
                (receipt.accession, block.table.line, block.table.column)
                for span in chunk.spans
                if span.role == "body" and (block := doc.blocks[span.ordinal]).table
            }
            locations[category].update(tables)
            anchored = [f for block in body for f in facts.get(block, ())]
            if anchored:
                totals[category]["contains_anchored_numeric_fact"] += 1
            mapped = [f for f in anchored if f.metric and f.context.consolidated]
            if mapped:
                totals[category]["contains_mapped_consolidated_fact"] += 1
            periods = {f.context.end for f in anchored}
            currencies = {f.currency for f in anchored if f.currency}
            if len(periods) > 1:
                totals[category]["multiple_anchored_period_ends"] += 1
            if len(currencies) > 1:
                totals[category]["multiple_anchored_currencies"] += 1
            if mapped and len(periods) > 1 and len(samples[category]) < 24:
                samples[category].append(
                    {
                        "chunk": chunk.id,
                        "ticker": tickers[doc.filing.cik],
                        "accession": receipt.accession,
                        "locations": sorted(tables),
                        "metrics": sorted({f.metric for f in mapped}),
                    }
                )
    summary = {
        "manifest": manifest.id,
        "corpus": snapshot.id,
        "categories": {
            category: dict(counts, distinct_source_tables=len(locations[category]))
            for category, counts in totals.items()
        },
        "wall_seconds": time.perf_counter() - start,
        "peak_process_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    (ROOT / "table-context-audit.json").write_text(
        json.dumps(dict(summary, samples=samples), sort_keys=True) + "\n"
    )
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
