"""Verify representative context gaps and optional live retrieval against archived HTML."""

import argparse
import json
import subprocess
import time
from collections import Counter

from cpai.retrieval import postgres as db
from cpai.retrieval.model import BgeEncoder
from cpai.retrieval.store import ROOT, ChunkStore, evidence
from cpai.sec.acquire import Cache
from cpai.sec.corpus import SecStore
from cpai.sec.html import FilingHTML

from .table_context import MANIFEST


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", action="store_true")
    args = parser.parse_args()
    sec, chunks = SecStore(Cache()), ChunkStore()
    snapshot = sec.active()
    manifest = chunks.manifest(MANIFEST)
    if snapshot.id != manifest.corpus:
        raise ValueError("wrong corpus for table probes")
    refs = {ref.accession: ref for ref in snapshot.documents}
    receipts = {ref.accession: ref for ref in manifest.documents}
    raw_refs = {ref.url: ref for ref in snapshot.acquisition.artifacts}
    audit = json.loads((ROOT / "table-context-audit.json").read_bytes())
    sampled = Counter()
    report = []
    max_probes = 3
    for label in ("unresolved", "limited"):
        used = set()
        if label == "unresolved":
            candidates = ((item["accession"], item["chunk"]) for item in audit["samples"][label])
        else:
            candidates = (
                (ref.accession, c.id)
                for ref in manifest.documents
                for c in chunks.load(ref).chunks
                if c.table_context == label
            )
        for accession, key in candidates:
            if accession in used:
                continue
            used.add(accession)
            chunk = next(c for c in chunks.load(receipts[accession]).chunks if c.id == key)
            ref = refs[accession]
            result = evidence(sec, snapshot, ref, chunk)
            tagged = result["table_context"]["source_context_by_cell"]
            tree = FilingHTML(sec.cache.raw(raw_refs[result["source_url"]]))
            positions = {
                (link["locator"]["line"], link["locator"]["column"]): link["quote"]
                for links in tagged.values()
                for link in links
            }
            found = {
                node.pos
                for node in tree.nodes
                if node.pos in positions
                and node.text(skip=frozenset(("table",)), visible=True) == positions[node.pos]
            }
            if found != positions.keys():
                raise ValueError("recovered table context fails raw-source resolution")
            sampled[label] += 1
            report.append(
                {
                    "accession": accession,
                    "chunk": key,
                    "category": label,
                    "cells_with_source_context": len(tagged),
                    "verified_context_locations": len(found),
                    "context_locations_missing_from_indexed_spans": len(
                        {link["block"] for links in tagged.values() for link in links}
                        - {s.block for s in chunk.spans}
                    ),
                }
            )
            if sampled[label] == max_probes:
                break
    queries = []
    cli_probe = None
    if args.query:
        generation, encoder = db.active(), BgeEncoder()
        if generation.manifest != manifest.id or generation.profile != encoder.profile:
            raise ValueError("table test requires the accepted section/table generation")
        probes = json.loads((ROOT / "table-probe-plan.json").read_bytes())
        for probe in probes:
            query = probe["text"]
            filters = db.Filters.model_validate_json(json.dumps(probe["filters"]))
            key = probe["source_chunk"]
            if not any(
                item["accession"] == filters.accession and item["chunk"] == key
                for item in audit["samples"]["unresolved"]
            ):
                raise ValueError("table probe is outside the audited source sample")
            vector = encoder.encode([query], is_query=True)[0]
            lanes = db.search_lanes(generation, filters, vector=vector, text=query)
            queries.append(
                {
                    "dense_rank": next(
                        (i for i, r in enumerate(lanes.dense, 1) if r.chunk.id == key), None
                    ),
                    "lexical_rank": next(
                        (i for i, r in enumerate(lanes.lexical, 1) if r.chunk.id == key), None
                    ),
                }
            )
        first = probes[0]
        start = time.perf_counter()
        result = subprocess.run(
            [
                ".venv/bin/cpai",
                "retrieval",
                "search",
                "--mode",
                "hybrid",
                "--accession",
                first["filters"]["accession"],
                "--text",
                first["text"],
                "--as-of",
                first["filters"]["as_of"],
                "--top",
                "3",
                "--evidence",
            ],
            capture_output=True,
            check=True,
            text=True,
            timeout=30,
        )
        actual = json.loads(result.stdout)
        if (
            actual["status"] != "ok"
            or actual["generation"]["id"] != generation.id
            or not 1 <= len(actual["hits"]) <= 3
            or any(
                hit["evidence"]["accession"] != first["filters"]["accession"]
                for hit in actual["hits"]
            )
        ):
            raise ValueError("CLI did not resolve bounded hybrid evidence")
        cli_probe = {
            "wall_ms": 1000 * (time.perf_counter() - start),
            "hits": len(actual["hits"]),
            "evidence_spans": sum(len(hit["evidence"]["spans"]) for hit in actual["hits"]),
        }
    path = ROOT / ("table-context-query-probes.json" if args.query else "table-context-probes.json")
    path.write_text(
        json.dumps(
            {"source_checks": report, "query_checks": queries, "cli_probe": cli_probe},
            sort_keys=True,
        )
        + "\n"
    )
    print(json.dumps({"samples": sampled, "query_checks": len(queries)}, sort_keys=True))


if __name__ == "__main__":
    main()
