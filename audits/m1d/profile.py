"""Offline measurements of the accepted SEC document blocks."""

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from cpai.sec.acquire import Cache
from cpai.sec.corpus import SecStore

TOKEN = re.compile(r"\w+|[^\w\s]")
NUMBER = re.compile(r"\d[\d,.]*")


def distribution(values):
    ordered = sorted(values)
    return {
        k: ordered[math.ceil(p * len(ordered)) - 1]
        for k, p in (("p50", 0.50), ("p90", 0.90), ("p95", 0.95), ("p99", 0.99), ("max", 1))
    }


def profile(store=None, snapshot=None):
    store = SecStore(Cache()) if store is None else store
    snapshot = store.active() if snapshot is None else snapshot
    issuers = defaultdict(Counter)
    documents = []
    exact = Counter()
    near = defaultdict(set)
    prose = defaultdict(set)
    prose_count = Counter()
    lengths, tokens = [], []
    totals = Counter()
    for ref in snapshot.documents:
        doc = store.document(ref)
        kinds = Counter()
        rows = defaultdict(set)
        cells = Counter()
        groups = Counter()
        row_tokens = Counter()
        headings = set()
        largest = []
        for b in doc.blocks:
            t = " ".join(b.text.casefold().split())
            n = len(TOKEN.findall(b.text))
            lengths.append(len(b.text))
            tokens.append(n)
            kinds[b.kind] += 1
            totals["with_item"] += bool(b.item)
            if b.item:
                headings.add(b.item)
            if t:
                exact[t] += 1
            if b.kind in ("paragraph", "footnote") and n >= 8:
                near[NUMBER.sub("#", t)].add(t)
                prose[t].add(ref.accession)
                prose_count[t] += 1
            if b.table and b.kind == "cell":
                table = (b.table.line, b.table.column)
                rows[table].add(b.row)
                cells[table] += 1
                row_tokens[table, b.row] += n
                totals["header_cells"] += b.header
                totals["spanned_cells"] += b.row_span > 1 or b.column_span > 1
            elif n:
                groups["text", b.item] += n
        for (table, _), count in row_tokens.items():
            if count:
                groups["table", table] += count + 8
        for table, count in cells.items():
            largest.append(dict(position=table, cells=count, rows=len(rows[table])))
        tables = sum(len(x) for x in rows.values())
        totals["tables"] += len(rows)
        totals["rows"] += tables
        issuers[doc.filing.cik].update(kinds)
        documents.append(
            dict(
                accession=ref.accession,
                cik=doc.filing.cik,
                kinds=kinds,
                blocks=sum(kinds.values()),
                tables=len(rows),
                rows=tables,
                items=sorted(headings),
                labeled_blocks=sum(b.item is not None for b in doc.blocks),
                largest_table=max(largest, key=lambda x: x["cells"], default=None),
                estimated_chunks=[
                    sum(math.ceil(n / k) for n in groups.values()) for k in (384, 256)
                ],
            )
        )
    return dict(
        snapshot=snapshot.id,
        issuers=issuers,
        documents=documents,
        total_blocks=len(lengths),
        characters=distribution(lengths),
        tokens=distribution(tokens),
        total_tokens=sum(tokens),
        empty=sum(n == 0 for n in tokens),
        tiny_nonempty=sum(0 < n <= 3 for n in tokens),
        exact_redundant=sum(n - 1 for n in exact.values()),
        additional_numeric_template_variants=sum(len(x) - 1 for x in near.values()),
        recurrent_prose=sum(prose_count[t] for t, docs in prose.items() if len(docs) >= 4),
        eligible_prose=sum(prose_count.values()),
        structure=totals,
        chunk_estimate=[sum(d["estimated_chunks"][i] for d in documents) for i in (0, 1)],
    )


if __name__ == "__main__":
    Path("audits/m1d/blocks.json").write_text(json.dumps(profile(), indent=2) + "\n")
