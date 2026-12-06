"""Verify frozen source labels offline without loading any retrieved rankings."""

import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from audits.m1.source_rows import StatementHTML, text
from cpai.contracts import MAX_QUERY_CHARS
from cpai.data.models import DataError
from cpai.retrieval.search import normalize_query
from cpai.retrieval.store import ChunkStore
from cpai.sec.acquire import Cache
from cpai.sec.corpus import SecStore
from cpai.sec.html import FilingHTML, locator

from .benchmark import EVAL, FIXED_MANIFEST, SECTION_MANIFEST, read_dataset
from .recovery_metrics import METRICS_VERSION, Projection, exclusions

UNITS = {"thousands": 3, "millions": 6, "billions": 9}


def original_table(edition, record, label, amount):
    positions = {(b.source.line, b.source.column): b for b in (label, amount)}
    (table,) = [t for t in edition.tables if (t.line, t.column) == tuple(record["table"])]
    (row,) = [r for r in table.rows if {(c.line, c.column) for c in r}.issuperset(positions)]
    displayed = {(c.line, c.column): c.printed for c in row}
    shown = [text(r) for r in table.rows if text(r)]
    context = edition.prefix[table.line, table.column]
    if (
        (label.row, label.table) != (amount.row, amount.table)
        or any(displayed[key] != b.text for key, b in positions.items())
        or (label.text, amount.text) != (record["label"], record["printed"])
        or shown[: len(record["headers"])] != record["headers"]
        or record["unit"] not in (context + str(shown[:5])).lower()
        or "consolidated" not in (context + str(shown[:5])).lower()
    ):
        raise ValueError("original financial row or statement context disagrees")
    number = Decimal(amount.text.replace(",", "").replace("(", "-").rstrip(")"))
    if number.scaleb(UNITS[record["unit"]]) != Decimal(record["value"]):
        raise ValueError("displayed number and units disagree")
    return {
        "label": label.text,
        "displayed": amount.text,
        "unit": record["unit"],
        "period": record["period"],
        "table": record["table"],
        "column": amount.column,
        "headers": shown[: len(record["headers"])],
    }


def run():
    store, sec = ChunkStore(), SecStore(Cache())
    snap = sec.active()
    filings = {f.accession: f for f in snap.acquisition.filings}
    refs = {ref.accession: ref for ref in snap.documents}
    artifacts = {a.url: a for a in snap.acquisition.artifacts}
    tickers = {i.cik: i.ticker for i in snap.acquisition.issuers}
    coverage = snap.acquisition.coverage_through
    expectations = {
        (r["accession"], *r["position"]): r
        for n in (5, 10, 20)
        for r in json.loads(Path(f".local/cpai-m1/expected-{n}.json").read_bytes())
    }
    manifests = {
        store.manifest(key).strategy: store.manifest(key)
        for key in (SECTION_MANIFEST, FIXED_MANIFEST)
    }
    receipts = {
        strategy: {r.accession: r for r in manifest.documents}
        for strategy, manifest in manifests.items()
    }
    all_cases, digests, work = {}, {}, defaultdict(list)
    for split in ("dev", "heldout"):
        dataset, digests[split] = read_dataset(split)
        if dataset.corpus != snap.id:
            raise ValueError("dataset corpus does not match active SEC snapshot")
        for case in dataset.cases:
            all_cases[case.id] = case
            for index, group in enumerate(case.groups):
                for alt in group.equivalents:
                    sources = {a.accession for a in alt}
                    if len(sources) != 1:
                        raise ValueError("v1 source audit expects a single filing per equivalent")
                    work[next(iter(sources))].append((case.id, index, alt, group.supporting))
    reports = {case: {"groups": {}, "chunks": {}} for case in all_cases}
    judgments = defaultdict(list)
    for accession, tasks in work.items():
        ref, filing = refs[accession], filings[accession]
        doc = sec.document(ref)
        raw = sec.cache.raw(artifacts[filing.url])
        anchors = {a for _, _, alt, support in tasks for a in (*alt, *support)}
        blocks = {b.id: b for b in doc.blocks if b.id in {a.block for a in anchors}}
        wanted = {(a.locator.line, a.locator.column) for a in anchors}
        tree = FilingHTML(raw)
        nodes = {node.pos: node for node in tree.nodes if node.pos in wanted}
        for a in anchors:
            node = nodes[a.locator.line, a.locator.column]
            block = blocks[a.block]
            source = node.text(skip=frozenset({"table"}), visible=True)
            if (
                (a.asset, a.parsed, a.locator) != (ref.asset, ref.parsed, block.source)
                or locator(node) != a.locator
                or block.text != source
                or not 0 <= a.start < a.end <= len(source)
            ):
                raise ValueError(f"original source span mismatch in {accession}")
        independent = StatementHTML(raw) if any(len(alt) == 2 for _, _, alt, _ in tasks) else None
        for case_id, group, alt, support in tasks:
            case = all_cases[case_id]
            failures = exclusions(filing, tickers[filing.cik], case.filters, coverage)
            group_row = {
                "accession": accession,
                "source_url": filing.url,
                "asset": ref.asset,
                "source_eligible": not failures,
                "excluded_by": failures,
                "spans": [
                    dict(a.model_dump(mode="json"), excerpt=blocks[a.block].text[a.start : a.end])
                    for a in alt
                ],
                "supporting_spans": len(support),
            }
            if independent and len(alt) == 2:
                label, amount = (blocks[a.block] for a in alt)
                row = expectations[(accession, amount.source.line, amount.source.column)]
                if row["asset"] != ref.asset:
                    raise ValueError("transcription uses a different original filing")
                group_row["statement"] = original_table(independent, row, label, amount)
                if not any(
                    f.block_id == amount.id
                    and f.metric == row["metric"]
                    and f.currency == "USD"
                    and f.context.consolidated
                    and f.value == Decimal(row["value"])
                    and f.period is not None
                    and f.period.model_dump(mode="json") == row["period"]
                    for f in doc.facts
                ):
                    raise ValueError(f"financial anchor disagrees with inline period in {case_id}")
            else:
                (a,) = alt
                block = blocks[a.block]
                group_row["item"] = block.item
                group_row["ends_mid_word"] = (
                    a.end < len(block.text)
                    and block.text[a.end - 1].isalnum()
                    and block.text[a.end].isalnum()
                )
            reports[case_id]["groups"].setdefault(group, []).append(group_row)
        for strategy, by_accession in receipts.items():
            if by_accession[accession].parsed != ref.parsed:
                raise ValueError("chunk receipts and source digests disagree")
            chunks = store.load(by_accession[accession]).chunks
            for case_id in {case_id for case_id, _, _, _ in tasks}:
                judgments[strategy, case_id].extend(chunks)
    for key, case in all_cases.items():
        row = reports[key]
        eligible = {
            f.accession
            for f in filings.values()
            if not exclusions(f, tickers[f.cik], case.filters, coverage)
        }
        row["eligible_filings"] = len(eligible)
        if case.expected == "empty" and eligible:
            raise ValueError("historical empty case admits filing evidence")
        if case.expected == "error":
            try:
                normalize_query(case.text)
            except DataError as exc:
                row["validation"] = str(exc)
                row["stored_characters"] = len(case.text)
                row["limit_characters"] = MAX_QUERY_CHARS
            else:
                raise ValueError("historical validation case unexpectedly passed")
        for strategy in manifests:
            if not case.groups:
                continue
            projection = Projection(case, judgments[strategy, key], eligible)
            row["chunks"][strategy] = {
                "scoped_judged": len(projection.scoped),
                "legacy_judged": len(projection.legacy),
                "direct_group_counts": [
                    sum(i in groups for _, groups in projection.scoped.values())
                    for i in range(len(case.groups))
                ],
                "pooled_groups": sorted(projection.pooled_groups(tuple(projection.fragments))),
            }
    dest = EVAL / "recovery-source-audit-v2.json"
    encoded = (
        json.dumps(
            {
                "corpus": snap.id,
                "datasets": digests,
                "projection": METRICS_VERSION,
                "cases": reports,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    if dest.exists() and dest.read_text() != encoded:
        raise ValueError("source audit differs from the saved checkpoint")
    if not dest.exists():
        with dest.open("x") as out:
            out.write(encoded)
    print(f"{sum(len(row['groups']) for row in reports.values())} frozen source groups; {dest}")


if __name__ == "__main__":
    run()
