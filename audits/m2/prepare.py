"""Freeze evaluation gold from original filing HTML before retrieving any results."""

import json
import re
from collections import Counter
from functools import lru_cache

from audits.m1.source_rows import StatementHTML
from cpai.data.models import canonical, digest
from cpai.retrieval.evaluation import Dataset, check_splits
from cpai.retrieval.store import ROOT
from cpai.sec.acquire import Cache
from cpai.sec.corpus import SecStore
from cpai.sec.html import FilingHTML

EVAL = ROOT / "evaluation"
M1 = ROOT.with_name("cpai-m1")


def main():
    sec = SecStore(Cache())
    snap = sec.active()
    refs = {ref.accession: ref for ref in snap.documents}
    filings = {f.accession: f for f in snap.acquisition.filings}
    by_url = {ref.url: ref for ref in snap.acquisition.artifacts}
    cases = json.loads((EVAL / "source-plan.json").read_bytes())
    observations = [
        row for n in (5, 10, 20) for row in json.loads((M1 / f"expected-{n}.json").read_bytes())
    ]

    @lru_cache(maxsize=2)
    def source(accession):
        doc = sec.document(refs[accession])
        raw = sec.cache.raw(by_url[filings[accession].url])
        return doc, raw

    def anchor(accession, block, start, end):
        ref = refs[accession]
        return {
            "accession": accession,
            "asset": ref.asset,
            "parsed": ref.parsed,
            "locator": block.source.model_dump(mode="json"),
            "block": block.id,
            "start": start,
            "end": end,
        }

    def financial(edition):
        accession, metric = edition
        (row,) = (o for o in observations if (o["accession"], o["metric"]) == (accession, metric))
        doc, raw = source(accession)
        independent = StatementHTML(raw)
        (table,) = (t for t in independent.tables if [t.line, t.column] == row["table"])
        (table_row,) = (
            cells
            for cells in table.rows
            if any(
                [c.line, c.column] == row["position"] and c.printed == row["printed"] for c in cells
            )
        )
        (label_cell,) = (c for c in table_row if c.printed == row["label"])
        positions = {(b.source.line, b.source.column): b for b in doc.blocks}
        label = positions[label_cell.line, label_cell.column]
        amount = positions[tuple(row["position"])]
        if row["asset"] != doc.asset or (label.text, amount.text) != (row["label"], row["printed"]):
            raise ValueError(f"independent source cell mismatch for {accession}")
        a = anchor(accession, label, 0, len(label.text))
        b = anchor(accession, amount, 0, len(amount.text))
        return {"equivalents": [[a, b]], "supporting": [b]}

    def narrative(edition):
        accession, pattern = edition
        doc, raw = source(accession)
        # The selector is chosen for the disclosure before search. First matching source
        # paragraph in SEC Item 1A is the predetermined evidence location.
        block, match = next(
            (b, m)
            for b in doc.blocks
            if b.kind == "paragraph"
            and b.item == "ITEM 1A"
            and (m := re.search(pattern, b.text, re.IGNORECASE))
        )
        tree = FilingHTML(raw)
        node = next(n for n in tree.nodes if n.pos == (block.source.line, block.source.column))
        if match.group() not in node.text(skip=frozenset({"table"}), visible=True):
            raise ValueError(f"independent source paragraph mismatch for {accession}")
        return {"equivalents": [[anchor(accession, block, match.start(), match.end())]]}

    datasets = {}
    for split in ("dev", "heldout"):
        items = []
        for recipe in cases[split]:
            case = dict(recipe)
            groups = [
                (financial if spec[0] == "financial" else narrative)(spec[1:])
                for spec in case.pop("sources", [])
            ]
            items.append(dict(case, groups=groups))
        datasets[split] = Dataset.model_validate_json(
            json.dumps({"split": split, "corpus": snap.id, "cases": items})
        )
    check_splits(datasets["dev"], datasets["heldout"])
    summary = {}
    for split, dataset in datasets.items():
        body = canonical(dataset)
        dest = EVAL / split / "cpai-source-v1.json"
        dest.parent.mkdir(mode=0o700, exist_ok=True)
        if dest.exists() and dest.read_bytes() != body:
            raise ValueError("frozen dataset differs; use a new dataset version")
        if not dest.exists():
            with dest.open("xb") as out:
                out.write(body)
        summary[split] = {
            "digest": digest(body),
            "cases": len(dataset.cases),
            "strata": Counter(case.category for case in dataset.cases),
            "evidence_groups": sum(len(case.groups) for case in dataset.cases),
            "review": "source-verified; independent owner review pending",
        }
    (EVAL / "split-receipt.json").write_text(json.dumps(summary, sort_keys=True) + "\n")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
