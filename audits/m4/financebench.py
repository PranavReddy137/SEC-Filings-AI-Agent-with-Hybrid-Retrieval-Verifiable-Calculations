"""Inventory the public FinanceBench sample without distributing benchmark text or PDFs."""

import json
import re
from collections import Counter
from urllib.parse import urlparse

from cpai.data.models import digest
from cpai.sec.acquire import Cache
from cpai.sec.corpus import SecStore

from .prepare import ROOT, write_once

ACCESSION = re.compile(r"(?<!\d)(\d{10})-?(\d{2})-?(\d{6})(?!\d)")
DATA = ROOT / "financebench"


def exact_accession(url):
    ids = {"-".join(m.groups()) for m in ACCESSION.finditer(urlparse(url).path)}
    return next(iter(ids)) if len(ids) == 1 else None


def coverage(questions, metadata, snapshot):
    documents = {row["doc_name"]: row for row in metadata}
    filings = {f.accession: f for f in snapshot.acquisition.filings}
    local_docs = {ref.accession for ref in snapshot.documents}

    def lookup(doc_name):
        row = documents.get(doc_name)
        if not row:
            return "metadata_missing", None
        if row["doc_type"].replace("-", "").lower() not in {"10k", "10q"}:
            return "form_outside_scope", None
        exact = exact_accession(row["doc_link"])
        if exact:
            if exact in local_docs and exact in filings:
                return "exact_edition", exact
            return "accession_outside_corpus", None
        if not any(f.reported.fy == row["doc_period"] for f in filings.values()):
            return "period_outside_corpus", None
        return "edition_requires_review", None

    results = []
    for q in questions:
        names = {q["doc_name"]}
        for evidence in q["evidence"]:
            name = evidence.get("evidence_doc_name") or evidence.get("doc_name")
            if name:
                names.add(name)
        decisions = [lookup(name) for name in sorted(names)]
        reasons = sorted({status for status, _ in decisions if status != "exact_edition"})
        results.append(
            {
                "id": q["financebench_id"],
                "required_editions": len(names),
                "exclusions": reasons,
                "matched_editions": sorted({acc for _, acc in decisions if acc}),
                "scope": "exact_edition_candidate"
                if not reasons and q["evidence"]
                else "edition_unverified"
                if not reasons
                else "edition_unavailable_or_unverified",
            }
        )
    return {
        "corpus": snapshot.id,
        "sample_cases": len(results),
        "metadata_editions": len(documents),
        "counts": Counter(row["scope"] for row in results),
        "exclusions": Counter(e for row in results for e in row["exclusions"]),
        "scored": 0,
        "rows": results,
    }


def main():
    questions = (DATA / "financebench_open_source.jsonl").read_bytes()
    metadata = (DATA / "financebench_document_information.jsonl").read_bytes()
    rows = coverage(
        [json.loads(line) for line in questions.splitlines()],
        [json.loads(line) for line in metadata.splitlines()],
        SecStore(Cache()).active(),
    )
    rows["inputs"] = {"questions_sha256": digest(questions), "metadata_sha256": digest(metadata)}
    rows["usage"] = "CC-BY-NC-4.0 per PatronusAI dataset card. Local edition inventory only."
    write_once(DATA / "coverage.json", (json.dumps(rows, sort_keys=True, indent=2) + "\n").encode())
    print(json.dumps({k: v for k, v in rows.items() if k != "rows"}, sort_keys=True))


if __name__ == "__main__":
    main()
