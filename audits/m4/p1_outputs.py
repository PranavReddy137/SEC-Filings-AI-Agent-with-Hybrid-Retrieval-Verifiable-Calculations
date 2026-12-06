"""Render the six verified product examples using pinned ranks and cached source bytes."""

import json
import os
from functools import lru_cache

from cpai.agent.generation import DeterministicGenerator
from cpai.agent.harness import run_agent
from cpai.agent.research import SCOPED_MANIFEST, scoped_section_recovery
from cpai.retrieval.store import ChunkStore, evidence_batch
from cpai.sec.acquire import Cache
from cpai.sec.corpus import SecStore

from .grade import grade
from .p1_session import AS_OF, OUT, REPRESENTATIVES, load_cases
from .source import Sources

EXAMPLES = ("comparison", "d074", "d45", "d46", "point-in-time", "d09")


def main():
    os.umask(0o077)
    store = SecStore(Cache())
    snap = store.active()
    sources = Sources(store, snap)
    cases, _ = load_cases(sources)
    chunks = ChunkStore()
    manifest = chunks.manifest(SCOPED_MANIFEST)
    receipts = {r.accession: r for r in manifest.documents}
    recorded = {
        r["id"]: r
        for line in (OUT / "executions.jsonl").read_text().splitlines()
        if (r := json.loads(line))["arm"] == "deterministic"
    }

    @lru_cache(maxsize=4)
    def index(accession):
        return {chunk.id: chunk for chunk in chunks.load(receipts[accession]).chunks}

    selected = []
    for key in EXAMPLES:
        prior = recorded[key]
        if prior["trace"]["snapshot"] != snap.id or manifest.corpus != snap.id:
            raise ValueError("recorded snapshot mismatch")
        rows = []

        def search(text, filing, cutoff, prior=prior, rows=rows):
            event = next(
                e
                for e in prior["trace"]["events"]
                if e["stage"] == "search_filings" and e["accession"] == filing.accession
            )
            choices = [index(filing.accession)[i] for i in event["evidence_ids"]]
            resolved = evidence_batch(
                store, snap, sources.refs[filing.accession], choices, surrounding=360
            )
            evidence = tuple(
                {
                    **resolved[c.id],
                    "chunk_id": c.id,
                    "generation": event["generation"],
                    "item": c.item,
                }
                for c in choices
            )
            rows.extend(evidence)
            return evidence

        def recover(text, filing, cutoff, rows=rows):
            evidence = scoped_section_recovery(store, snap, filing, text)
            rows.extend(evidence)
            return evidence

        case = cases.get(key)
        cutoff = case.as_of if case else REPRESENTATIVES.get(key, ("", AS_OF))[1]
        availability = (
            case.availability
            if case
            else "acceptance_approximation"
            if key == "point-in-time"
            else "observed"
        )
        run = run_agent(
            prior["question"],
            store,
            snap,
            search,
            DeterministicGenerator(),
            mode="mock",
            retrieval_profile="scoped-fixed",
            as_of=cutoff,
            availability=availability,
            vintage=case.vintage if case else "original",
            recovery_search=recover,
        )
        response = run.response()
        if any(response[k] != prior["response"][k] for k in ("financial", "calculations")):
            raise ValueError("verified financial response changed on replay")
        quality = grade(case, run, rows, sources) if case else None
        if quality and not quality["correct"]:
            raise ValueError("example failed its source rubric")
        if not all(c.covered for c in run.answer.coverage) and key != "d09":
            raise ValueError("example remains incomplete")
        selected.append(
            {
                "id": key,
                "question": prior["question"],
                "response": response,
                "trace": run.trace.model_dump(mode="json"),
                "grade": quality,
                "origin": "deterministic execution on recorded native ranks",
            }
        )
    with (OUT / "representative-reviewed.json").open("x") as out:
        json.dump(selected, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
