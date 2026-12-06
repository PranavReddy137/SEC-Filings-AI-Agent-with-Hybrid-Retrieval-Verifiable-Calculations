"""Re-grade deterministic delivery from recorded ranks, without service or inference startup."""

import json
import resource
from functools import lru_cache
from time import monotonic

from cpai.agent.generation import DeterministicGenerator
from cpai.agent.harness import run_agent
from cpai.agent.research import SCOPED_MANIFEST, scoped_section_recovery
from cpai.agent.routing import RISK_SECTION, plan_research
from cpai.agent.verification import eligible_quotes
from cpai.data.models import digest
from cpai.retrieval.store import ChunkStore, evidence_batch
from cpai.sec.acquire import Cache
from cpai.sec.corpus import SecStore

from .dataset import Dataset
from .grade import grade, quote_span
from .p0_session import DATASET_SHA, DEV, ROOT
from .source import Sources, matches


def main():
    if digest(DEV.read_bytes()) != DATASET_SHA:
        raise RuntimeError("frozen development input changed")
    began = monotonic()
    cases = {case.id: case for case in Dataset.model_validate_json(DEV.read_bytes()).cases}
    store = SecStore(Cache())
    snapshot = store.active()
    sources = Sources(store, snapshot)
    chunks = ChunkStore()
    manifest = chunks.manifest(SCOPED_MANIFEST)
    if manifest.corpus != snapshot.id:
        raise RuntimeError("cached serving manifest changed")
    documents = {doc.accession: doc for doc in snapshot.documents}
    receipts = {doc.accession: doc for doc in manifest.documents}

    @lru_cache(maxsize=4)
    def chunk_index(accession):
        return {c.id: c for c in chunks.load(receipts[accession]).chunks}

    with (ROOT / "cached-review.jsonl").open("x") as out:
        for line in (ROOT / "executions.jsonl").read_text().splitlines():
            saved = json.loads(line)
            if saved["arm"] != "deterministic":
                continue
            case = cases.get(saved["id"])
            if saved["trace"]["snapshot"] != snapshot.id:
                raise RuntimeError("recording does not match cached corpus")
            question = saved["question"]
            rows = []

            def recorded(text, filing, cutoff, saved=saved, rows=rows):
                event = next(
                    event
                    for event in saved["trace"]["events"]
                    if event["accession"] == filing.accession and event["stage"] == "search_filings"
                )
                ref = documents[filing.accession]
                index = chunk_index(filing.accession)
                selected = [index[key] for key in event["evidence_ids"]]
                evidence = evidence_batch(store, snapshot, ref, selected, surrounding=360)
                hits = tuple(
                    {
                        **evidence[c.id],
                        "chunk_id": c.id,
                        "item": c.item,
                        "generation": event["generation"],
                    }
                    for c in selected
                )
                rows.extend(hits)
                return hits

            def recover(text, filing, cutoff, rows=rows):
                hits = (
                    scoped_section_recovery(store, snapshot, filing, text)
                    if RISK_SECTION.search(text)
                    else ()
                )
                rows.extend(hits)
                return hits

            as_of = case.as_of if case else cases["d19"].as_of
            availability = case.availability if case else "observed"
            vintage = case.vintage if case else "original"
            run = run_agent(
                question,
                store,
                snapshot,
                recorded,
                DeterministicGenerator(),
                mode="mock",
                retrieval_profile="scoped-fixed",
                as_of=as_of,
                availability=availability,
                vintage=vintage,
                recovery_search=recover,
            )
            scored = run
            if run.trace.status == "unsupported":
                scored = run.model_copy(
                    update={"trace": run.trace.model_copy(update={"status": "abstained"})}
                )
            candidates = None
            if case and case.narrative and run.result:
                plan = plan_research(
                    question,
                    snapshot.acquisition,
                    as_of=as_of,
                    availability=availability,
                    vintage=vintage,
                )
                pool = eligible_quotes(plan, snapshot, run.result)
                candidates = [
                    sum(
                        any(matches(g, (quote_span(c.claim),)) for c in pool)
                        for g in case.narrative
                    ),
                    len(case.narrative),
                ]
            out.write(
                json.dumps(
                    {
                        "id": saved["id"],
                        "question": question,
                        "origin": "recorded-native-primary-ranks",
                        "response": run.response(),
                        "trace": run.trace.model_dump(mode="json"),
                        "candidate_groups": candidates,
                        "grade": grade(case, scored, rows, sources) if case else None,
                    }
                )
                + "\n"
            )
    print(
        json.dumps(
            {
                "seconds": monotonic() - began,
                "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
        )
    )


if __name__ == "__main__":
    main()
