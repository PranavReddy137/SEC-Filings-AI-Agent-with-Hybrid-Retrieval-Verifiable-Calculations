"""Verify cached receipts and compare both normalization versions of the pilot."""

import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from cpai.sec.acquire import Cache
from cpai.sec.corpus import Request, SecSnapshot, SecStore, select
from cpai.sec.facts import GAAP, IX, METRICS
from cpai.sec.html import FilingHTML

BASELINE = "23aad7e4fe68f6c4f482efb2f2267a3cb7266def891e65696591df133b0ef636"


def verify():
    store = SecStore(Cache())
    current = store.active()
    baseline_path = store.cache.root / "snapshots" / BASELINE
    baseline = SecSnapshot.model_validate_json(baseline_path.read_bytes())
    inventory = store.inventory()
    assert baseline.id == BASELINE
    assert baseline.acquisition == current.acquisition == inventory
    coverage = Counter()
    transforms = Counter()
    mapped = Counter()
    corroboration = Counter()
    ambiguity = {}
    for old_ref, ref, filing in zip(
        baseline.documents, current.documents, inventory.filings, strict=True
    ):
        old, doc = store.document(old_ref), store.document(ref)
        assert old.blocks == doc.blocks and old.issues == doc.issues
        for before, after in zip(old.facts, doc.facts, strict=True):
            assert before.id != after.id
            assert before.model_copy(update={"id": after.id}) == after
        artifact = store.cache.require(filing.url)
        assert artifact.sha256 == ref.asset
        nodes = FilingHTML(store.cache.raw(artifact)).nodes
        facts = {(f.inline.line, f.inline.column): f for f in doc.facts}
        assert len(facts) == len(doc.facts)
        blocks = {b.id: b for b in doc.blocks}
        groups = defaultdict(set)
        for node in nodes:
            name = node.qname(node.tag)
            if not name or name[0] not in IX or name[1] != "nonfraction":
                continue
            side = "hidden" if node.hidden() else "visible"
            fact = facts.pop(node.pos, None)
            concept = node.qname(node.attrs.get("name", ""))
            if fact is None:
                assert concept and not (GAAP.fullmatch(concept[0]) and concept[1] in METRICS)
                transforms[node.attrs.get("format", "") + " " + node.attrs["name"]] += 1
                coverage[side + "_unsupported"] += 1
                continue
            corroboration[fact.company_facts] += 1
            if fact.nil:
                assert fact.value is None and fact.block_id is None and fact.metric is None
                assert fact.tag == "CommitmentsAndContingencies"
                coverage[side + "_nil"] += 1
                continue
            assert side == "visible" and fact.status == "anchored" and fact.block_id in blocks
            assert fact.raw in blocks[fact.block_id].text
            coverage[side + "_anchored"] += 1
            if fact.metric and fact.context.consolidated:
                mapped[fact.metric] += 1
                if fact.period:
                    groups[fact.metric, fact.period.model_dump_json(), fact.currency].add(
                        fact.value
                    )
        assert not facts
        for key, values in groups.items():
            if len(values) > 1:
                ambiguity[str((ref.accession, key))] = sorted(str(v) for v in values)
    assert coverage == dict(
        visible_anchored=16412, visible_unsupported=42, visible_nil=16, hidden_nil=16
    )
    assert corroboration == dict(agree=780, not_applicable=15664)
    assert not ambiguity

    annual = next(f for f in inventory.filings if f.accession == "0000320193-24-000123")
    query = Request(cik=annual.cik, metric="revenue", period=annual.reported, as_of=annual.filed_on)
    proxy = query.model_copy(update={"availability": "acceptance_approximation"})
    observed = select(store, current, query)
    on_day = select(store, current, proxy)
    historical = select(store, current, proxy.model_copy(update={"as_of": date(2025, 1, 1)}))
    quarter = query.period.model_copy(update={"fp": "Q4", "start": date(2024, 6, 30)})
    q4 = select(
        store, current, query.model_copy(update={"period": quarter, "as_of": date(2026, 11, 28)})
    )
    assert observed.reason == on_day.reason == "unavailable_at_cutoff"
    assert historical.value == 391035000000 and historical.source_available_at is None
    assert historical.availability == "acceptance_approximation"
    assert q4.reason == "period_mismatch" and q4.value is None
    return dict(
        prior_snapshot=baseline.id,
        active_snapshot=current.id,
        verified_raw_receipts=len(inventory.artifacts),
        raw_bytes=sum(a.size for a in inventory.artifacts),
        identical_evidence_blocks=sum(d.blocks for d in current.documents),
        equivalent_observations=sum(d.facts for d in current.documents),
        coverage=coverage,
        transforms=transforms,
        mapped=mapped,
        corroboration=corroboration,
        ambiguous_consolidated_groups=len(ambiguity),
        historical_controls=dict(
            observed_on_filing_day=observed.reason,
            proxy_on_filing_day=on_day.reason,
            later_proxy_value=str(historical.value),
            historical_dissemination_timestamp=historical.source_available_at,
            standalone_q4=q4.reason,
        ),
    )


if __name__ == "__main__":
    result = verify()
    Path("audits/m1d/integrity.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    print("Verified 20 raw receipts, 16 filing versions and historical/Q4 controls")
