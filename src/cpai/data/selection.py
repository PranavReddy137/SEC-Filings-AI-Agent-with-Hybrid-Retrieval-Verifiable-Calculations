from datetime import date
from decimal import Decimal
from typing import Literal, Self

from pydantic import model_validator

from cpai.contracts import Contract
from cpai.data.models import (
    CIK,
    CONCEPTS,
    EASTERN,
    Accession,
    Currency,
    DataError,
    Digest,
    Filing,
    FiscalPeriod,
    Metric,
    Observation,
    Snapshot,
    Unit,
    Vintage,
)
from cpai.data.store import FixtureStore


class FactRequest(Contract):
    cik: CIK
    metric: Metric
    period: FiscalPeriod
    as_of: date
    vintage: Vintage = "original"
    unit: Unit = "monetary"
    currency: Currency | None = "USD"

    @model_validator(mode="after")
    def check_currency(self) -> Self:
        if (self.unit == "monetary") != bool(self.currency):
            raise ValueError("invalid_currency")
        return self


Reason = Literal[
    "unavailable_at_cutoff",
    "period_mismatch",
    "missing_observation",
    "ambiguous_edition",
    "incompatible_unit",
    "conflicting_observations",
    "missing_evidence",
    "reported_nil",
]


class Selection(Contract):
    kind: Literal["synthetic_fixture"] = "synthetic_fixture"
    snapshot: Digest
    request: FactRequest
    effective_cutoff: date


class DataGap(Selection):
    status: Literal["gap"] = "gap"
    reason: Reason


class SelectedFact(Selection):
    status: Literal["selected"] = "selected"
    accession: Accession
    asset: str
    value: Decimal
    observations: tuple[Observation, ...]
    observation_ids: tuple[Digest, ...]
    cell_ids: tuple[Digest, ...]


def select_fact(
    store: FixtureStore, snapshot: Snapshot, request: FactRequest
) -> SelectedFact | DataGap:
    cutoff = min(request.as_of, snapshot.manifest.coverage_through)
    snapshot_id = snapshot.id

    def gap(reason: Reason) -> DataGap:
        return DataGap(
            snapshot=snapshot_id, request=request, effective_cutoff=cutoff, reason=reason
        )

    period = request.period
    if period.kind != CONCEPTS[request.metric].kind:
        return gap("period_mismatch")
    originals = [
        f
        for f in snapshot.manifest.filings
        if f.cik == request.cik
        and not f.amends
        and f.reported.end == period.end
        and f.reported.fy == period.fy
        and (f.reported.fp == period.fp or (period.fp == "YTD" and f.form == "10-Q"))
        and (period.kind == "instant" or period.fp == "YTD" or f.reported.start == period.start)
    ]
    if not originals:
        return gap("period_mismatch")
    originals = [f for f in originals if f.available_at.astimezone(EASTERN).date() <= cutoff]
    if not originals:
        return gap("unavailable_at_cutoff")
    if len(originals) != 1:
        return gap("ambiguous_edition")
    original = originals[0]
    editions = {original.accession: original}
    if request.vintage == "known_as_of":
        editions.update(
            {
                f.accession: f
                for f in snapshot.manifest.filings
                if f.amends == original.accession
                and f.available_at.astimezone(EASTERN).date() <= cutoff
            }
        )

    # Amendments supersede only the particular fact/context actually re-reported.
    candidates = [
        obs
        for obs in snapshot.observations
        if obs.source.accession in editions
        and obs.metric == request.metric
        and obs.period == period
        and obs.scope == "consolidated"
    ]
    if not candidates:
        return gap("missing_observation")
    latest = max(editions[o.source.accession].available_at for o in candidates)
    chosen = tuple(o for o in candidates if editions[o.source.accession].available_at == latest)
    edition: Filing = editions[chosen[0].source.accession]
    if any(o.source.accession != edition.accession for o in chosen):
        return gap("ambiguous_edition")
    try:
        rows = store.rows(edition)
        if any(rows[o.source.row - 2] != o for o in chosen):
            return gap("missing_evidence")
    except (OSError, DataError, IndexError):
        return gap("missing_evidence")
    if any((o.unit, o.currency) != (request.unit, request.currency) for o in chosen):
        return gap("incompatible_unit")
    if len({(o.value, o.decimals) for o in chosen}) != 1:
        return gap("conflicting_observations")
    value = chosen[0].value
    if value is None:
        return gap("reported_nil")
    return SelectedFact(
        snapshot=snapshot_id,
        request=request,
        effective_cutoff=cutoff,
        accession=edition.accession,
        asset=edition.asset,
        value=value,
        observations=chosen,
        observation_ids=tuple(o.id for o in chosen),
        cell_ids=tuple(o.source.id for o in chosen),
    )
