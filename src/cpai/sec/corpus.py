"""Immutable offline SEC import, readiness report, and scoped financial selection."""

from collections import Counter
from collections.abc import Callable
from datetime import date
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Literal, Self

from pydantic import model_validator

from cpai.contracts import Contract
from cpai.data.models import (
    CIK,
    EASTERN,
    Accession,
    DataError,
    Digest,
    FiscalPeriod,
    Issuer,
    canonical,
    digest,
    identifier,
)
from cpai.data.store import MAX_SNAPSHOT, _store_once, read_file, safe_path
from cpai.sec.acquire import (
    CHECKPOINTS,
    ISSUERS,
    Artifact,
    Cache,
    _replace,
    is_history,
    validate_body,
)
from cpai.sec.facts import MAP, METRIC_KINDS, Fact, ParsedFiling, company_index, parse, period_for
from cpai.sec.html import PARSER, Block
from cpai.sec.scope import SecFiling, calendar, company_facts, facts_url, submissions_url

DataKind = Literal["sec_edgar", "synthetic_sec_fixture"]
MAX_MANIFEST = 512 * 1024


class Acquisition(Contract):
    kind: Literal["sec_edgar"] = "sec_edgar"
    version: Literal[1] = 1
    rights: Literal["sec-public-edgar-local-research"] = "sec-public-edgar-local-research"
    issuers: tuple[Issuer, ...]
    filings: tuple[SecFiling, ...]
    artifacts: tuple[Artifact, ...]

    @model_validator(mode="after")
    def inventory(self) -> Self:
        count = len(self.issuers)
        ciks = tuple(i.cik for i in self.issuers)
        if count not in (2, *CHECKPOINTS) or ciks != ISSUERS[:count]:
            raise ValueError("sec_incomplete_pilot")
        originals = Counter(f.cik for f in self.filings if not f.form.endswith("/A"))
        expected = 8 if count == 2 else 12
        if (
            originals != dict.fromkeys(ciks, expected)
            or not expected * count <= len(self.filings) <= (10 if count == 2 else 16) * count
            or any(f.cik not in ciks for f in self.filings)
            or len({f.accession for f in self.filings}) != len(self.filings)
        ):
            raise ValueError("sec_incomplete_issuer_inventory")
        urls = tuple(a.url for a in self.artifacts)
        required = tuple(url for cik in ciks for url in (submissions_url(cik), facts_url(cik)))
        if (
            len(set(urls)) != len(urls)
            or tuple(url for url in self.metadata if not is_history(url)) != required
            or (count == 2 and self.metadata != required)
            or urls[len(self.metadata) :] != tuple(f.url for f in self.filings)
        ):
            raise ValueError("sec_invalid_inventory")
        return self

    @property
    def metadata(self) -> tuple[str, ...]:
        return tuple(a.url for a in self.artifacts[: len(self.artifacts) - len(self.filings)])

    def periods(self, cik: str) -> tuple[FiscalPeriod, ...]:
        return tuple(f.reported for f in self.filings if f.cik == cik and not f.form.endswith("/A"))

    @property
    def coverage_through(self) -> date:
        latest = max(a.acquired_at for a in self.artifacts)
        return latest.astimezone(EASTERN).date()


class Document(Contract):
    accession: Accession
    asset: Digest
    parsed: Digest
    blocks: int
    facts: int
    issues: dict[str, int]


class SecSnapshot(Contract):
    acquisition: Acquisition
    source_kind: DataKind
    parser_version: Literal["cpai-sec-html-v1", "cpai-sec-html-v2"] = PARSER
    metric_map: Literal["cpai-sec-us-gaap-v1", "cpai-sec-us-gaap-v2"] = MAP
    documents: tuple[Document, ...]

    @model_validator(mode="after")
    def membership(self) -> Self:
        if len(self.documents) != len(self.acquisition.filings):
            raise ValueError("sec_incomplete_snapshot")
        for ref, filing, artifact in zip(
            self.documents,
            self.acquisition.filings,
            self.acquisition.artifacts[len(self.acquisition.metadata) :],
            strict=True,
        ):
            if (
                ref.accession != filing.accession
                or ref.asset != artifact.sha256
                or ref.blocks <= 0
                or ref.facts < 0
                or (not filing.form.endswith("/A") and not ref.facts)
            ):
                raise ValueError("sec_invalid_document_inventory")
        return self

    @property
    def id(self) -> str:
        return digest(canonical(self))


class SecStore:
    def __init__(self, cache: Cache, source_kind: DataKind = "sec_edgar") -> None:
        self.cache = cache
        self.source_kind = source_kind

    def inventory(self, issuer_count: int = 2) -> Acquisition:
        expanded = issuer_count != 2
        ciks = ISSUERS[:issuer_count]
        resolved = [self.cache.discover(cik, expanded=expanded) for cik in ciks]
        filings = tuple(f for _, batch in resolved for f in batch)
        metadata = tuple(
            url for cik in ciks for url in self.cache.issuer_metadata(cik, expanded=expanded)
        )
        artifacts = tuple(self.cache.require(url) for url in (*metadata, *(f.url for f in filings)))
        return Acquisition(
            issuers=tuple(i for i, _ in resolved), filings=filings, artifacts=artifacts
        )

    def prepare(self, path: Path, issuer_count: int = 2) -> Acquisition:
        manifest = self.inventory(issuer_count)
        safe_path(path.parent).mkdir(mode=0o700, parents=True, exist_ok=True)
        _store_once(path, canonical(manifest))
        return manifest

    def _read(self, folder: str, key: str, limit: int = MAX_SNAPSHOT) -> bytes:
        raw = read_file(self.cache.root / folder / key, limit)
        if digest(raw) != key:
            raise DataError("sec_derived_checksum_mismatch")
        return raw

    def stage(
        self, path: Path, on_document: Callable[[Document], None] | None = None
    ) -> tuple[SecSnapshot, int]:
        manifest = Acquisition.model_validate_json(read_file(path, MAX_MANIFEST))
        if manifest != self.inventory(len(manifest.issuers)):
            raise DataError("sec_manifest_mismatch")
        for suffix in ("parsed", "documents", "snapshots"):
            safe_path(self.cache.root / suffix).mkdir(mode=0o700, parents=True, exist_ok=True)
        refs = {a.url: a for a in manifest.artifacts}
        documents = []
        reused = 0
        index = company_index({})
        index_cik = None
        pilot_ciks = ISSUERS[:2]
        for filing in manifest.filings:
            ref = refs[filing.url]
            raw = self.cache.raw(ref)
            periods = manifest.periods(filing.cik)
            scoped = filing.cik not in pilot_ciks or filing.reported not in calendar(filing.cik)
            calendar_key = [p.model_dump(mode="json") for p in periods] if scoped else []
            key = identifier(
                PARSER,
                MAP,
                ref.sha256,
                refs[facts_url(filing.cik)].sha256,
                filing.model_dump(mode="json"),
                *([calendar_key] if scoped else []),
            )
            state = self.cache.root / "documents" / key
            try:
                receipt = Document.model_validate_json(read_file(state, 16384))
                parsed = self.document(receipt)
                if parsed.filing != filing:
                    raise DataError("sec_cached_filing_mismatch")
                reused += 1
            except FileNotFoundError:
                validate_body(ref.url, ref.media, raw)
                if index_cik != filing.cik:
                    cf = refs[facts_url(filing.cik)]
                    index = company_index(company_facts(filing.cik, self.cache.raw(cf)))
                    index_cik = filing.cik
                parsed = parse(filing, raw, ref.sha256, index, periods=periods if scoped else None)
                data = canonical(parsed)
                if len(data) > MAX_SNAPSHOT:
                    raise DataError("sec_parsed_document_too_large") from None
                receipt = Document(
                    accession=filing.accession,
                    asset=ref.sha256,
                    parsed=digest(data),
                    blocks=len(parsed.blocks),
                    facts=len(parsed.facts),
                    issues=parsed.issues,
                )
                _store_once(self.cache.root / "parsed" / receipt.parsed, data)
                _store_once(state, canonical(receipt))
            documents.append(receipt)
            if on_document:
                on_document(receipt)
        snapshot = SecSnapshot(
            acquisition=manifest, source_kind=self.source_kind, documents=tuple(documents)
        )
        _store_once(self.cache.root / "snapshots" / snapshot.id, canonical(snapshot))
        return snapshot, reused

    @property
    def pointer(self) -> Path:
        name = "active" if self.source_kind == "sec_edgar" else "active-synthetic"
        return self.cache.root / name

    def activate(self, snapshot: SecSnapshot) -> None:
        if self.source_kind != snapshot.source_kind:
            raise DataError("sec_snapshot_kind_mismatch")
        self._read("snapshots", snapshot.id)
        _replace(self.pointer, snapshot.id.encode())

    def active(self) -> SecSnapshot:
        pointer = read_file(self.pointer, 64)
        if not len(pointer) == 64 or any(c not in b"0123456789abcdef" for c in pointer):
            raise DataError("sec_invalid_active_pointer")
        snapshot = SecSnapshot.model_validate_json(self._read("snapshots", pointer.decode()))
        if self.source_kind != snapshot.source_kind:
            raise DataError("sec_snapshot_kind_mismatch")
        return snapshot

    def document(self, ref: Document) -> ParsedFiling:
        doc = ParsedFiling.model_validate_json(self._read("parsed", ref.parsed))
        if (doc.filing.accession, doc.asset, len(doc.blocks), len(doc.facts), doc.issues) != (
            ref.accession,
            ref.asset,
            ref.blocks,
            ref.facts,
            ref.issues,
        ):
            raise DataError("sec_parsed_document_mismatch")
        return doc


Availability = Literal["observed", "acceptance_approximation"]


def filing_available(
    filing: SecFiling, artifact: Artifact, cutoff: date, availability: Availability
) -> bool:
    if availability == "observed":
        return artifact.acquired_at.astimezone(EASTERN).date() <= cutoff
    # Acceptance is an explicit proxy. Exclude the acceptance/filing day itself.
    return max(filing.accepted_at.astimezone(EASTERN).date(), filing.filed_on) < cutoff


class Request(Contract):
    cik: CIK
    metric: str
    period: FiscalPeriod
    as_of: date
    currency: str = "USD"
    vintage: Literal["original", "known_as_of"] = "original"
    availability: Availability = "observed"
    comparative_accession: Accession | None = None


class Result(Contract):
    kind: DataKind
    snapshot: Digest
    status: Literal["selected", "gap"]
    reason: (
        Literal[
            "period_mismatch",
            "unavailable_at_cutoff",
            "ambiguous_edition",
            "missing_observation",
            "incompatible_unit",
            "conflicting_observations",
            "missing_evidence",
            "reported_nil",
            "unsupported_metric",
            "unlinked_amendment",
        ]
        | None
    ) = None
    effective_cutoff: date
    vintage: Literal["original", "known_as_of"]
    availability: Availability
    filing: SecFiling | None = None
    source_available_at: None = None
    artifact: Artifact | None = None
    value: Decimal | None = None
    observations: tuple[Fact, ...] = ()
    evidence: tuple[Block, ...] = ()


def _consistent_rounded_fact(rounded: Fact, precise: Fact) -> bool:
    if (
        rounded.company_facts != "different"
        or rounded.status != "conflicting"
        or precise.company_facts != "agree"
        or precise.status != "anchored"
        or not precise.block_id
        or rounded.value is None
        or precise.value is None
        or rounded.value == precise.value
        or rounded.decimals is None
        or rounded.decimals == "INF"
        or precise.decimals is None
        or (rounded.taxonomy, rounded.tag, rounded.context, rounded.numerator, rounded.denominator)
        != (precise.taxonomy, precise.tag, precise.context, precise.numerator, precise.denominator)
    ):
        return False
    decimals = int(rounded.decimals)
    if precise.decimals != "INF" and int(precise.decimals) <= decimals:
        return False
    # Use the declared rounding interval, keeping a boundary tie ambiguous.
    with localcontext() as ctx:
        ctx.prec = 120
        return abs(rounded.value - precise.value) < Decimal(5).scaleb(-decimals - 1)


def select(
    store: SecStore,
    snapshot: SecSnapshot,
    request: Request,
    verify_db: Callable[[str, str, str, tuple[Fact, ...]], None] | None = None,
) -> Result:
    cutoff = min(request.as_of, snapshot.acquisition.coverage_through)
    base = dict(
        kind=snapshot.source_kind,
        snapshot=snapshot.id,
        effective_cutoff=cutoff,
        vintage=request.vintage,
        availability=request.availability,
    )

    def gap(reason: str) -> Result:
        return Result.model_validate(dict(base, status="gap", reason=reason))

    if request.metric not in METRIC_KINDS:
        return gap("unsupported_metric")
    if METRIC_KINDS[request.metric] != request.period.kind:
        return gap("period_mismatch")
    docs = dict(
        zip((f.accession for f in snapshot.acquisition.filings), snapshot.documents, strict=True)
    )
    artifacts = {a.url: a for a in snapshot.acquisition.artifacts}
    filings = [f for f in snapshot.acquisition.filings if f.cik == request.cik]

    def available(filing: SecFiling) -> bool:
        return filing_available(filing, artifacts[filing.url], cutoff, request.availability)

    p = request.period
    if request.comparative_accession:
        originals = [
            f
            for f in filings
            if f.accession == request.comparative_accession and not f.form.endswith("/A")
        ]
    else:
        originals = [
            f
            for f in filings
            if not f.form.endswith("/A")
            and f.reported.end == p.end
            and f.reported.fy == p.fy
            and (f.reported.fp == p.fp or (p.fp == "YTD" and f.form == "10-Q"))
            and (p.kind == "instant" or p.fp == "YTD" or f.reported.start == p.start)
        ]
    if not originals:
        return gap("period_mismatch")
    if len(originals) != 1:
        return gap("ambiguous_edition")
    filing = originals[0]
    if not available(filing):
        return gap("unavailable_at_cutoff")
    if request.vintage == "known_as_of" and any(
        f.form.endswith("/A") and available(f) and f.reported.end == filing.reported.end
        for f in filings
    ):
        return gap("unlinked_amendment")
    try:
        artifact = artifacts[filing.url]
        store.cache.raw(artifact)
        doc = store.document(docs[filing.accession])
        if doc.filing != filing:
            return gap("missing_evidence")
    except (OSError, ValueError):
        return gap("missing_evidence")
    matching = tuple(f for f in doc.facts if f.metric == request.metric)
    if verify_db:
        verify_db(snapshot.id, filing.accession, request.metric, matching)
    periods = snapshot.acquisition.periods(filing.cik)
    facts = tuple(
        f
        for f in matching
        if f.context.consolidated and (f.period or period_for(periods, f.context)) == p
    )
    if not facts:
        return gap("missing_observation")
    facts = tuple(f for f in facts if f.currency == request.currency)
    if not facts:
        return gap("incompatible_unit")
    if any(f.status == "conflicting" for f in facts):
        facts = tuple(f for f in facts if not any(_consistent_rounded_fact(f, p) for p in facts))
    if (
        any(f.status == "conflicting" for f in facts)
        or len({f.value for f in facts if not f.nil}) > 1
    ):
        return gap("conflicting_observations")
    if any(f.nil for f in facts):
        return gap("reported_nil" if all(f.nil for f in facts) else "conflicting_observations")
    anchored = tuple(f for f in facts if f.status == "anchored" and f.block_id)
    by_id = {block.id: block for block in doc.blocks}
    if not anchored or any(f.block_id not in by_id for f in anchored):
        return gap("missing_evidence")
    ids = tuple(dict.fromkeys(f.block_id for f in anchored if f.block_id is not None))
    return Result.model_validate(
        dict(
            base,
            status="selected",
            filing=filing,
            artifact=artifact,
            value=anchored[0].value,
            observations=anchored,
            evidence=tuple(by_id[key] for key in ids),
        )
    )


def report(
    store: SecStore,
    snapshot: SecSnapshot,
    reused: int,
    *,
    on_document: Callable[[ParsedFiling], None] | None = None,
) -> dict[str, object]:
    counts: Counter[str] = Counter()
    metrics: dict[str, Counter[str]] = {}
    parsed_bytes = 0
    for doc in snapshot.documents:
        counts.update(doc.issues)
        parsed_bytes += safe_path(store.cache.root / "parsed" / doc.parsed).stat().st_size
        parsed = store.document(doc)
        if on_document:
            on_document(parsed)
        for fact in parsed.facts:
            if fact.metric and fact.context.consolidated:
                metrics.setdefault(fact.metric, Counter())[fact.status] += 1
    return {
        "kind": snapshot.source_kind,
        "snapshot": snapshot.id,
        "issuers": len(snapshot.acquisition.issuers),
        "filings": len(snapshot.documents),
        "raw_bytes": sum(a.size for a in snapshot.acquisition.artifacts),
        "facts": sum(d.facts for d in snapshot.documents),
        "blocks": sum(d.blocks for d in snapshot.documents),
        "issues": dict(counts),
        "parsed_documents_reused": reused,
        "parsed_bytes": parsed_bytes,
        "mapped_consolidated_coverage": {m: dict(statuses) for m, statuses in metrics.items()},
    }
