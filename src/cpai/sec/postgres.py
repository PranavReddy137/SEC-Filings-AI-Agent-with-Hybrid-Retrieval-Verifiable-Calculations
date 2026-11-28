"""PostgreSQL persistence for SEC filing evidence using the existing private DB runtime."""

import json
from decimal import Decimal

from cpai.contracts import Contract
from cpai.data.models import DataError, Digest, canonical, digest
from cpai.data.postgres import _run
from cpai.data.store import MAX_SNAPSHOT
from cpai.sec.corpus import DataKind, SecSnapshot, SecStore
from cpai.sec.facts import Fact


def _json(data: bytes) -> str:
    if len(data) > MAX_SNAPSHOT:
        raise DataError("sec_database_payload_too_large")
    return f"convert_from(decode('{data.hex()}', 'hex'), 'UTF8')::jsonb"


def registration_sql(snapshot: SecSnapshot) -> str:
    return f"SELECT cpai.open_sec('{snapshot.id}', {_json(canonical(snapshot))});"


def document_sql(store: SecStore, snapshot: SecSnapshot, accession: str) -> str:
    ref = next(d for d in snapshot.documents if d.accession == accession)
    doc = store.document(ref)
    payload = json.dumps(
        [f.model_dump(mode="json") for f in doc.facts], separators=(",", ":")
    ).encode()
    return f"SELECT cpai.stage_sec('{snapshot.id}', {_json(canonical(ref))}, {_json(payload)});"


def stage(store: SecStore, snapshot: SecSnapshot) -> int:
    _run("cpai_ingest", registration_sql(snapshot))
    staged = 0
    for ref in snapshot.documents:
        sql = document_sql(store, snapshot, ref.accession)
        staged += _run("cpai_ingest", sql) == "t"
    return staged


def activate(snapshot: SecSnapshot) -> None:
    _run("cpai_ingest", f"SELECT cpai.activate_sec('{snapshot.id}');")


def persist(store: SecStore, snapshot: SecSnapshot) -> int:
    staged = stage(store, snapshot)
    activate(snapshot)
    return staged


class Active(Contract):
    id: Digest
    manifest: SecSnapshot
    source_kind: DataKind


def active(source_kind: DataKind = "sec_edgar") -> SecSnapshot:
    scope = _json(json.dumps(source_kind).encode())
    raw = _run(
        "cpai_query",
        "SELECT row_to_json(s) FROM cpai.active_sec_snapshot s "
        f"WHERE source_kind = {scope}#>>'{{}}';",
    )
    if not raw:
        raise DataError("sec_database_no_active_snapshot")
    if len(raw) > 1024 * 1024:
        raise DataError("sec_database_snapshot_too_large")
    row = Active.model_validate_json(raw)
    if row.id != digest(canonical(row.manifest)) or row.source_kind != row.manifest.source_kind:
        raise DataError("sec_database_snapshot_mismatch")
    return row.manifest


def verify_facts(corpus: str, accession: str, metric: str, expected: tuple[Fact, ...]) -> None:
    # Only hex encodings from pinned, validated data enter the fixed query.
    request = _json(json.dumps([corpus, accession, metric]).encode())
    result = _run(
        "cpai_query",
        f"""
        WITH request AS (SELECT {request} AS args)
        SELECT jsonb_build_object('document', d.accession, 'facts', COALESCE((
            SELECT jsonb_agg(jsonb_build_object('fact',f.fact,'amount',f.amount::text)
                             ORDER BY f.ordinal)
            FROM cpai.active_sec_fact f
            WHERE f.corpus = d.corpus AND f.accession = d.accession AND f.metric = request.args->>2
        ), '[]'::jsonb))
        FROM cpai.active_sec_document d, request
        WHERE d.corpus = request.args->>0 AND d.accession = request.args->>1;
    """,
    )
    if not result or len(result) > MAX_SNAPSHOT:
        raise DataError("sec_database_document_unavailable")
    rows = json.loads(result)["facts"]
    if len(rows) != len(expected):
        raise DataError("sec_database_fact_mismatch")
    for row, wanted in zip(rows, expected, strict=True):
        actual = Fact.model_validate_json(json.dumps(row["fact"]))
        amount = Decimal(row["amount"]) if row["amount"] is not None else None
        if actual != wanted or amount != wanted.value:
            raise DataError("sec_database_fact_mismatch")
