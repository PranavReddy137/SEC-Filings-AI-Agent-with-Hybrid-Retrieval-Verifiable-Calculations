import os
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from sec_cases import APPLE, STAMP, fill

from cpai.data.models import DataError
from cpai.data.postgres import _run
from cpai.sec.acquire import Cache
from cpai.sec.corpus import Request, select
from cpai.sec.postgres import active, document_sql, persist, registration_sql, verify_facts
from cpai.sec.scope import calendar

pytestmark = pytest.mark.skipif(
    os.environ.get("CPAI_TEST_POSTGRES") != "1", reason="run the project-only make test-db gate"
)


def test_sec_db_partial_recovery_and_idempotency(tmp_path: Path) -> None:
    store = fill(Cache(tmp_path / "raw"))
    path = tmp_path / "pilot.json"
    store.prepare(path)
    snapshot, _ = store.stage(path)
    assert persist(store, snapshot) in (0, 16)
    assert active("synthetic_sec_fixture") == snapshot
    assert (
        _run(
            "cpai_query",
            f"SELECT count(*) FROM cpai.active_sec_snapshot WHERE id='{snapshot.id}' "
            "AND source_kind='sec_edgar';",
        )
        == "0"
    )
    assert persist(store, snapshot) == 0
    assert (
        _run(
            "cpai_query",
            "SELECT count(*) FROM cpai.active_sec_document "
            "WHERE source_kind='synthetic_sec_fixture';",
        )
        == "16"
    )

    later = snapshot.acquisition.model_copy(
        update={
            "artifacts": tuple(
                a.model_copy(update={"acquired_at": a.acquired_at + timedelta(seconds=5)})
                for a in snapshot.acquisition.artifacts
            )
        }
    )
    replacement = snapshot.model_copy(update={"acquisition": later})
    assert replacement.id != snapshot.id
    _run("cpai_ingest", registration_sql(replacement))
    first = replacement.documents[0]
    sql = document_sql(store, replacement, first.accession)
    assert _run("cpai_ingest", f"BEGIN; {sql}") in {"t", "f"}
    assert active("synthetic_sec_fixture") == snapshot
    _run("cpai_ingest", sql)
    assert active("synthetic_sec_fixture") == snapshot

    if _run("cpai_migrator", f"SELECT sealed FROM cpai.corpus WHERE id='{replacement.id}';") == "f":
        with pytest.raises(DataError, match="database_command_failed"):
            _run("cpai_ingest", f"SELECT cpai.activate_sec('{replacement.id}');")
        assert active("synthetic_sec_fixture") == snapshot

    assert persist(store, replacement) in (0, 15)
    assert active("synthetic_sec_fixture") == replacement
    request = Request(cik=APPLE, metric="revenue", period=calendar(APPLE)[3], as_of=STAMP.date())
    result = select(store, active("synthetic_sec_fixture"), request, verify_facts)
    assert result == select(store, replacement, request)
    assert result.value == Decimal(1234000000)
    assert result.artifact and result.observations[0].block_id and result.filing
    with pytest.raises(DataError, match="sec_database_fact_mismatch"):
        verify_facts(replacement.id, result.filing.accession, request.metric, ())


@pytest.mark.parametrize(
    ("role", "statement"),
    [
        ("cpai_query", "SELECT * FROM cpai.sec_fact"),
        ("cpai_query", "SELECT * FROM cpai.sec_document"),
        ("cpai_query", "SELECT cpai.activate_sec(repeat('a',64))"),
        ("cpai_ingest", "UPDATE cpai.sec_fact SET fact = '{}'::jsonb"),
        ("cpai_ingest", "DELETE FROM cpai.sec_document"),
    ],
)
def test_sec_db_role_restrictions(role: str, statement: str) -> None:
    with pytest.raises(DataError, match="database_command_failed"):
        _run(
            "cpai_query" if role == "cpai_query" else "cpai_ingest",
            f"BEGIN; {statement}; ROLLBACK;",
        )
