import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from financial_cases import AMENDMENT, BUNDLE, change_asset, copy_bundle, request

from cpai.cli import main
from cpai.data.models import DataError
from cpai.data.postgres import PostgresFixtureStore, _run, fixture_insert
from cpai.data.selection import SelectedFact, select_fact
from cpai.data.store import FixtureStore

pytestmark = pytest.mark.skipif(
    os.environ.get("CPAI_TEST_POSTGRES") != "1", reason="run the project-only make test-db gate"
)

CORPUS = "repeat('9',64)::cpai.digest"
SOURCE = BUNDLE / "manifest.json"


@pytest.fixture
def database(tmp_path: Path) -> tuple[FixtureStore, PostgresFixtureStore]:
    local = FixtureStore(tmp_path / "store")
    local.import_bundle(SOURCE)
    db = PostgresFixtureStore(local)
    db.import_bundle(SOURCE)
    return local, db


@pytest.mark.parametrize(
    ("vintage", "cutoff", "amount", "accession"),
    [
        ("original", date(2025, 5, 31), 120000000, "9900000001-25-000002"),
        ("known_as_of", date(2025, 4, 1), 120000000, "9900000001-25-000002"),
        ("known_as_of", date(2025, 4, 2), 132000000, "9900000001-25-000003"),
    ],
)
def test_db_vintage_cell_and_exact_decimal(
    database: tuple[FixtureStore, PostgresFixtureStore],
    vintage: str,
    cutoff: date,
    amount: int,
    accession: str,
) -> None:
    local, db = database
    terms = request(vintage=vintage, as_of=cutoff)
    from_db = select_fact(local, db.active(), terms)
    assert from_db == select_fact(local, local.active(), terms)
    assert isinstance(from_db, SelectedFact)
    assert (from_db.value, from_db.accession) == (Decimal(amount), accession)
    assert from_db.observations[0].source.row == 2
    assert from_db.observations[0].source.column == "reported"


def test_db_idempotent_concurrent_reimport(
    database: tuple[FixtureStore, PostgresFixtureStore],
) -> None:
    local, db = database
    original = local.active()
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(db.persist, (original, original)))
    assert results == [False, False]
    assert db.active() == original
    assert _run("cpai_query", "SELECT count(*) FROM cpai.active_observations;") == "15"


def test_db_replacement_is_transactional(
    database: tuple[FixtureStore, PostgresFixtureStore],
    tmp_path: Path,
) -> None:
    local, db = database
    original = db.active()
    path = copy_bundle(tmp_path)
    raw = (path.parent / AMENDMENT).read_bytes()
    change_asset(path, AMENDMENT, raw.replace(b",132\n", b",135\n"))
    replacement, _ = local.stage_bundle(path)
    insert = fixture_insert(replacement)

    # The client disconnects at EOF with its transaction still open, forcing rollback.
    assert _run("cpai_ingest", f"BEGIN; {insert}") in {"t", "f"}
    assert db.active() == original
    assert _run("cpai_ingest", f"BEGIN; {insert} ROLLBACK;") in {"t", "f"}
    assert db.active() == original
    try:
        db.persist(replacement)
        assert db.active() == replacement
        amended = select_fact(local, db.active(), request(vintage="known_as_of"))
        assert isinstance(amended, SelectedFact) and amended.value == Decimal(135000000)
        assert local.active() == original
    finally:
        db.persist(original)


def test_db_refuses_incomplete_corpus(database: tuple[FixtureStore, PostgresFixtureStore]) -> None:
    _, db = database
    original = db.active()
    with pytest.raises(DataError, match="database_command_failed"):
        _run(
            "cpai_ingest",
            f"""
            BEGIN;
            INSERT INTO cpai.corpus(id,manifest_digest,parser_version,metric_map_version,
                coverage_through,expected_issuers,expected_filings)
            VALUES ({CORPUS}, repeat('9',64), 'fixture', 'fixture', '2025-05-31', 1, 1);
            SELECT cpai.activate({CORPUS});
            COMMIT;
        """,
        )
    assert db.active() == original


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM cpai.observation;",
        "SELECT id FROM cpai.corpus;",
        "CREATE TABLE cpai.denied_probe(id integer);",
        "CREATE TABLE public.cpai_denied_probe(id integer);",
        "CREATE SCHEMA cpai_denied_probe;",
        "SET ROLE cpai_writer;",
    ],
)
def test_db_reader_acl(sql: str) -> None:
    with pytest.raises(DataError, match="database_command_failed"):
        _run("cpai_query", f"BEGIN; {sql} ROLLBACK;")


def test_db_cli_parity(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["ingest", "--backend", "postgres", "--manifest", str(SOURCE), "--offline"]) == 0
    assert json.loads(capsys.readouterr().out)["observations"] == 15
    for vintage, cutoff, raw, accession in (
        ("original", "2025-05-31", "120", "9900000001-25-000002"),
        ("known_as_of", "2025-04-01", "120", "9900000001-25-000002"),
        ("known_as_of", "2025-04-02", "132", "9900000001-25-000003"),
    ):
        args = [
            "fact",
            "--cik",
            "9900000001",
            "--metric",
            "revenue",
            "--start",
            "2024-01-01",
            "--end",
            "2024-12-31",
            "--fy",
            "2024",
            "--fp",
            "FY",
            "--vintage",
            vintage,
            "--as-of",
            cutoff,
        ]
        assert main(args) == 0
        offline = json.loads(capsys.readouterr().out)
        assert main([*args, "--backend", "postgres"]) == 0
        actual = json.loads(capsys.readouterr().out)
        assert actual == offline
        assert Decimal(actual["value"]) == Decimal(raw) * 1000000
        assert actual["accession"] == accession
        obs = actual["observations"][0]
        assert (obs["source"]["row"], obs["source"]["column"], obs["raw"]) == (2, "reported", raw)
