import csv
import json
from datetime import date
from decimal import Decimal, localcontext
from pathlib import Path

import pytest
from financial_cases import (
    AMENDED,
    ANNUAL,
    BUNDLE,
    FY,
    ORIGINAL,
    change_asset,
    copy_bundle,
    metadata,
    request,
)
from pydantic import ValidationError

from cpai.cli import main
from cpai.data.models import DataError, FiscalPeriod, Snapshot
from cpai.data.selection import DataGap, SelectedFact, select_fact
from cpai.data.store import FixtureStore


@pytest.fixture
def loaded(tmp_path: Path) -> tuple[FixtureStore, Snapshot]:
    store = FixtureStore(tmp_path / "store")
    store.import_bundle(BUNDLE / "manifest.json")
    return store, store.active()


@pytest.mark.parametrize(
    ("vintage", "cutoff", "edition", "value", "raw"),
    [
        ("original", date(2025, 5, 31), ORIGINAL, "120000000", "120"),
        ("known_as_of", date(2025, 4, 1), ORIGINAL, "120000000", "120"),
        ("known_as_of", date(2025, 4, 2), AMENDED, "132000000", "132"),
    ],
)
def test_public_availability_and_exact_cell(
    loaded: tuple[FixtureStore, Snapshot],
    vintage: str,
    cutoff: date,
    edition: str,
    value: str,
    raw: str,
) -> None:
    store, snapshot = loaded
    result = select_fact(store, snapshot, request(vintage=vintage, as_of=cutoff))
    assert isinstance(result, SelectedFact)
    assert result.value == Decimal(value) and result.accession == edition
    (obs,) = result.observations
    assert obs.raw == raw and obs.scale == 6 and obs.decimals == -6 and obs.source.row == 2
    with (BUNDLE / result.asset).open(newline="") as stream:
        cell = list(csv.DictReader(stream))[obs.source.row - 2]
    assert (cell["accession"], cell["concept"], cell[obs.source.column]) == (
        edition,
        "cpai:Revenue",
        raw,
    )
    assert result.cell_ids == (obs.source.id,) and result.observation_ids == (obs.id,)


def test_original_and_amended_ids_differ(loaded: tuple[FixtureStore, Snapshot]) -> None:
    store, snapshot = loaded
    early = select_fact(store, snapshot, request())
    late = select_fact(store, snapshot, request(vintage="known_as_of"))
    assert isinstance(early, SelectedFact) and isinstance(late, SelectedFact)
    assert early.snapshot == late.snapshot and early.cell_ids != late.cell_ids
    assert early.observation_ids != late.observation_ids


def test_amendment_only_changes_reported_metric(loaded: tuple[FixtureStore, Snapshot]) -> None:
    store, snapshot = loaded
    result = select_fact(store, snapshot, request(metric="operating_income", vintage="known_as_of"))
    assert isinstance(result, SelectedFact) and result.value == Decimal("-5000000")
    assert result.accession == ORIGINAL


def test_coverage_and_first_release(loaded: tuple[FixtureStore, Snapshot]) -> None:
    store, snapshot = loaded
    future = select_fact(store, snapshot, request(as_of=date(2026, 1, 1)))
    assert isinstance(future, SelectedFact) and future.effective_cutoff == date(2025, 5, 31)
    prior = select_fact(store, snapshot, request(as_of=date(2023, 1, 1)))
    assert isinstance(prior, DataGap) and prior.reason == "unavailable_at_cutoff"


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"currency": "EUR"}, "incompatible_unit"),
        ({"unit": "shares", "currency": None}, "incompatible_unit"),
        ({"period": FY.model_copy(update={"start": date(2024, 2, 1)})}, "period_mismatch"),
        ({"metric": "cash"}, "period_mismatch"),
    ],
)
def test_rejected_contexts(
    loaded: tuple[FixtureStore, Snapshot], changes: dict[str, object], reason: str
) -> None:
    store, snapshot = loaded
    result = select_fact(store, snapshot, request(**changes))
    assert isinstance(result, DataGap) and result.reason == reason


def test_quarter_and_ytd_have_distinct_sources(loaded: tuple[FixtureStore, Snapshot]) -> None:
    store, snapshot = loaded
    for start, fp, expected in [
        (date(2024, 7, 1), "Q3", "35000000"),
        (date(2024, 1, 1), "YTD", "90000000"),
    ]:
        period = FiscalPeriod.model_validate(
            dict(kind="duration", start=start, end=date(2024, 9, 30), fy=2024, fp=fp)
        )
        result = select_fact(store, snapshot, request(period=period))
        assert isinstance(result, SelectedFact) and result.value == Decimal(expected)


def test_second_fiscal_calendar_nil_and_precision(loaded: tuple[FixtureStore, Snapshot]) -> None:
    store, snapshot = loaded
    period = FiscalPeriod(
        kind="duration", start=date(2023, 1, 29), end=date(2024, 2, 3), fy=2024, fp="FY"
    )
    assert period.start and (period.end - period.start).days + 1 == 53 * 7
    result = select_fact(store, snapshot, request(cik="9900000002", currency="EUR", period=period))
    assert isinstance(result, SelectedFact) and result.value == Decimal("98765430")
    missing = select_fact(
        store,
        snapshot,
        request(cik="9900000002", metric="operating_income", currency="EUR", period=period),
    )
    assert isinstance(missing, DataGap) and missing.reason == "reported_nil"
    zero = select_fact(store, snapshot, request(metric="research_development"))
    assert isinstance(zero, SelectedFact) and zero.value == 0


def test_instant_and_exact_large_number(loaded: tuple[FixtureStore, Snapshot]) -> None:
    store, snapshot = loaded
    period = FiscalPeriod(kind="instant", start=None, end=FY.end, fy=2024, fp="FY")
    with localcontext() as context:
        context.prec = 4
        shares = select_fact(
            store,
            snapshot,
            request(period=period, metric="shares_outstanding", unit="shares", currency=None),
        )
        assert isinstance(shares, SelectedFact) and shares.value == Decimal("9007199254740993")
    with pytest.raises(ValidationError):
        FiscalPeriod(kind="instant", start=FY.end, end=FY.end, fp="FY", fy=2024)


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("agree", "selected"),
        ("conflict", "conflicting_observations"),
        ("currency", "incompatible_unit"),
        ("segment", "missing_observation"),
    ],
)
def test_multiple_contexts_are_explicit(tmp_path: Path, mode: str, expected: str) -> None:
    path = copy_bundle(tmp_path)
    data = (path.parent / ANNUAL).read_bytes()
    row = data.splitlines(keepends=True)[1]
    if mode == "segment":
        data = data.replace(row, row.replace(b"consolidated", b"segment:hardware"))
    else:
        new = row.replace(b",120\n", b",121\n") if mode == "conflict" else row
        data += new.replace(b",USD,", b",EUR,") if mode == "currency" else new
    change_asset(path, ANNUAL, data)
    store = FixtureStore(tmp_path / "store")
    store.import_bundle(path)
    result = select_fact(store, store.active(), request())
    if expected == "selected":
        assert isinstance(result, SelectedFact) and len(set(result.cell_ids)) == 2
    else:
        assert isinstance(result, DataGap) and result.reason == expected


@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_missing_amended_evidence_returns_gap(
    loaded: tuple[FixtureStore, Snapshot], damage: str
) -> None:
    store, snapshot = loaded
    asset = next(f for f in snapshot.manifest.filings if f.accession == AMENDED)
    staged = store.root / "assets" / asset.sha256
    if damage == "missing":
        staged.unlink()
    else:
        staged.write_bytes(b"damaged")
    result = select_fact(store, snapshot, request(vintage="known_as_of"))
    assert isinstance(result, DataGap) and result.reason == "missing_evidence"


@pytest.mark.parametrize(
    "change",
    [
        "duplicate",
        "dropped",
        "orphan",
        "naive_time",
        "traversal",
        "unknown",
        "period",
        "wrong_parent",
        "future",
        "duplicate_key",
    ],
)
def test_invalid_manifest(tmp_path: Path, change: str) -> None:
    path = copy_bundle(tmp_path)
    manifest = metadata(path)
    f = manifest["filings"][2]
    if change == "duplicate":
        manifest["filings"][1] = f
    elif change == "dropped":
        manifest["filings"].pop()
    elif change == "orphan":
        f["cik"] = "9999999999"
    elif change == "naive_time":
        f["available_at"] = "2025-04-02T08:00:00"
    elif change == "traversal":
        f["asset"] = "../cpai-other.csv"
    elif change == "unknown":
        f["unknown"] = 1
    elif change == "period":
        f["reported"]["kind"] = "instant"
    elif change == "wrong_parent":
        f["amends"] = manifest["filings"][3]["accession"]
    elif change == "future":
        manifest["coverage_through"] = "2025-01-01"
    text = json.dumps(manifest)
    if change == "duplicate_key":
        text = text.replace('"version": 1', '"version": 2,"version": 1')
    path.write_text(text)
    with pytest.raises(DataError, match="invalid_manifest"):
        FixtureStore(tmp_path / "store").import_bundle(path)


def test_cli_ingest_and_fact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    base = tmp_path / "fixtures"
    base.mkdir()
    copy_bundle(base)
    monkeypatch.chdir(tmp_path)
    assert main(["ingest", "--manifest", "fixtures/bundle/manifest.json", "--offline"]) == 0
    assert json.loads(capsys.readouterr().out)["observations"] == 15
    assert (
        main(
            [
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
                "--as-of",
                "2025-05-01",
                "--vintage",
                "known_as_of",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["accession"] == AMENDED


def test_snapshot_contract_requires_every_distinct_source_cell(
    loaded: tuple[FixtureStore, Snapshot],
) -> None:
    _, snapshot = loaded
    with pytest.raises(ValidationError, match="incomplete_snapshot"):
        Snapshot(manifest=snapshot.manifest, observations=snapshot.observations[1:])
    with pytest.raises(ValidationError, match="invalid_snapshot_cell"):
        Snapshot(
            manifest=snapshot.manifest,
            observations=(*snapshot.observations[1:], snapshot.observations[-1]),
        )
