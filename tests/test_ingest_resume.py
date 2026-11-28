import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest
from financial_cases import AMENDMENT, BUNDLE, change_asset, copy_bundle, metadata, request

from cpai.data.models import DataError
from cpai.data.selection import SelectedFact, select_fact
from cpai.data.store import FixtureStore


def test_duplicate_reordered_import_is_idempotent(tmp_path: Path) -> None:
    path = copy_bundle(tmp_path)
    store = FixtureStore(tmp_path / "store")
    first = store.import_bundle(path)
    manifest = metadata(path)
    manifest["filings"].reverse()
    manifest["issuers"].reverse()
    path.write_text(json.dumps(manifest))
    second = store.import_bundle(path)
    assert (first.snapshot, first.observations) == (second.snapshot, second.observations)
    assert (first.staged, second.staged, second.reused) == (5, 0, 5)
    assert len(list((store.root / "assets").iterdir())) == 5
    assert len(list((store.root / "snapshots").iterdir())) == 1


def test_crash_resume_and_read_through_activation(tmp_path: Path) -> None:
    path = copy_bundle(tmp_path)
    store = FixtureStore(tmp_path / "store")
    first = store.import_bundle(path)
    pinned = store.active()
    data = (path.parent / AMENDMENT).read_bytes().replace(b",132\n", b",135\n")
    change_asset(path, AMENDMENT, data)
    # Exit after the third durable asset, which is the new amendment. Skip normal cleanup.
    program = """
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path('tests').resolve()))
from offline_guard import install, blocked
install()
from cpai.data.store import FixtureStore
def crash(n):
    if n == 3:
        assert not blocked
        os._exit(73)
FixtureStore(Path(sys.argv[1])).import_bundle(Path(sys.argv[2]), on_staged=crash)
"""
    child = subprocess.run(
        [sys.executable, "-I", "-c", program, str(store.root), str(path)], timeout=10, check=False
    )
    assert child.returncode == 73
    assert store.active().id == first.snapshot
    assert len(list((store.root / "assets").iterdir())) == 6
    paused, release = Event(), Event()

    def checkpoint(n: int) -> None:
        if n == 5:
            paused.set()
            assert release.wait(5)

    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(store.import_bundle, path, on_staged=checkpoint)
        try:
            assert paused.wait(5)
            reader = FixtureStore(store.root)
            prior = select_fact(reader, reader.active(), request(vintage="known_as_of"))
            assert isinstance(prior, SelectedFact) and prior.value == 132000000
        finally:
            release.set()
        resumed = job.result(timeout=5)
    assert resumed.snapshot != first.snapshot and resumed.snapshot == store.active().id
    assert (resumed.staged, resumed.reused, resumed.observations) == (0, 5, 15)
    latest = select_fact(store, store.active(), request(vintage="known_as_of"))
    old = select_fact(store, pinned, request(vintage="known_as_of"))
    assert isinstance(latest, SelectedFact) and latest.value == 135000000
    assert isinstance(old, SelectedFact) and old.value == 132000000
    assert store.import_bundle(path).snapshot == resumed.snapshot


@pytest.mark.parametrize(
    "damage",
    ["checksum", "missing", "edition", "currency", "invalid_decimal", "period", "units", "symlink"],
)
def test_bad_replacement_preserves_active(tmp_path: Path, damage: str) -> None:
    path = copy_bundle(tmp_path)
    store = FixtureStore(tmp_path / "store")
    before = store.import_bundle(path)
    file = path.parent / AMENDMENT
    original = file.read_bytes()
    if damage == "checksum":
        file.write_bytes(original.replace(b"132", b"135"))
    elif damage == "missing":
        file.unlink()
    elif damage == "symlink":
        file.unlink()
        file.symlink_to((BUNDLE / AMENDMENT).resolve())
    else:
        old, new = {
            "edition": (b"25-000003", b"25-000009"),
            "currency": (b",USD,", b",,"),
            "invalid_decimal": (b",132\n", b",NaN\n"),
            "period": (b"2024-12-31", b"2023-12-31"),
            "units": (b",monetary,USD", b",shares,USD"),
        }[damage]
        change_asset(path, AMENDMENT, original.replace(old, new))
    with pytest.raises((DataError, FileNotFoundError)):
        store.import_bundle(path)
    assert store.active().id == before.snapshot
    assert len(list((store.root / "snapshots").iterdir())) == 1


def test_corrupt_published_snapshot_is_detected(tmp_path: Path) -> None:
    store = FixtureStore(tmp_path / "store")
    result = store.import_bundle(BUNDLE / "manifest.json")
    (store.root / "snapshots" / result.snapshot).write_bytes(b"{}")
    with pytest.raises(DataError, match="snapshot_checksum_mismatch"):
        store.active()
    with pytest.raises(DataError, match="immutable_object_corrupt"):
        store.import_bundle(BUNDLE / "manifest.json")
