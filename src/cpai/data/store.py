import csv
import io
import json
import os
import re
import stat
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from cpai.contracts import Contract
from cpai.data.models import (
    CONCEPTS,
    DataError,
    Filing,
    Manifest,
    Observation,
    Snapshot,
    canonical,
    digest,
    identifier,
)

COLUMNS = (
    "cik",
    "accession",
    "concept",
    "kind",
    "start",
    "end",
    "fy",
    "fp",
    "scope",
    "unit",
    "currency",
    "scale",
    "decimals",
    "reported",
)
TAGS = {concept.tag: metric for metric, concept in CONCEPTS.items()}
MAX_SNAPSHOT = 64 * 1024 * 1024


def _unique_keys(items: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(items)
    if len(result) != len(items):
        raise DataError("duplicate_json_key")
    return result


def safe_path(path: Path) -> Path:
    # Never traverse symlink components in the fixture inputs or the private store.
    if ".." in path.parts or any(p.is_symlink() for p in (path, *path.parents)):
        raise DataError("unsafe_path")
    return path


def read_file(path: Path, limit: int) -> bytes:
    safe_path(path)
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise DataError("invalid_file")
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise DataError("invalid_file")
    return data


def parse_manifest(path: Path) -> Manifest:
    data = read_file(path, 256 * 1024)
    try:
        json.loads(data, object_pairs_hook=_unique_keys)
        manifest = Manifest.model_validate_json(data)
    except (ValueError, RecursionError) as exc:
        raise DataError("invalid_manifest") from exc
    return manifest.model_copy(
        update={
            "issuers": tuple(sorted(manifest.issuers, key=lambda i: i.cik)),
            "filings": tuple(sorted(manifest.filings, key=lambda f: f.accession)),
        }
    )


def parse_rows(filing: Filing, data: bytes) -> tuple[Observation, ...]:
    if digest(data) != filing.sha256 or len(data) != filing.size:
        raise DataError("asset_checksum_mismatch")
    try:
        reader = csv.reader(io.StringIO(data.decode("utf-8"), newline=""), strict=True)
        if tuple(next(reader, [])) != COLUMNS:
            raise DataError("invalid_table_header")
        facts = []
        for row, fields in enumerate(reader, 2):
            record = dict(zip(COLUMNS, fields, strict=True))
            if (record["cik"], record["accession"]) != (filing.cik, filing.accession):
                raise DataError("source_edition_mismatch")
            if any(
                not re.fullmatch(r"-?[0-9]{1,4}", record[k]) for k in ("fy", "scale", "decimals")
            ):
                raise DataError("invalid_table_integer")
            fact = Observation.model_validate_json(
                json.dumps(
                    {
                        "cik": filing.cik,
                        "metric": TAGS[record["concept"]],
                        "period": {
                            "kind": record["kind"],
                            "start": record["start"] or None,
                            "end": record["end"],
                            "fy": int(record["fy"]),
                            "fp": record["fp"],
                        },
                        "scope": record["scope"],
                        "unit": record["unit"],
                        "currency": record["currency"] or None,
                        "raw": record["reported"],
                        "scale": int(record["scale"]),
                        "decimals": int(record["decimals"]),
                        "source": {
                            "accession": filing.accession,
                            "asset_digest": filing.sha256,
                            "row": row,
                            "row_digest": identifier("cpai-table-row-v1", fields),
                        },
                    }
                )
            )
            period = fact.period
            if period.end != filing.reported.end or period.fy != filing.reported.fy:
                raise DataError("source_period_mismatch")
            if period.fp == "YTD":
                if (
                    filing.form.startswith("10-K")
                    or period.start is None
                    or filing.reported.start is None
                    or period.start > filing.reported.start
                ):
                    raise DataError("source_period_mismatch")
            elif period.fp != filing.reported.fp or (
                period.kind == "duration" and period.start != filing.reported.start
            ):
                raise DataError("source_period_mismatch")
            facts.append(fact)
        if len(facts) != filing.row_count:
            raise DataError("row_count_mismatch")
        return tuple(facts)
    except DataError:
        raise
    except (csv.Error, ValueError, KeyError) as exc:
        raise DataError("invalid_table_row") from exc


@contextmanager
def _temporary(dir_path: Path, data: bytes) -> Iterator[Path]:
    with tempfile.NamedTemporaryFile(dir=dir_path, prefix=".cpai-", delete=False) as tmp:
        path = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
            yield path
        finally:
            path.unlink(missing_ok=True)


def _sync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _store_once(path: Path, data: bytes) -> bool:
    safe_path(path)
    if not path.exists():
        with _temporary(path.parent, data) as tmp:
            try:
                os.link(tmp, path)
            except FileExistsError:
                pass  # A concurrent writer won. Check its exact bytes below.
            else:
                _sync_dir(path.parent)
                return True
    if read_file(path, len(data)) != data:
        raise DataError("immutable_object_corrupt")
    return False


class ImportReport(Contract):
    kind: Literal["synthetic_fixture"] = "synthetic_fixture"
    snapshot: str
    issuers: int
    filings: int
    observations: int
    staged: int
    reused: int


class FixtureStore:
    def __init__(self, root: Path) -> None:
        self.root = safe_path(root)

    def import_bundle(
        self, path: Path, *, on_staged: Callable[[int], None] | None = None
    ) -> ImportReport:
        _, report = self.stage_bundle(path, on_staged=on_staged)
        # Readers pin the digest from one read. Every published digest already exists in full.
        pointer = safe_path(self.root / "active")
        with _temporary(self.root, report.snapshot.encode("ascii")) as tmp:
            os.replace(tmp, pointer)
            _sync_dir(self.root)
        return report

    def stage_bundle(
        self, path: Path, *, on_staged: Callable[[int], None] | None = None
    ) -> tuple[Snapshot, ImportReport]:
        manifest = parse_manifest(path)
        for directory in (self.root / "assets", self.root / "snapshots"):
            safe_path(directory).mkdir(mode=0o700, parents=True, exist_ok=True)
        staged = 0
        facts: list[Observation] = []
        for n, filing in enumerate(manifest.filings, 1):
            data = read_file(path.parent / filing.asset, filing.size)
            if len(data) != filing.size or digest(data) != filing.sha256:
                raise DataError("asset_checksum_mismatch")
            staged += _store_once(self.root / "assets" / filing.sha256, data)
            if on_staged:
                on_staged(n)
        for filing in manifest.filings:
            facts.extend(self.rows(filing))
        snapshot = Snapshot(manifest=manifest, observations=tuple(facts))
        data = canonical(snapshot)
        if len(data) > MAX_SNAPSHOT:
            raise DataError("snapshot_too_large")
        key = digest(data)
        _store_once(self.root / "snapshots" / key, data)
        return snapshot, ImportReport(
            snapshot=key,
            issuers=len(manifest.issuers),
            filings=len(manifest.filings),
            observations=len(facts),
            staged=staged,
            reused=len(manifest.filings) - staged,
        )

    def active(self) -> Snapshot:
        key = read_file(self.root / "active", 64).decode("ascii")
        if not re.fullmatch("[0-9a-f]{64}", key):
            raise DataError("invalid_snapshot_pointer")
        data = read_file(self.root / "snapshots" / key, MAX_SNAPSHOT)
        if digest(data) != key:
            raise DataError("snapshot_checksum_mismatch")
        return Snapshot.model_validate_json(data)

    def rows(self, filing: Filing) -> tuple[Observation, ...]:
        return parse_rows(filing, read_file(self.root / "assets" / filing.sha256, filing.size))
