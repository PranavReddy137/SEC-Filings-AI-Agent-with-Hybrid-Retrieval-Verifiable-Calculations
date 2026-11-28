"""Bounded psql adapter for the private synthetic corpus database."""

import json
import os
import shutil
import stat
import subprocess
from decimal import Decimal
from pathlib import Path
from typing import Literal

from cpai.contracts import Contract
from cpai.data.models import (
    CONCEPTS,
    DataError,
    Digest,
    Filing,
    Manifest,
    Observation,
    Snapshot,
    canonical,
    digest,
    identifier,
)
from cpai.data.store import MAX_SNAPSHOT, FixtureStore, ImportReport, safe_path

DbRole = Literal["cpai_ingest", "cpai_query", "cpai_migrator"]


class _FactRow(Contract):
    id: Digest
    cell_id: Digest
    value: str | None
    observation: Observation


class _ActiveFixture(Contract):
    id: Digest
    manifest_digest: Digest
    manifest: Manifest
    parser_version: Literal["cpai-financial-csv-v1"]
    metric_map_version: Literal["cpai-synthetic-concepts-v1"]
    filings: tuple[Filing, ...]
    facts: tuple[_FactRow, ...]

    def to_snapshot(self) -> Snapshot:
        if self.filings != self.manifest.filings:
            raise DataError("database_filing_mismatch")
        if digest(canonical(self.manifest)) != self.manifest_digest:
            raise DataError("database_manifest_mismatch")
        observations = []
        for row in self.facts:
            obs = row.observation
            value = Decimal(row.value) if row.value is not None else None
            if (row.id, row.cell_id, value) != (obs.id, obs.source.id, obs.value):
                raise DataError("database_fact_mismatch")
            observations.append(obs)
        snapshot = Snapshot(
            manifest=self.manifest,
            parser_version=self.parser_version,
            concept_map=self.metric_map_version,
            observations=tuple(observations),
        )
        if snapshot.id != self.id:
            raise DataError("database_snapshot_mismatch")
        return snapshot


def _fixture_payload(snapshot: Snapshot) -> bytes:
    key = snapshot.id
    manifest = snapshot.manifest
    periods: dict[str, dict[str, object]] = {}
    cells, observations = [], []
    for obs in snapshot.observations:
        period = obs.period
        period_id = identifier("cpai-period-v1", obs.cik, period.model_dump(mode="json"))
        periods[period_id] = dict(
            corpus=key,
            id=period_id,
            cik=obs.cik,
            kind=period.kind,
            start_on=period.start,
            end_on=period.end,
            fy=period.fy,
            fp=period.fp,
        )
        source = obs.source
        cells.append(
            dict(
                corpus=key,
                accession=source.accession,
                id=source.id,
                row_num=source.row,
                col_name=source.column,
                row_digest=source.row_digest,
            )
        )
        observations.append(
            dict(
                corpus=key,
                id=obs.id,
                accession=source.accession,
                cik=obs.cik,
                period_id=period_id,
                kind=period.kind,
                metric=obs.metric,
                scope=obs.scope,
                unit=obs.unit,
                currency=obs.currency,
                reported=obs.raw,
                scale=obs.scale,
                decimals=obs.decimals,
                cell_id=source.id,
            )
        )
    payload = {
        "manifest": manifest.model_dump(mode="json"),
        "parser_version": snapshot.parser_version,
        "concept_map": snapshot.concept_map,
        "issuers": [
            dict(corpus=key, cik=i.cik, legal_name=i.name, ticker=i.ticker)
            for i in manifest.issuers
        ],
        "filings": [
            dict(
                corpus=key,
                accession=f.accession,
                cik=f.cik,
                form=f.form,
                report_start=f.reported.start,
                report_end=f.reported.end,
                fy=f.reported.fy,
                fp=f.reported.fp,
                filed_on=f.filed_on,
                accepted_at=f.accepted_at,
                available_at=f.available_at,
                amends=f.amends,
                asset_digest=f.sha256,
                source_name=f.asset,
                asset_bytes=f.size,
                rights_id=manifest.rights,
                expected_cells=f.row_count,
            )
            for f in manifest.filings
        ],
        "periods": list(periods.values()),
        "concepts": [
            dict(corpus=key, metric=metric, taxonomy_tag=c.tag, kind=c.kind, unit=c.unit)
            for metric, c in CONCEPTS.items()
        ],
        "cells": cells,
        "observations": observations,
    }
    encoded = json.dumps(payload, default=str, separators=(",", ":")).encode("utf-8")
    if len(encoded) > MAX_SNAPSHOT:
        raise DataError("database_payload_too_large")
    return encoded


def fixture_insert(snapshot: Snapshot) -> str:
    # Only fixed-length hexadecimal values are interpolated. No raw input becomes SQL.
    payload = _fixture_payload(snapshot).hex()
    manifest_hash = digest(canonical(snapshot.manifest))
    return (
        f"SELECT cpai.import_fixture('{snapshot.id}', '{manifest_hash}', "
        f"convert_from(decode('{payload}', 'hex'), 'UTF8')::jsonb);"
    )


def psql_args(role: DbRole) -> list[str]:
    socket = safe_path(Path.cwd() / ".local/cpai-db")
    endpoint = safe_path(socket / ".s.PGSQL.5432")
    local = safe_path(Path(".local/cpai-pg/install/bin/psql"))
    binary = str(local.absolute()) if local.is_file() else shutil.which("psql")
    if not binary or not endpoint.is_socket():
        raise DataError("database_runtime_unavailable")
    info = socket.stat()
    if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
        raise DataError("database_socket_not_private")
    return [
        binary,
        "-X",
        "-w",
        "-A",
        "-t",
        "-q",
        "-h",
        str(socket),
        "-p",
        "5432",
        "-U",
        role,
        "-d",
        "cpai_m1a_test",
        "-v",
        "ON_ERROR_STOP=1",
    ]


def _run(role: DbRole, sql: str) -> str:
    try:
        result = subprocess.run(
            psql_args(role),
            input=sql,
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=18,
            env={
                "PATH": "/usr/bin:/bin",
                "PGPASSFILE": "/dev/null/cpai-disabled",
                "PGCONNECT_TIMEOUT": "2",
                "PGOPTIONS": "-c statement_timeout=10000 -c lock_timeout=2000",
            },
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise DataError("database_command_unavailable") from exc
    if result.returncode:
        raise DataError("database_command_failed")
    return result.stdout.strip()


class PostgresFixtureStore:
    def __init__(self, assets: FixtureStore) -> None:
        self.assets = assets

    def persist(self, snapshot: Snapshot) -> bool:
        return _run("cpai_ingest", fixture_insert(snapshot)) == "t"

    def import_bundle(self, path: Path) -> ImportReport:
        snapshot, report = self.assets.stage_bundle(path)
        self.persist(snapshot)
        return report

    def active(self) -> Snapshot:
        actual = _run(
            "cpai_query",
            "BEGIN READ ONLY; SELECT row_to_json(f) FROM cpai.active_fixture f; COMMIT;",
        )
        if not actual:
            raise DataError("database_no_active_fixture")
        if len(actual) > 2 * MAX_SNAPSHOT:
            raise DataError("database_snapshot_too_large")
        return _ActiveFixture.model_validate_json(actual).to_snapshot()
