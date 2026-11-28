import argparse
import json
from datetime import date
from pathlib import Path

from cpai.data.models import CONCEPTS, DataError, FiscalPeriod
from cpai.data.postgres import PostgresFixtureStore
from cpai.data.selection import FactRequest, select_fact
from cpai.data.store import FixtureStore, safe_path


def add_arguments(ingest: argparse.ArgumentParser, fact: argparse.ArgumentParser) -> None:
    ingest.add_argument("--manifest", required=True, type=Path)
    ingest.add_argument("--offline", required=True, action="store_true")
    for cmd in (ingest, fact):
        cmd.add_argument("--backend", choices=("fixture", "postgres"), default="fixture")
    fact.add_argument("--cik", required=True)
    fact.add_argument("--metric", choices=CONCEPTS, required=True)
    fact.add_argument("--start", type=date.fromisoformat)
    fact.add_argument("--end", type=date.fromisoformat, required=True)
    fact.add_argument("--fy", type=int, required=True)
    fact.add_argument("--fp", required=True)
    fact.add_argument("--as-of", type=date.fromisoformat, required=True)
    fact.add_argument("--vintage", choices=("original", "known_as_of"), default="original")
    fact.add_argument("--unit", choices=("monetary", "shares"), default="monetary")
    fact.add_argument("--currency", choices=("USD", "EUR"))


def execute(args: argparse.Namespace) -> int:
    try:
        store = FixtureStore(Path(".local/cpai-financial"))
        backend = PostgresFixtureStore(store) if args.backend == "postgres" else store
        if args.command == "ingest":
            path = safe_path(args.manifest)
            if (
                path.is_absolute()
                or not (path.is_relative_to("fixtures") or path.is_relative_to(".local/manifests"))
                or path.suffix != ".json"
            ):
                raise DataError("invalid_manifest_path")
            if path.is_relative_to(".local/manifests"):
                from cpai.sec.cli import ingest

                sec_result = ingest(path, args.backend)
                if sec_result is not None:
                    return sec_result
            result = backend.import_bundle(path)
            print(result.model_dump_json())
        else:
            period = FiscalPeriod(
                kind="duration" if args.start else "instant",
                start=args.start,
                end=args.end,
                fy=args.fy,
                fp=args.fp,
            )
            request = FactRequest(
                cik=args.cik,
                metric=args.metric,
                period=period,
                as_of=args.as_of,
                vintage=args.vintage,
                unit=args.unit,
                currency=args.currency or ("USD" if args.unit == "monetary" else None),
            )
            print(select_fact(store, backend.active(), request).model_dump_json())
    except (ValueError, OSError) as exc:
        code = str(exc) if isinstance(exc, DataError) else "invalid_or_unavailable_data"
        print(json.dumps({"status": "failed", "error_code": code}))
        return 1
    return 0
