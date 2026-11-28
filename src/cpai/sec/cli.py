import argparse
import getpass
import json
import os
import stat
import time
from datetime import date
from pathlib import Path

from cpai.data.models import DataError, FiscalPeriod
from cpai.data.store import read_file, safe_path
from cpai.sec.acquire import (
    CHECKPOINTS,
    Acquirer,
    Cache,
    batch_seconds,
    limit_for,
    url_digest,
)
from cpai.sec.corpus import MAX_MANIFEST, Request, SecStore, report, select
from cpai.sec.scope import json_object


def add_arguments(command: argparse.ArgumentParser) -> None:
    actions = command.add_subparsers(dest="sec_command", required=True)
    plan = actions.add_parser("plan")
    plan.add_argument("stage", choices=("metadata", "history", "filings"))
    plan.add_argument("--scope", choices=("pilot", "m1"), default="pilot")
    plan.add_argument("--checkpoint", type=int, choices=CHECKPOINTS)
    fetch = actions.add_parser("fetch")
    fetch.add_argument("stage", choices=("metadata", "history", "filings"))
    fetch.add_argument("--scope", choices=("pilot", "m1"), default="pilot")
    fetch.add_argument("--checkpoint", type=int, choices=CHECKPOINTS)
    fetch.add_argument("--approved", required=True, action="store_true")
    fetch.add_argument("--plan-digest")
    fetch.add_argument("--batch", help="Separate ledger for a newly authorized retry")
    fetch.add_argument("--owner-contact-file", action="store_true")
    actions.add_parser("status")
    source = actions.add_parser("source")
    source.add_argument("--accession", required=True)
    prepare = actions.add_parser("prepare")
    prepare.add_argument("--manifest", required=True, type=Path)
    prepare.add_argument("--checkpoint", type=int, choices=CHECKPOINTS, default=2)
    fact = actions.add_parser("fact")
    fact.add_argument("--backend", choices=("fixture", "postgres"), default="fixture")
    fact.add_argument("--cik", required=True)
    fact.add_argument("--metric", required=True)
    fact.add_argument("--start", type=date.fromisoformat)
    fact.add_argument("--end", type=date.fromisoformat, required=True)
    fact.add_argument("--fy", type=int, required=True)
    fact.add_argument("--fp", required=True)
    fact.add_argument("--currency", default="USD")
    fact.add_argument("--as-of", type=date.fromisoformat, required=True)
    fact.add_argument("--vintage", choices=("original", "known_as_of"), default="original")
    fact.add_argument(
        "--availability", choices=("observed", "acceptance_approximation"), default="observed"
    )
    fact.add_argument("--comparative-accession")


def manifest_path(path: Path) -> Path:
    path = safe_path(path)
    if path.is_absolute() or not path.is_relative_to(".local/manifests") or path.suffix != ".json":
        raise DataError("invalid_sec_manifest_path")
    return path


def ingest(path: Path, backend: str) -> int | None:
    raw = read_file(path, MAX_MANIFEST)
    if json_object(raw).get("kind") != "sec_edgar":
        return None
    path = manifest_path(path)
    started = time.monotonic()
    store = SecStore(Cache())
    snapshot, reused = store.stage(path)
    persisted = None
    if backend == "postgres":
        from cpai.sec.postgres import persist

        persisted = persist(store, snapshot)
    else:
        store.activate(snapshot)
    elapsed = time.monotonic() - started
    result = report(store, snapshot, reused)
    result["ingestion_seconds"] = round(elapsed, 3)
    if persisted is not None:
        result["database_documents_staged"] = persisted
    print(json.dumps(result, sort_keys=True))
    return 0


def execute(args: argparse.Namespace) -> int:
    cache = Cache()
    store = SecStore(cache)
    try:
        if args.sec_command == "plan":
            filings = (
                cache.primary_batch(args.scope, args.checkpoint) if args.stage == "filings" else ()
            )
            urls = (
                tuple(f.url for f in filings)
                if args.stage == "filings"
                else cache.batch_urls(args.stage, args.scope, args.checkpoint)
            )
            print(
                json.dumps(
                    {
                        "stage": args.stage,
                        "plan_digest": url_digest(urls),
                        "max_requests": 2 * len(urls),
                        "max_body_bytes": 2 * sum(limit_for(url) + 1 for url in urls),
                        "seconds_per_invocation": batch_seconds(args.stage, args.scope),
                        "urls": urls,
                        "filings": [f.model_dump(mode="json") for f in filings],
                    },
                    indent=2,
                )
            )
        elif args.sec_command == "status":
            batches = []
            for path in sorted(cache.root.glob("*-*.json")):
                entry = json_object(read_file(path, 32768))
                batches.append(
                    {
                        "batch": path.stem,
                        "requests": sum(entry["attempts"].values()),
                        "body_bytes": entry["bytes"],
                        "unknown_body_bytes_max": (
                            entry.get("unknown_body_bytes_max", 0)
                            + entry.get("inflight_body_limit", 0)
                        ),
                        "stop": entry["stop"],
                    }
                )
            print(json.dumps({"batches": batches}))
        elif args.sec_command == "source":
            try:
                inventory = store.active().acquisition.filings
            except FileNotFoundError:
                inventory = cache.plan()
            filing = next(
                (f for f in inventory if f.accession == args.accession),
                None,
            )
            if filing is None:
                raise DataError("sec_accession_not_in_snapshot")
            ref = cache.require(filing.url)
            print(
                json.dumps(
                    {
                        "filing": filing.model_dump(mode="json"),
                        "source": ref.model_dump(mode="json"),
                        "local_object": str(cache.root / "objects" / ref.sha256),
                    }
                )
            )
        elif args.sec_command == "fetch":
            if args.owner_contact_file:
                path = safe_path(cache.root / "owner-contact")
                info = path.stat()
                if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o600:
                    raise DataError("sec_contact_file_not_private")
                contact = read_file(path, 160).decode("ascii").strip()
            else:
                # Require a terminal so the contact never lands in shell history.
                with open("/dev/tty", encoding="utf-8"):
                    contact = getpass.getpass("Owner-authorized SEC contact email: ")
            print(
                json.dumps(
                    Acquirer(cache).fetch(
                        args.stage,
                        contact,
                        args.plan_digest,
                        scope=args.scope,
                        batch=args.batch,
                        checkpoint=args.checkpoint,
                    )
                )
            )
        elif args.sec_command == "prepare":
            manifest = store.prepare(manifest_path(args.manifest), args.checkpoint)
            print(
                json.dumps(
                    {
                        "filings": len(manifest.filings),
                        "artifacts": len(manifest.artifacts),
                        "raw_bytes": sum(a.size for a in manifest.artifacts),
                    }
                )
            )
        else:
            request = Request(
                cik=args.cik,
                metric=args.metric,
                period=FiscalPeriod(
                    kind="duration" if args.start else "instant",
                    start=args.start,
                    end=args.end,
                    fy=args.fy,
                    fp=args.fp,
                ),
                as_of=args.as_of,
                currency=args.currency,
                vintage=args.vintage,
                availability=args.availability,
                comparative_accession=args.comparative_accession,
            )
            if args.backend == "postgres":
                from cpai.sec.postgres import active, verify_facts

                result = select(store, active(), request, verify_facts)
            else:
                result = select(store, store.active(), request)
            print(result.model_dump_json())
    except (OSError, ValueError, EOFError) as exc:
        code = str(exc) if isinstance(exc, DataError) else "sec_input_or_resource_unavailable"
        print(json.dumps({"status": "failed", "error_code": code}))
        return 1
    return 0
