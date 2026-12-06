import argparse
import json
import signal
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Never

from cpai.agent.research import local_disclosure_search
from cpai.config import Settings
from cpai.contracts import InputError, QueryIn
from cpai.data import cli as data_cli
from cpai.data.store import _store_once, safe_path
from cpai.providers import Gateway
from cpai.query import query_fixture
from cpai.retrieval import cli as retrieval_cli
from cpai.sec import cli as sec_cli
from cpai.sec.acquire import Cache
from cpai.sec.corpus import SecStore


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        # argparse errors can contain arbitrary user-supplied values.
        self.exit(2, InputError().model_dump_json() + "\n")


def _research(args: argparse.Namespace) -> int:
    from cpai.agent.generation import DeterministicGenerator, LocalSynthesisGenerator
    from cpai.agent.harness import TIME_CAP, run_agent

    def deadline(_signal: int, _frame: object) -> None:
        raise TimeoutError

    old = signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, TIME_CAP)
    try:
        store = SecStore(Cache())
        snapshot = store.active()
        generator = (
            LocalSynthesisGenerator(args.local_scope)
            if args.mode == "local"
            else DeterministicGenerator()
        )
        result = run_agent(
            args.text,
            store,
            snapshot,
            local_disclosure_search(store, snapshot, args.retrieval),
            generator,
            mode=args.mode,
            retrieval_profile=args.retrieval,
            as_of=args.as_of,
            availability=args.availability,
            vintage=args.vintage,
            recovery_search=local_disclosure_search(store, snapshot, args.retrieval, recovery=True),
        )
        if args.save_trace:
            root = safe_path(Path(".local/cpai-m3/traces"))
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            _store_once(
                root / f"{result.trace.run_id}.json", result.trace.model_dump_json().encode()
            )
    except TimeoutError:
        print('{"status":"failed","reason":"deadline_exceeded"}')
        return 2
    except (ValueError, OSError):
        print('{"status":"failed","reason":"research_input_or_corpus_unavailable"}')
        return 2
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    print(json.dumps(result.response()))
    return 2 if result.trace.status == "failed" else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = Parser(prog="cpai")
    command = parser.add_subparsers(dest="command", required=True)
    query = command.add_parser("query", help="query the synthetic foundation fixture")
    query.add_argument("--fixture", choices=("foundation",), default="foundation")
    query.add_argument("--mode", choices=("mock", "local", "hosted"))
    query.add_argument("--text", required=True)
    query.add_argument("--json", action="store_true")
    research = command.add_parser("research", help="route a question against the active SEC corpus")
    research.add_argument("--text", required=True)
    research.add_argument("--as-of", required=True, type=date.fromisoformat)
    research.add_argument(
        "--availability", choices=("observed", "acceptance_approximation"), default="observed"
    )
    research.add_argument("--vintage", choices=("original", "known_as_of"), default="original")
    research.add_argument("--mode", choices=("mock", "local"), default="mock")
    research.add_argument("--retrieval", choices=("scoped-fixed", "active"), default="scoped-fixed")
    research.add_argument("--local-scope", default="cpai-m3-demo")
    research.add_argument("--save-trace", action="store_true")
    data_cli.add_arguments(command.add_parser("ingest"), command.add_parser("fact"))
    sec_cli.add_arguments(command.add_parser("sec", help="prepare and inspect the SEC pilot"))
    retrieval_cli.add_arguments(command.add_parser("retrieval", help="local filing retrieval"))
    args = parser.parse_args(argv)
    if args.command == "retrieval":
        return retrieval_cli.execute(args)
    if args.command == "sec":
        return sec_cli.execute(args)
    if args.command == "research":
        return _research(args)
    if args.command != "query":
        return data_cli.execute(args)
    try:
        settings = Settings.from_environment(args.mode)
        request = QueryIn(text=args.text, fixture=args.fixture, mode=settings.mode)
    except ValueError:
        print(InputError().model_dump_json())
        return 2

    result = query_fixture(request, settings, Gateway())
    if args.json or result.error_code:
        print(result.model_dump_json())
    else:
        print(f"cpai · {result.provider_mode} · {result.data_kind}")
        print(result.answer)
        for item in result.evidence:
            print(f"Evidence {item.id}")
    return int(result.status == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
