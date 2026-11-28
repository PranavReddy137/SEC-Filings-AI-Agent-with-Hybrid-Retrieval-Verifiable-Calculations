import argparse
from collections.abc import Sequence
from typing import Never

from cpai.config import Settings
from cpai.contracts import InputError, QueryIn
from cpai.data import cli as data_cli
from cpai.providers import Gateway
from cpai.query import query_fixture
from cpai.sec import cli as sec_cli


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        # argparse errors can contain arbitrary user-supplied values.
        self.exit(2, InputError().model_dump_json() + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = Parser(prog="cpai")
    command = parser.add_subparsers(dest="command", required=True)
    query = command.add_parser("query", help="query the synthetic foundation fixture")
    query.add_argument("--fixture", choices=("foundation",), default="foundation")
    query.add_argument("--mode", choices=("mock", "local", "hosted"))
    query.add_argument("--text", required=True)
    query.add_argument("--json", action="store_true")
    data_cli.add_arguments(command.add_parser("ingest"), command.add_parser("fact"))
    sec_cli.add_arguments(command.add_parser("sec", help="prepare and inspect the SEC pilot"))
    args = parser.parse_args(argv)
    if args.command == "sec":
        return sec_cli.execute(args)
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
