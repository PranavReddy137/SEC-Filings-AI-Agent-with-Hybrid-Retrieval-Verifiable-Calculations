"""Build pinned native artifacts inside the ignored cpai runtime directory."""

import os
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

state = Path(sys.argv[1]).resolve()
prefix = state / "install"
scratch = state / "tmp"
scratch.mkdir(exist_ok=True)
env = {"PATH": "/usr/bin:/bin", "TMPDIR": str(scratch), "LC_ALL": "C"}
deadline = time.monotonic() + 20 * 60


def build(args: list[str], cwd: Path) -> None:
    with (
        (state / "build.log").open("ab") as log,
        subprocess.Popen(
            args, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        ) as process,
    ):
        while process.poll() is None:
            du = subprocess.check_output(["/usr/bin/du", "-sk", str(state)], env=env)
            if time.monotonic() >= deadline or int(du.split()[0]) >= 2 * 1024**2:
                os.killpg(process.pid, signal.SIGKILL)
                raise SystemExit("cpai PostgreSQL build exceeded its time or disk cap")
            time.sleep(1)
        if process.returncode:
            raise SystemExit(f"{args[0]} exited {process.returncode}; see build.log")


postgres = state / "postgresql-16.16"
vector = state / "pgvector-0.8.7"
with tarfile.open(state / "pgvector-0.8.7.tar.gz") as archive:
    if archive.pax_headers.get("comment") != "f37c13f68b57d2c3472b2214fbcff699d6d34876":
        raise SystemExit("pgvector release commit mismatch")
if not postgres.exists():
    build(["tar", "-xf", "postgresql-16.16.tar.bz2"], state)
if not vector.exists():
    build(["tar", "-xf", "pgvector-0.8.7.tar.gz"], state)
build(
    [
        "./configure",
        f"--prefix={prefix}",
        "--without-icu",
        "--without-readline",
        "--without-zlib",
    ],
    postgres,
)
build(["make", "-j4"], postgres)
build(["make", "install"], postgres)
build(["make", "-j4", f"PG_CONFIG={prefix / 'bin/pg_config'}", "OPTFLAGS="], vector)
build(["make", "install", f"PG_CONFIG={prefix / 'bin/pg_config'}"], vector)
