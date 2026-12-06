"""Acquire the approved public M3 artifacts and wheel-only runtime."""

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from cpai.agent.assets import ARCHIVE, ARCHIVE_SHA256, MODEL, MODEL_SHA256, REVISION, ROOT, RUNTIME
from cpai.data.store import safe_path

HOSTS = {
    "github.com",
    "release-assets.githubusercontent.com",
    "huggingface.co",
    "cas-bridge.xethub.hf.co",
    "cdn-lfs.huggingface.co",
    "cdn-lfs-us-1.hf.co",
    "us.aws.cdn.hf.co",
    "us.gcp.cdn.hf.co",
}
MIB = 1024**2
SECONDS = 12 * 60


class Redirects(HTTPRedirectHandler):
    max_redirections = 3
    max_repeats = 1

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urlsplit(newurl)
        if url.scheme != "https" or url.netloc not in HOSTS:
            raise ValueError("unexpected public artifact redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(url, path, expected, cap, deadline):
    checksum = hashlib.sha256()
    size = 0
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        part = Path(stream.name)
        try:
            request = Request(url, headers={"User-Agent": "cpai-artifact/1"})
            with build_opener(ProxyHandler({}), Redirects()).open(request, timeout=15) as response:
                while chunk := response.read(min(MIB, cap + 1 - size)):
                    size += len(chunk)
                    if size > cap or time.monotonic() >= deadline:
                        raise RuntimeError("acquisition limit exceeded")
                    checksum.update(chunk)
                    stream.write(chunk)
            if checksum.hexdigest() != expected:
                raise ValueError("artifact digest mismatch")
            stream.flush()
            os.replace(part, path)
        finally:
            part.unlink(missing_ok=True)
    return size


def occupied(path):
    if not path.exists():
        return 0
    return int(subprocess.check_output(["/usr/bin/du", "-sk", path]).split()[0]) * 1024


def install_wheels(deadline):
    uv = shutil.which("uv")
    if not uv:
        raise FileNotFoundError("expected the existing uv executable")
    cache = safe_path(Path(".local/cpai-m3/wheel-cache"))
    env = {
        "PATH": "/usr/bin:/bin",
        "NETRC": "/dev/null/cpai-disabled",
        "UV_CACHE_DIR": str(cache.resolve()),
        "UV_DEFAULT_INDEX": "https://pypi.org/simple",
        "UV_NO_CONFIG": "1",
        "UV_OFFLINE": "false",
        "UV_HTTP_RETRIES": "0",
        "UV_HTTP_TIMEOUT": "15",
        "UV_CONCURRENT_DOWNLOADS": "2",
        "UV_KEYRING_PROVIDER": "disabled",
        "UV_NO_PROGRESS": "1",
        "UV_PYTHON_DOWNLOADS": "never",
    }
    base = occupied(cache)
    for args in (
        ["lock", "--no-build"],
        ["sync", "--locked", "--no-build", "--no-install-project", "--python", ".venv/bin/python"],
    ):
        with subprocess.Popen([uv, *args], env=env) as task:
            try:
                while True:
                    try:
                        status = task.wait(timeout=1)
                        if status:
                            raise RuntimeError("wheel resolution or installation failed")
                        break
                    except subprocess.TimeoutExpired:
                        if time.monotonic() >= deadline or occupied(cache) - base > 128 * MIB:
                            raise RuntimeError("wheel acquisition limit exceeded") from None
            finally:
                if task.poll() is None:
                    task.kill()
        if occupied(cache) - base > 128 * MIB:
            raise RuntimeError("wheel acquisition limit exceeded")
    # The wheel-only sync excludes cpai itself. Restore its existing editable
    # entry point using the foundation build backend from the offline cache.
    subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--offline",
            "--no-deps",
            "--cache-dir",
            ".local/uv-cache",
            "-e",
            ".",
        ],
        env=env,
        timeout=max(1, deadline - time.monotonic()),
        check=True,
    )
    return occupied(cache) - base


def main():
    if (
        sys.argv[1:] != ["acquire"]
        or platform.system() != "Darwin"
        or platform.machine() != "arm64"
    ):
        raise SystemExit("Usage on macOS ARM64: .venv/bin/python scripts/cpai-m3-assets.py acquire")
    os.umask(0o077)
    deadline = time.monotonic() + SECONDS
    if shutil.disk_usage(".").free < 60 * 1024**3:
        raise RuntimeError("insufficient free disk for the approved acquisition")
    ledger = safe_path(Path(".local/approvals/cpai-m3-approved-assets.jsonl"))
    archive_path = safe_path(ROOT / ARCHIVE)
    resume = ledger.is_file() and archive_path.is_file()
    if resume:
        previous = [json.loads(line) for line in ledger.read_text().splitlines()]
        if len(previous) != 2 or previous[-1].get("status") != "failed":
            raise ValueError("approved acquisition already consumed")
        deadline = time.monotonic() + max(0, ledger.stat().st_birthtime + SECONDS - time.time())
    with ledger.open("a" if resume else "x") as log:
        log.write(json.dumps({"status": "started", "cost_usd": 0, "seconds_cap": SECONDS}) + "\n")
        log.flush()
        sizes = {}
        try:
            safe_path(ROOT).mkdir(mode=0o700, exist_ok=True)
            if resume:
                if hashlib.sha256(archive_path.read_bytes()).hexdigest() != ARCHIVE_SHA256:
                    raise ValueError("saved runtime digest mismatch")
            else:
                sizes["wheels_disk_bytes"] = install_wheels(deadline)
                sizes["runtime_bytes"] = download(
                    f"https://github.com/ggml-org/llama.cpp/releases/download/{RUNTIME}/{ARCHIVE}",
                    archive_path,
                    ARCHIVE_SHA256,
                    20 * MIB,
                    deadline,
                )
                with tarfile.open(archive_path) as archive:
                    members = archive.getmembers()
                    if sum(m.size for m in members) > 160 * MIB or len(members) > 500:
                        raise ValueError("runtime archive limit exceeded")
                    archive.extractall(ROOT / "runtime", members, filter="data")
            binaries = list((ROOT / "runtime").rglob("llama-completion"))
            if len(binaries) != 1:
                raise ValueError("expected exactly one pinned completion binary")
            sizes["model_bytes"] = download(
                f"https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/{REVISION}/{MODEL}",
                ROOT / MODEL,
                MODEL_SHA256,
                1_200_000_000,
                deadline,
            )
            (ROOT / "cpai-assets.json").write_text(
                json.dumps(
                    {
                        "binary": str(binaries[0].relative_to(ROOT)),
                        "model": MODEL_SHA256,
                        "archive": ARCHIVE_SHA256,
                    }
                )
                + "\n"
            )
        finally:
            sizes["status"] = "complete" if (ROOT / "cpai-assets.json").is_file() else "failed"
            sizes["cost_usd"] = 0
            sizes["seconds"] = round(SECONDS - (deadline - time.monotonic()), 2)
            log.write(json.dumps(sizes) + "\n")
        print(json.dumps(sizes))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        # Redirect URLs and child output can contain local paths or signed query strings.
        print(f"cpai acquisition stopped ({type(exc).__name__})", file=sys.stderr)
        raise SystemExit(1) from None
