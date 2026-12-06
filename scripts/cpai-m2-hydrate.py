"""One explicitly approved, unauthenticated download of the native cpai M2 assets."""

import hashlib
import json
import platform
import re
import signal
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

from cpai.retrieval.model import (
    MODEL_BYTES,
    MODEL_SHA256,
    REVISION,
    TOKENIZER_BYTES,
    TOKENIZER_SHA256,
)

ROOT = Path(".local/cpai-m2")
WHEELS = {
    "onnxruntime": "1.24.2",
    "tokenizers": "0.21.4",
    "numpy": "2.4.2",
    "flatbuffers": "25.12.19",
    "packaging": "26.4",
    "protobuf": "6.33.5",
    "sympy": "1.14.0",
    "mpmath": "1.3.0",
    "huggingface-hub": "0.26.2",
    "filelock": "3.20.3",
    "fsspec": "2025.12.0",
    "pyyaml": "6.0.3",
    "tqdm": "4.67.3",
    "typing-extensions": "4.16.0",
    "requests": "2.32.5",
    "certifi": "2026.2.25",
    "charset-normalizer": "3.4.4",
    "idna": "3.11",
    "urllib3": "2.6.3",
}
HUB = {
    "huggingface.co",
    "cas-bridge.xethub.hf.co",
    "us.aws.cdn.hf.co",
    "us.gcp.cdn.hf.co",
    "cdn-lfs-us-1.hf.co",
}
BODY_LIMIT = 250 * 1024**2
DISK_LIMIT = 1024**3


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Download:
    def __init__(self):
        self.attempts = 0
        self.bytes = 0
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def get(self, url, out, cap, *, hosts):
        while True:
            parsed = urlsplit(url)
            if (
                parsed.scheme != "https"
                or parsed.hostname not in hosts
                or parsed.username
                or parsed.password
                or parsed.port not in (None, 443)
                or self.attempts >= 64
            ):
                raise ValueError("m2_hydration_destination_or_request_limit")
            self.attempts += 1
            request = urllib.request.Request(
                url, headers={"User-Agent": "cpai", "Accept-Encoding": "identity"}
            )
            try:
                response = self.opener.open(request, timeout=20)
                break
            except urllib.error.HTTPError as exc:
                with exc:
                    if exc.code not in (301, 302, 303, 307, 308):
                        raise
                    url = urllib.parse.urljoin(url, exc.headers["Location"])
        with response:
            size = 0
            while True:
                limit = min(cap - size, BODY_LIMIT - self.bytes)
                if limit <= 0:
                    raise ValueError("m2_hydration_byte_limit")
                block = response.read(min(limit, 256 * 1024))
                if not block:
                    return response.headers
                size += len(block)
                self.bytes += len(block)
                out.write(block)


def save(downloader, url, path, size, hosts, validate):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        return validate(path, None)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".download-") as temp:
        candidate = Path(temp) / path.name
        with candidate.open("xb") as out:
            headers = downloader.get(url, out, size + 1, hosts=hosts)
        actual = validate(candidate, headers)
        candidate.replace(path)
        return actual


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def checked(path, expected, size):
    if path.stat().st_size != size or sha(path) != expected:
        raise ValueError("m2_hydration_checksum_mismatch")
    return expected


def hydrate(downloader):
    import io

    model_dir = ROOT / "model"
    hf = f"https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/{REVISION}"
    save(
        downloader,
        f"{hf}/onnx/model.onnx",
        model_dir / "model.onnx",
        MODEL_BYTES,
        HUB,
        lambda path, _: checked(path, MODEL_SHA256, MODEL_BYTES),
    )

    def tokenizer(path, headers):
        data = path.read_bytes()
        blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False)
        if headers is not None and not any(
            headers.get(key, "").strip('"') == blob.hexdigest() for key in ("ETag", "X-Linked-Etag")
        ):
            raise ValueError("m2_tokenizer_git_blob_mismatch")
        return checked(path, TOKENIZER_SHA256, TOKENIZER_BYTES)

    tokenizer_sha = save(
        downloader,
        f"{hf}/tokenizer.json",
        model_dir / "tokenizer.json",
        TOKENIZER_BYTES,
        {"huggingface.co"},
        tokenizer,
    )
    receipt = {
        "revision": REVISION,
        "model_sha256": MODEL_SHA256,
        "tokenizer_sha256": tokenizer_sha,
    }
    (model_dir / "cpai-assets.json").write_text(json.dumps(receipt, sort_keys=True) + "\n")

    tags = {tag: rank for rank, tag in enumerate(sys_tags())}
    wheelhouse = ROOT / "wheels"
    requirements = ROOT / "wheels.txt"
    lock = Path(__file__).with_name("cpai-m2-macos-arm64-requirements.txt").read_text().splitlines()
    pins = []
    unpacked = 0
    for name, version in WHEELS.items():
        metadata = io.BytesIO()
        downloader.get(
            f"https://pypi.org/pypi/{name}/{version}/json",
            metadata,
            3 * 1024**2,
            hosts={"pypi.org"},
        )
        ranked = []
        for item in json.loads(metadata.getvalue())["urls"]:
            filename = item["filename"]
            if item["yanked"] or not re.fullmatch(r"[A-Za-z0-9_.+-]+\.whl", filename):
                continue
            _, _, _, supported = parse_wheel_filename(filename)
            ranks = [tags[tag] for tag in supported if tag in tags]
            if ranks:
                ranked.append((min(ranks), filename, item))
        if not ranked:
            raise ValueError("m2_hydration_missing_native_wheel")
        _, filename, item = min(ranked, key=lambda entry: entry[:2])
        expected = item["digests"]["sha256"]
        pin = f"{name}=={version} --hash=sha256:{expected}"
        if pin not in lock:
            raise ValueError("m2_wheel_lock_mismatch")
        size = item["size"]
        path = wheelhouse / filename
        save(
            downloader,
            item["url"],
            path,
            size,
            {"files.pythonhosted.org"},
            lambda path, _, expected=expected, size=size: checked(path, expected, size),
        )
        with zipfile.ZipFile(path) as archive:
            unpacked += sum(entry.file_size for entry in archive.infolist())
        pins.append(pin)
    if unpacked + downloader.bytes + 128 * 1024**2 > DISK_LIMIT:
        raise ValueError("m2_hydration_disk_limit")
    requirements.write_text("\n".join(pins) + "\n")
    subprocess.run(
        [
            "uv",
            "--no-config",
            "pip",
            "install",
            "--offline",
            "--no-index",
            "--find-links",
            str(wheelhouse),
            "--require-hashes",
            "--no-cache",
            "--target",
            str(ROOT / "site-packages"),
            "-r",
            str(requirements),
        ],
        check=True,
        timeout=60,
    )


def deadline(_signum, _frame):
    raise TimeoutError("m2_hydration_time_limit")


if __name__ == "__main__":
    if (
        sys.argv[1:] not in (["--approved"], ["--approved-retry"])
        or platform.system() != "Darwin"
        or platform.machine() != "arm64"
        or sys.version_info[:2] != (3, 12)
    ):
        sys.exit("Requires the approved M2 hydration run on native CPython 3.12 for macOS.")
    approvals = Path(".local/approvals")
    approvals.mkdir(mode=0o700, exist_ok=True)
    downloader = Download()
    status = "failed"
    try:
        suffix = "-retry" if sys.argv[1] == "--approved-retry" else ""
        with (approvals / f"cpai-m2-hydration{suffix}.jsonl").open("x") as ledger:
            ledger.write(
                json.dumps(
                    {
                        "scope": "M2 model and native wheels",
                        "status": "started",
                        "at": datetime.now(UTC).isoformat(),
                        "cost_usd": 0,
                    }
                )
                + "\n"
            )
            ledger.flush()
            signal.signal(signal.SIGALRM, deadline)
            signal.alarm(300)
            try:
                hydrate(downloader)
                status = "complete"
            except urllib.error.HTTPError as exc:
                print(f"M2 hydration failed (HTTP {exc.code})", file=sys.stderr)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                code = str(exc) if re.fullmatch(r"m2_[a-z_]+", str(exc)) else type(exc).__name__
                print(f"M2 hydration failed ({code})", file=sys.stderr)
            finally:
                signal.alarm(0)
                result = {
                    "status": status,
                    "requests": downloader.attempts,
                    "response_bytes": downloader.bytes,
                    "cost_usd": 0,
                }
                ledger.write(json.dumps(result) + "\n")
                print(json.dumps(result))
    except FileExistsError:
        sys.exit("This bounded hydration authorization already has a dispatch receipt.")
    sys.exit(status != "complete")
