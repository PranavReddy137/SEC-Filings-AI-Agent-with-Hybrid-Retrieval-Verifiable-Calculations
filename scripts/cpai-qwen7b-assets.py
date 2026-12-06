"""Acquire the two official shards only after a bounded owner grant."""

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from time import monotonic, time
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from cpai.agent.assets import QWEN_7B_REPO, QWEN_7B_REVISION, QWEN_7B_ROOT, QWEN_7B_SHARDS
from cpai.data.store import safe_path

CAP = 4_700_000_000
SECONDS = 1200
HOSTS = {
    "huggingface.co",
    "cas-bridge.xethub.hf.co",
    "cdn-lfs.huggingface.co",
    "cdn-lfs-us-1.hf.co",
    "us.aws.cdn.hf.co",
    "us.gcp.cdn.hf.co",
}


class Redirects(HTTPRedirectHandler):
    max_redirections = 3
    max_repeats = 1

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urlsplit(newurl)
        if url.scheme != "https" or url.netloc not in HOSTS:
            raise ValueError("unexpected artifact redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def main():
    os.umask(0o077)
    grant = safe_path(Path(".local/approvals/cpai-qwen7b-acquisition.json"))
    approval = json.loads(grant.read_bytes())
    expires = approval.pop("expires_at", 0)
    if approval != {"status": "approved", "revision": QWEN_7B_REVISION, "cap": CAP} or (
        type(expires) is not int or expires < int(time()) + SECONDS
    ):
        raise ValueError("fresh owner grant required")
    if shutil.disk_usage(".").free < 60 * 1024**3:
        raise RuntimeError("insufficient project disk headroom")
    root = safe_path(QWEN_7B_ROOT)
    root.mkdir(mode=0o700, exist_ok=True)
    with (root / "acquisition-started").open("x") as f:
        f.write(QWEN_7B_REVISION + "\n")
    deadline = monotonic() + SECONDS
    used = 0
    receipt = {}
    opener = build_opener(ProxyHandler({}), Redirects())
    for name, expected in QWEN_7B_SHARDS:
        path = root / name
        part = path.with_suffix(".part")
        if path.exists() or part.exists():
            raise ValueError("expected a fresh shard destination")
        checksum = hashlib.sha256()
        start = used
        url = f"https://huggingface.co/{QWEN_7B_REPO}/resolve/{QWEN_7B_REVISION}/{name}"
        try:
            with (
                part.open("xb") as output,
                opener.open(
                    Request(url, headers={"User-Agent": "cpai-artifact/1"}), timeout=15
                ) as stream,
            ):
                while used < CAP and (data := stream.read(min(1024**2, CAP - used))):
                    used += len(data)
                    if monotonic() >= deadline:
                        raise TimeoutError("artifact deadline")
                    checksum.update(data)
                    output.write(data)
            if checksum.hexdigest() != expected:
                raise ValueError("artifact digest mismatch")
            os.replace(part, path)
        finally:
            part.unlink(missing_ok=True)
        receipt[name] = {"sha256": expected, "bytes": used - start}
        print(name, used - start, flush=True)
    (root / "acquisition.json").write_text(
        json.dumps(
            {
                "revision": QWEN_7B_REVISION,
                "shards": receipt,
                "bytes": used,
                "cost_usd": 0,
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1:] != ["acquire"]:
        raise SystemExit("Requires the owner-approved acquire action.")
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Acquisition stopped ({type(exc).__name__}).") from None
