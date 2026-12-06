"""Acquire the two pinned MiniLM artifacts during an approved, bounded window."""

import hashlib
import json
import signal
import ssl
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from cpai.data.store import safe_path
from cpai.retrieval.model import _asset
from cpai.retrieval.reranker import MODEL_SHA256, REVISION, ROOT, Assets

REPOSITORY = "https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2"
HOSTS = {
    "huggingface.co",
    "cas-bridge.xethub.hf.co",
    "us.aws.cdn.hf.co",
    "us.gcp.cdn.hf.co",
    "cdn-lfs-us-1.hf.co",
}
MAX_BYTES = 100 * 1024**2
MAX_REQUESTS = 12


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def deadline(_signal, _frame):
    raise TimeoutError("reranker acquisition deadline")


def main():
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        urllib.request.HTTPSHandler(context=ssl.create_default_context()),
        NoRedirect(),
    )
    transferred = requests = 0
    report = {"revision": REVISION, "requests": 0, "bytes": 0, "cost_usd": 0}

    def get(url, target, cap, allowed=HOSTS):
        nonlocal requests, transferred
        while True:
            parsed = urlsplit(url)
            if (
                parsed.scheme != "https"
                or parsed.hostname not in allowed
                or parsed.username is not None
                or parsed.password is not None
                or parsed.port not in (None, 443)
                or requests >= MAX_REQUESTS
            ):
                raise ValueError("reranker destination or request limit")
            requests += 1
            request = urllib.request.Request(
                url, headers={"User-Agent": "cpai", "Accept-Encoding": "identity"}
            )
            try:
                response = opener.open(request, timeout=20)
                break
            except urllib.error.HTTPError as exc:
                with exc:
                    if exc.code not in (301, 302, 303, 307, 308):
                        raise
                    url = urljoin(url, exc.headers["Location"])
        size = 0
        with response, target.open("xb") as out:
            while min(cap - size, MAX_BYTES - transferred) > 0:
                chunk = response.read(min(256 * 1024, cap - size, MAX_BYTES - transferred))
                if not chunk:
                    return size
                size += len(chunk)
                transferred += len(chunk)
                out.write(chunk)
        raise ValueError("reranker byte limit")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(180)
    try:
        root = safe_path(ROOT)
        root.mkdir(mode=0o700, exist_ok=True)
        inventory = ("model.onnx", "tokenizer.json", "cpai-assets.json")
        paths = [safe_path(root / name) for name in inventory]
        if any(path.exists() for path in paths):
            receipt = Assets.model_validate_json(paths[2].read_bytes())
            if receipt.model_sha256 != MODEL_SHA256:
                raise ValueError("reranker model digest mismatch")
            _asset(root, "model.onnx", receipt.model_bytes, MODEL_SHA256)
            _asset(root, "tokenizer.json", receipt.tokenizer_bytes, receipt.tokenizer_sha256)
            report["status"] = "existing_verified"
            return 0
        with tempfile.TemporaryDirectory(dir=root, prefix=".download-") as temp:
            work = Path(temp)
            metadata = work / "metadata.json"
            get(
                f"https://huggingface.co/api/models/cross-encoder/"
                f"ms-marco-MiniLM-L6-v2/revision/{REVISION}",
                metadata,
                128 * 1024,
                {"huggingface.co"},
            )
            info = json.loads(metadata.read_bytes())
            if info["sha"] != REVISION or info["cardData"]["license"] != "apache-2.0":
                raise ValueError("reranker revision or license mismatch")
            tree = work / "tree.json"
            get(
                f"https://huggingface.co/api/models/cross-encoder/"
                f"ms-marco-MiniLM-L6-v2/tree/{REVISION}",
                tree,
                128 * 1024,
                {"huggingface.co"},
            )
            entry = next(
                item for item in json.loads(tree.read_bytes()) if item["path"] == "tokenizer.json"
            )
            base = f"{REPOSITORY}/resolve/{REVISION}"
            tokenizer = work / "tokenizer.json"
            tokenizer_size = get(f"{base}/tokenizer.json", tokenizer, 1024**2)
            data = tokenizer.read_bytes()
            blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False)
            if blob.hexdigest() != entry["oid"] or tokenizer_size != entry["size"]:
                raise ValueError("reranker tokenizer git object mismatch")
            model = work / "model.onnx"
            model_size = get(f"{base}/onnx/model.onnx", model, 98 * 1024**2)
            with model.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != MODEL_SHA256:
                    raise ValueError("reranker model digest mismatch")
            receipt = {
                "revision": REVISION,
                "license": "apache-2.0",
                "model_bytes": model_size,
                "model_sha256": MODEL_SHA256,
                "tokenizer_bytes": tokenizer_size,
                "tokenizer_git_oid": blob.hexdigest(),
                "tokenizer_sha256": hashlib.sha256(data).hexdigest(),
            }
            (work / "cpai-assets.json").write_text(json.dumps(receipt, sort_keys=True) + "\n")
            for path in paths:
                (work / path.name).replace(path)
            report["status"] = "verified"
            return 0
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        report.update(status="failed", error=type(exc).__name__)
        return 1
    finally:
        signal.alarm(0)
        report.update(requests=requests, bytes=transferred)
        print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    raise SystemExit(main())
