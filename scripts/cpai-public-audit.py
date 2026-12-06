"""Screen publication inputs and report pattern categories without matched values."""

import argparse
import re
import struct
import subprocess
from collections import Counter
from pathlib import Path

PATTERNS = {
    "credential fingerprint": re.compile(
        rb"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----"
        rb"|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"
        rb"|\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})\b"
        rb"|\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{24,}\b"
        rb"|\bxox[baprs]-[A-Za-z0-9-]{20,}\b"
        rb"|\beyJ[A-Za-z0-9_-]{15,}\.eyJ[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{15,}\b"
        rb"|https?://[^\s/@:]{2,}:[^\s/@]{4,}@"
    ),
    "machine-specific absolute path": re.compile(rb"(?:/Users/|/home/)[A-Za-z0-9_.-]+/"),
    "email-like text": re.compile(rb"[a-zA-Z0-9._+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"),
}
RESTRICTED = re.compile(
    r"(?:^|/)(?:\.local|\.aws|\.ssh|models?|weights|datasets?|approvals|traces)(?:/|$)"
    r"|(?:^|/)\.env(?!\.example$)|\.Rhistory$|\.(?:gguf|onnx|safetensors|pem|p12|key|parquet)$"
)
INTERNAL_DOCS = {
    "AGENTS.md",
    "CPAI_CONTEXT.md",
    "docs/HANDOFF.md",
    "docs/HLD.md",
    "docs/LLD.md",
    "docs/DEVELOPMENT.md",
    "docs/PLANS.md",
    "docs/PROGRESS.md",
    "docs/PRD.md",
    "docs/RISKS.md",
    "docs/SHOWCASE.md",
    "docs/TRACEABILITY.md",
    "audits/m1d/AUDIT.md",
}


def git(*args):
    return subprocess.check_output(["git", *args])


def hits(content):
    flags = set()
    for name, pattern in PATTERNS.items():
        for match in pattern.finditer(content):
            if name == "email-like text":
                domain = match.group().rsplit(b"@", 1)[-1].lower()
                if domain.endswith((b".invalid", b".example", b".test")) or domain in {
                    b"example.com",
                    b"example.org",
                    b"example.net",
                    b"users.noreply.github.com",
                }:
                    continue
            flags.add(name)
            break
    return flags


def object_inventory():
    reachable = set(git("rev-list", "--all", "--objects", "--no-object-names").splitlines())
    inventory = git(
        "cat-file", "--batch-all-objects", "--batch-check=%(objectname) %(objecttype) %(objectsize)"
    ).splitlines()
    summary = Counter()
    flags = Counter()
    batch = subprocess.Popen(
        ["git", "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    assert batch.stdin and batch.stdout
    with batch:
        for line in inventory:
            ident, kind, size = line.split()
            scope = "reachable" if ident in reachable else "unreachable"
            summary[scope, kind.decode()] += 1
            if kind not in {b"blob", b"commit", b"tag"}:
                continue
            batch.stdin.write(ident + b"\n")
            batch.stdin.flush()
            batch.stdout.readline()
            content = batch.stdout.read(int(size))
            batch.stdout.read(1)
            for flag in hits(content):
                flags[scope, kind.decode(), flag] += 1
        batch.stdin.close()
    if batch.returncode:
        raise SystemExit("Git object screening failed.")
    print("Object inventory", sorted(summary.items()))
    print("Object pattern counts", sorted(flags.items()) or "none")
    historical = set()
    restricted = set()
    for commit in git("rev-list", "--all").splitlines():
        for entry in git("ls-tree", "-rz", "--name-only", commit.decode()).split(b"\0"):
            name = entry.decode()
            if name in INTERNAL_DOCS:
                historical.add(name)
            if RESTRICTED.search(name):
                restricted.add(name)
    print("Historical internal documents", ", ".join(sorted(historical)) or "none")
    print("Historical restricted artifact path count", len(restricted))
    return bool(historical or restricted or flags)


def is_release_screenshot(name, content):
    if name != "docs/assets/cpai-research.png" or not content.startswith(b"\x89PNG\r\n\x1a\n"):
        return False
    offset = 8
    while offset + 12 <= len(content):
        size, kind = struct.unpack_from(">I4s", content, offset)
        if kind not in {b"IHDR", b"IDAT", b"IEND", b"sRGB", b"gAMA", b"cHRM", b"pHYs"}:
            return False
        offset += size + 12
        if kind == b"IEND":
            return size == 0 and offset == len(content)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true", help="Also screen every local Git object")
    parser.add_argument("--manifest", type=Path, help="Screen paths in a candidate inventory")
    args = parser.parse_args()
    if args.manifest:
        paths = sorted(set(args.manifest.read_text().splitlines()))
    else:
        paths = sorted(set(git("ls-files", "-z").decode().split("\0")) - {""})
    flags = Counter()
    for name in paths:
        if Path(name).is_absolute() or ".." in Path(name).parts:
            flags["invalid inventory path"] += 1
            continue
        if name in INTERNAL_DOCS or RESTRICTED.search(name):
            flags["internal or restricted path"] += 1
            continue
        path = Path(name)
        if path.is_symlink():
            flags["symbolic link"] += 1
            continue
        if not path.is_file():
            flags["missing inventory file"] += 1
            continue
        if name == "scripts/cpai-public-audit.py":
            continue
        content = path.read_bytes()
        flags.update(hits(content))
        if len(content) > 2_000_000 or (b"\0" in content and not is_release_screenshot(name, content)):
            flags["binary or oversized file"] += 1
    print(f"Tracked paths screened: {len(paths)}. Pattern counts: {dict(flags) or 'none'}.")
    history_flag = object_inventory() if args.history else False
    return int(bool(flags or history_flag))


if __name__ == "__main__":
    raise SystemExit(main())
