"""Offline-readable SEC object cache and a bounded, explicitly enabled HTTPS transport."""

import fcntl
import http.client
import json
import os
import re
import signal
import ssl
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import AwareDatetime, Field

from cpai.contracts import Contract
from cpai.data.models import DataError, Digest, Issuer, canonical, digest
from cpai.data.store import _store_once, _sync_dir, _temporary, read_file, safe_path
from cpai.sec.scope import (
    EXPANSION,
    HISTORY_FILENAME,
    PILOT,
    SEC_API,
    SecFiling,
    company_facts,
    discover,
    facts_url,
    history_names,
    json_object,
    submission_columns,
    submissions_url,
)

MIB = 1024 * 1024
ROOT = Path(".local/cpai-sec")
Stage = Literal["metadata", "history", "filings"]
Scope = Literal["pilot", "m1"]
METADATA_SECONDS = {"pilot": 180, "m1": 360}
PRIMARY_SECONDS = {"pilot": 600, "m1": 900}
HISTORY_SECONDS = 420
CHECKPOINTS = (5, 10, 20)
ISSUERS = (*PILOT, *EXPANSION)
Media = Literal["application/json", "text/html", "application/xhtml+xml"]
CONTACT = re.compile(r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
ARCHIVE_PATH = re.compile(
    r"/Archives/edgar/data/([0-9]{1,10})/[0-9]{18}/[A-Za-z0-9][A-Za-z0-9._-]{0,119}\.html?"
)


class Artifact(Contract):
    url: str
    sha256: Digest
    size: Annotated[int, Field(gt=0, le=24 * MIB)]
    media: Media
    acquired_at: AwareDatetime


def metadata_urls(scope: Scope = "pilot") -> tuple[str, ...]:
    ciks = PILOT if scope == "pilot" else EXPANSION
    return tuple(url(cik) for cik in ciks for url in (submissions_url, facts_url))


def is_metadata(url: str) -> bool:
    return url in metadata_urls() or url in metadata_urls("m1") or is_history(url)


def is_history(url: str) -> bool:
    match = HISTORY_FILENAME.fullmatch(url.removeprefix(f"{SEC_API}/submissions/"))
    return url.startswith(f"{SEC_API}/submissions/") and match is not None and match[1] in ISSUERS


def limit_for(url: str) -> int:
    if is_metadata(url):
        return (8 if "/submissions/" in url else 24) * MIB
    parts = urlsplit(url)
    archive = ARCHIVE_PATH.fullmatch(parts.path)
    if archive and (parts.scheme, parts.netloc, parts.query, parts.fragment) == (
        "https",
        "www.sec.gov",
        "",
        "",
    ):
        issuer = archive[1].zfill(10)
        if issuer in PILOT:
            return 12 * MIB
        if issuer in EXPANSION:
            return 24 * MIB
    raise DataError("sec_url_not_allowed")


def validate_body(url: str, media: str, body: bytes) -> None:
    if not 0 < len(body) <= limit_for(url):
        raise DataError("sec_response_size")
    if is_history(url) and media == "application/json":
        submission_columns(json_object(body))
        return
    for cik in (*PILOT, *EXPANSION):
        if url == submissions_url(cik) and media == "application/json":
            if cik in PILOT:
                discover(cik, body)
            else:
                obj = json_object(body)
                if str(obj.get("cik", "")).zfill(10) != cik:
                    raise DataError("sec_issuer_mismatch")
            return
        if url == facts_url(cik) and media == "application/json":
            company_facts(cik, body)
            return
    if (
        not is_metadata(url)
        and media in ("text/html", "application/xhtml+xml")
        and re.search(rb"<html[\s>]", body[:32768], re.I)
        and re.search(rb"</html\s*>\s*$", body, re.I)
    ):
        return
    raise DataError("sec_response_format")


def _replace(path: Path, data: bytes) -> None:
    with _temporary(path.parent, data) as tmp:
        os.replace(tmp, safe_path(path))
        _sync_dir(path.parent)


class Cache:
    def __init__(self, root: Path = ROOT) -> None:
        self.root = safe_path(root)

    def _record(self, url: str) -> Path:
        limit_for(url)
        return self.root / "records" / digest(url.encode())

    def raw(self, ref: Artifact) -> bytes:
        if ref.size > limit_for(ref.url):
            raise DataError("sec_cache_corrupt")
        raw = read_file(self.root / "objects" / ref.sha256, ref.size)
        if (len(raw), digest(raw)) != (ref.size, ref.sha256):
            raise DataError("sec_cache_corrupt")
        return raw

    def lookup(self, url: str) -> Artifact | None:
        try:
            ref = Artifact.model_validate_json(read_file(self._record(url), 4096))
        except FileNotFoundError:
            return None
        if ref.url != url:
            raise DataError("sec_cache_corrupt")
        self.raw(ref)
        return ref

    def require(self, url: str) -> Artifact:
        ref = self.lookup(url)
        if ref is None:
            raise DataError("sec_asset_missing")
        return ref

    def put(self, url: str, media: str, body: bytes, acquired_at: datetime) -> Artifact:
        validate_body(url, media, body)
        ref = Artifact.model_validate(
            dict(url=url, media=media, size=len(body), sha256=digest(body), acquired_at=acquired_at)
        )
        for name in ("objects", "records"):
            safe_path(self.root / name).mkdir(mode=0o700, parents=True, exist_ok=True)
        _store_once(self.root / "objects" / ref.sha256, body)
        _store_once(self._record(url), canonical(ref))
        return ref

    def history_urls(self, cik: str) -> tuple[str, ...]:
        raw = self.raw(self.require(submissions_url(cik)))
        return tuple(f"{SEC_API}/submissions/{name}" for name in history_names(cik, raw))

    def issuer_metadata(self, cik: str, *, expanded: bool) -> tuple[str, ...]:
        baseline = (submissions_url(cik), facts_url(cik))
        return (*baseline, *(self.history_urls(cik) if expanded else ()))

    def discover(self, cik: str, *, expanded: bool) -> tuple[Issuer, tuple[SecFiling, ...]]:
        raw = self.raw(self.require(submissions_url(cik)))
        history = (
            tuple(self.raw(self.require(url)) for url in self.history_urls(cik)) if expanded else ()
        )
        return discover(cik, raw, expanded=expanded, history=history)

    def plan(self, issuer_count: int = 2) -> tuple[SecFiling, ...]:
        filings = tuple(
            f
            for cik in ISSUERS[:issuer_count]
            for f in self.discover(cik, expanded=issuer_count != 2)[1]
        )
        if len({f.accession for f in filings}) != len(filings):
            raise DataError("duplicate_sec_primary_url")
        return filings

    def primary_batch(self, scope: Scope, checkpoint: int | None) -> tuple[SecFiling, ...]:
        if scope == "pilot" and checkpoint is None:
            return self.plan()
        if scope != "m1" or checkpoint is None or checkpoint not in CHECKPOINTS:
            raise DataError("invalid_sec_checkpoint")
        previous = (2, *CHECKPOINTS)[CHECKPOINTS.index(checkpoint)]
        prior_urls = {f.url for f in self.plan(previous)}
        batch = tuple(f for f in self.plan(checkpoint) if f.url not in prior_urls)
        return batch

    def batch_urls(
        self, stage: Stage, scope: Scope, checkpoint: int | None = None
    ) -> tuple[str, ...]:
        if stage == "metadata":
            return metadata_urls(scope)
        if stage == "history":
            if scope != "m1" or checkpoint is not None:
                raise DataError("invalid_sec_history_scope")
            return tuple(
                url
                for cik in ISSUERS
                if self.lookup(submissions_url(cik))
                for url in self.history_urls(cik)
            )
        return tuple(f.url for f in self.primary_batch(scope, checkpoint))


@contextmanager
def deadline(seconds: float) -> Iterator[None]:
    def expire(_signum: int, _frame: object) -> None:
        raise TimeoutError("sec_deadline")

    old = signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _retry_delay(value: str | None) -> float:
    if value is None:
        return 3
    try:
        if re.fullmatch(r"[0-9]{1,8}", value):
            return max(3, int(value))
        stamp = parsedate_to_datetime(value)
        return max(3, (stamp - datetime.now(UTC)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return 31


def https_get(
    url: str, user_agent: str, limit: int, timeout: float, meter: Callable[[int], None]
) -> tuple[int, str, bytes, float]:
    if not 0 < limit <= limit_for(url):
        raise DataError("sec_response_size")
    parts = urlsplit(url)
    # http.client uses direct HTTPS with default certificate validation and no redirect logic.
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    tls.load_default_certs()
    connection = http.client.HTTPSConnection(parts.netloc, timeout=min(timeout, 10), context=tls)
    try:
        with deadline(timeout):
            connection.request(
                "GET",
                parts.path,
                headers={
                    "User-Agent": user_agent,
                    "Accept-Encoding": "identity",
                    "Connection": "close",
                    "Accept": "application/json"
                    if is_metadata(url)
                    else "text/html, application/xhtml+xml",
                },
            )
            with connection.getresponse() as response:
                status = response.status
                if status != 200:
                    return status, "", b"", _retry_delay(response.getheader("Retry-After"))
                media = (response.getheader("Content-Type") or "").split(";")[0].strip().lower()
                if response.getheader("Content-Encoding") not in (None, "identity"):
                    raise DataError("sec_content_encoding")
                header = response.getheader("Content-Length")
                if header is not None and (
                    not re.fullmatch(r"[0-9]{1,10}", header)
                    or not 0 < int(header) <= limit
                    or response.getheader("Transfer-Encoding") is not None
                ):
                    raise DataError("sec_response_size")
                if response.getheader("Transfer-Encoding") not in (None, "chunked"):
                    raise DataError("sec_content_encoding")
                body = bytearray()
                while len(body) <= limit:
                    chunk = response.read1(min(65536, limit + 1 - len(body)))
                    if not chunk:
                        break
                    meter(len(chunk))
                    body.extend(chunk)
                if len(body) > limit or (header is not None and len(body) != int(header)):
                    raise DataError("sec_response_size")
                return status, media, bytes(body), 0
    finally:
        connection.close()


Get = Callable[[str, str, int, float, Callable[[int], None]], tuple[int, str, bytes, float]]


class Acquirer:
    def __init__(
        self,
        cache: Cache,
        get: Get = https_get,
        now: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cache = cache
        self.get = get
        self.now = now
        self.sleep = sleep
        self.monotonic = monotonic

    def fetch(
        self,
        stage: Stage,
        contact: str,
        plan_digest: str | None = None,
        *,
        scope: Scope = "pilot",
        batch: str | None = None,
        checkpoint: int | None = None,
    ) -> dict[str, int]:
        if not CONTACT.fullmatch(contact) or len(contact) > 150:
            raise DataError("sec_contact_required")
        if batch is not None and (scope != "m1" or not re.fullmatch(r"retry-[1-9]", batch)):
            raise DataError("invalid_sec_batch_id")
        root = self.cache.root
        safe_path(root).mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(safe_path(root / "fetch.lock"), os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600)
        with os.fdopen(fd) as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise DataError("sec_fetch_already_running") from exc
            urls = self.cache.batch_urls(stage, scope, checkpoint)
            if (stage != "metadata" or scope == "m1") and plan_digest != url_digest(urls):
                raise DataError("sec_exact_plan_required")
            until = self.monotonic() + batch_seconds(stage, scope)
            suffix = f"-{batch}" if batch else ""
            ledger_path = root / f"{stage}-{url_digest(urls)}{suffix}.json"
            try:
                ledger = json_object(read_file(ledger_path, 32768))
            except FileNotFoundError:
                ledger = {"attempts": {}, "bytes": 0, "stop": None}
            ledger["unknown_body_bytes_max"] = ledger.get("unknown_body_bytes_max", 0) + ledger.pop(
                "inflight_body_limit", 0
            )
            if ledger["stop"]:
                raise DataError("sec_batch_stopped")
            attempts: dict[str, int] = ledger["attempts"]
            reused = acquired = 0
            rate_path = root / "next-request"

            def save() -> None:
                _replace(ledger_path, json.dumps(ledger, sort_keys=True).encode())

            def meter(n: int) -> None:
                ledger["bytes"] += n

            for url in urls:
                if self.cache.lookup(url):
                    reused += 1
                    continue
                while True:
                    if attempts.get(url, 0) >= 2:
                        raise DataError("sec_attempt_limit")
                    try:
                        next_request = float(read_file(rate_path, 64))
                    except FileNotFoundError:
                        next_request = 0.0
                    delay = max(next_request - self.now(), 0)
                    if self.monotonic() + delay + 1 >= until:
                        raise DataError("sec_batch_timeout")
                    self.sleep(delay)
                    timeout = min(25.0, until - self.monotonic())
                    # Before a connection, durably reserve the full timeout plus an interval.
                    # After it finishes, release the unused time and retain any retry delay.
                    _replace(rate_path, str(self.now() + timeout + 1.05).encode())
                    attempts[url] = attempts.get(url, 0) + 1
                    ledger["inflight_body_limit"] = limit_for(url) + 1
                    save()
                    retry = 0.0
                    try:
                        try:
                            status, media, body, retry = self.get(
                                url,
                                f"cpai financial research ({contact})",
                                limit_for(url),
                                timeout,
                                meter,
                            )
                        except (OSError, http.client.HTTPException):
                            status, media, body, retry = 0, "", b"", 3
                    finally:
                        ledger["inflight_body_limit"] = 0
                        _replace(rate_path, str(self.now() + max(1.05, min(30.0, retry))).encode())
                        save()
                    if status == 200:
                        self.cache.put(url, media, body, datetime.now(UTC))
                        acquired += 1
                        break
                    if status in (401, 403, 451) or 300 <= status < 400:
                        ledger["stop"] = "denial_or_redirect"
                        save()
                        raise DataError("sec_access_denied_or_redirected")
                    if status == 429 and (retry > 30 or attempts[url] >= 2):
                        ledger["stop"] = "rate_limit"
                        save()
                        raise DataError("sec_rate_limited")
                    if status not in (0, 429, 500, 502, 503, 504) or retry > 30:
                        raise DataError("sec_http_failure")
            return {
                "requests": sum(attempts.values()),
                "body_bytes": ledger["bytes"],
                "unknown_body_bytes_max": ledger["unknown_body_bytes_max"],
                "acquired": acquired,
                "reused": reused,
            }


def url_digest(urls: tuple[str, ...]) -> str:
    return digest(json.dumps(urls, separators=(",", ":")).encode())


def batch_seconds(stage: Stage, scope: Scope) -> int:
    if stage == "metadata":
        return METADATA_SECONDS[scope]
    if stage == "history":
        return HISTORY_SECONDS
    return PRIMARY_SECONDS[scope]
