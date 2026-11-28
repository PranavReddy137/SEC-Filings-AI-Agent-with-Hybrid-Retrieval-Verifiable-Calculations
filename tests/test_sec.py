import json
from collections.abc import Callable
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from sec_cases import APPLE, MICROSOFT, STAMP, fill, html, number, submission

from cpai.data.models import DataError, digest
from cpai.sec.acquire import Acquirer, Cache, Get, limit_for, metadata_urls
from cpai.sec.corpus import Request, SecStore, _consistent_rounded_fact, select
from cpai.sec.facts import company_index, parse
from cpai.sec.scope import (
    calendar,
    discover,
    expansion_issuer,
    facts_url,
    history_names,
    submissions_url,
)

CONTACT = "synthetic-test@example.invalid"


def test_exact_issuer_calendar_and_discovery() -> None:
    issuer, filings = discover(APPLE, submission(APPLE))
    assert issuer.ticker == "AAPL"
    assert len(filings) == 8
    assert filings[3].reported.start == date(2023, 10, 1)
    assert calendar(MICROSOFT)[3].start == date(2023, 7, 1)
    assert [p.fp for p in calendar(APPLE)[:4]] == ["Q1", "Q2", "Q3", "FY"]
    with pytest.raises(DataError, match="sec_issuer_mismatch"):
        discover(MICROSOFT, submission(APPLE))
    bad = json.loads(submission(APPLE))
    bad["filings"]["recent"]["primaryDocument"][0] = "//example.invalid/evil.htm"
    with pytest.raises(DataError, match="invalid_sec_primary_document"):
        discover(APPLE, json.dumps(bad).encode())


@pytest.mark.parametrize(
    "bad",
    [
        "http://data.sec.gov/submissions/CIK0000320193.json",
        "https://data.sec.gov.evil/submissions/CIK0000320193.json",
        "https://www.sec.gov/Archives/edgar/data/320193/000000000000000000/cpai.htm?query",
        "https://www.sec.gov/Archives/edgar/data/320193/000000000000000000/../cpai.htm",
    ],
)
def test_refuses_unapproved_urls(bad: str) -> None:
    with pytest.raises(DataError, match="sec_url_not_allowed"):
        limit_for(bad)


def _response(url: str) -> bytes:
    for cik in (APPLE, MICROSOFT):
        if url == submissions_url(cik):
            return submission(cik)
        if url == facts_url(cik):
            return json.dumps({"cik": cik, "facts": {}}).encode()
    raise AssertionError(url)


def test_sequential_rate_retry_and_verified_cache(tmp_path: Path) -> None:
    stamp = 1000.0
    sent = []
    cache = Cache(tmp_path / "raw")

    def wait(delay: float) -> None:
        nonlocal stamp
        stamp += delay

    def get(
        url: str, ua: str, limit: int, timeout: float, meter: Callable[[int], None]
    ) -> tuple[int, str, bytes, float]:
        assert CONTACT in ua and limit == limit_for(url) and 0 < timeout <= 25
        sent.append(stamp)
        if len(sent) == 1:
            return 429, "", b"", 5
        body = _response(url)
        meter(len(body))
        return 200, "application/json", body, 0

    acquisition = Acquirer(cache, get=get, now=lambda: stamp, sleep=wait, monotonic=lambda: stamp)
    stats = acquisition.fetch("metadata", CONTACT)
    assert stats == {
        "requests": 5,
        "body_bytes": sum(len(_response(u)) for u in metadata_urls()),
        "unknown_body_bytes_max": 0,
        "acquired": 4,
        "reused": 0,
    }
    assert sent[1] - sent[0] >= 5
    assert all(b - a >= 1 for a, b in zip(sent, sent[1:], strict=False))
    assert acquisition.fetch("metadata", CONTACT)["reused"] == 4 and len(sent) == 5
    with pytest.raises(DataError, match="sec_exact_plan_required"):
        acquisition.fetch("filings", CONTACT, "bad")
    path = cache.root / "objects" / cache.require(metadata_urls()[0]).sha256
    path.write_bytes(b"corrupted")
    with pytest.raises(DataError, match="sec_cache_corrupt"):
        acquisition.fetch("metadata", CONTACT)


@pytest.mark.parametrize("http_status", [301, 403, 429])
def test_denial_and_redirect_stop_and_cannot_resume(tmp_path: Path, http_status: int) -> None:
    calls = 0

    def get(*_args: object) -> tuple[int, str, bytes, float]:
        nonlocal calls
        calls += 1
        return http_status, "", b"", 60

    typed: Get = get
    client = Acquirer(Cache(tmp_path / "raw"), get=typed)
    with pytest.raises(DataError, match="sec_access_denied_or_redirected|sec_rate_limited"):
        client.fetch("metadata", CONTACT)
    with pytest.raises(DataError, match="sec_batch_stopped"):
        client.fetch("metadata", CONTACT)
    assert calls == 1


def test_bad_media_and_metadata_never_commit(tmp_path: Path) -> None:
    cache = Cache(tmp_path / "raw")
    url = submissions_url(APPLE)
    for media, body in (
        ("text/html", submission(APPLE)),
        ("application/json", b"{"),
        ("application/json", b""),
    ):
        with pytest.raises(DataError):
            cache.put(url, media, body, STAMP)
        assert cache.lookup(url) is None


def test_inline_period_visible_anchor_nested_table_and_dedup() -> None:
    filing = discover(APPLE, submission(APPLE))[1][1]
    source = html(filing)
    doc = parse(filing, source, digest(source), {})
    chosen = next(f for f in doc.facts if f.metric == "revenue")
    assert chosen.value == Decimal("1234000000")
    assert (chosen.taxonomy, chosen.decimals, chosen.scale) == (
        "http://fasb.org/us-gaap/2025",
        "-6",
        6,
    )
    cell = next(b for b in doc.blocks if b.id == chosen.block_id)
    assert (cell.kind, cell.item, cell.source.line, cell.row, cell.column, cell.headers) == (
        "cell",
        "ITEM 1",
        chosen.inline.line,
        3,
        2,
        ("date",),
    )
    assert sum(b.text == "Present as millions of dollars." for b in doc.blocks) == 1
    assert any(b.kind == "footnote" for b in doc.blocks)
    assert any(b.text == "nested label" for b in doc.blocks)
    assert any(f.metric == "net_income" and f.value == Decimal("-15000000") for f in doc.facts)
    assert any(
        f.metric == "cash" and f.period is not None and f.period.start is None for f in doc.facts
    )
    assert any(
        f.metric == "operating_cash_flow" and f.period is not None and f.period.fp == "YTD"
        for f in doc.facts
    )
    assert any(f.metric == "operating_income" and not f.context.consolidated for f in doc.facts)
    assert any(f.metric == "gross_profit" and f.status == "unverified" for f in doc.facts)


def test_visible_fact_resolves_to_its_retained_continuation_paragraph() -> None:
    filing = discover(APPLE, submission(APPLE))[1][1]
    markup = (
        '<div><ix:continuation id="narrative"><p><span>Reported revenue was '
        + number("RevenueFromContractWithCustomerExcludingAssessedTax", "313")
        + " million.</span></p></ix:continuation></div>"
    )
    source = html(filing).replace(b"</body>", markup.encode() + b"</body>")
    doc = parse(filing, source, digest(source), {})
    fact = next(f for f in doc.facts if f.raw == "313")
    assert fact.status == "anchored"
    anchor = next(b for b in doc.blocks if b.id == fact.block_id)
    assert anchor.kind == "paragraph" and anchor.text == "Reported revenue was 313 million."
    assert any(f.metric == "gross_profit" and f.block_id is None for f in doc.facts)


def test_company_facts_exact_match_and_conflict() -> None:
    filing = discover(APPLE, submission(APPLE))[1][3]
    tag = "RevenueFromContractWithCustomerExcludingAssessedTax"
    row = dict(
        val=1234000000,
        accn=filing.accession,
        end=str(filing.reported.end),
        start=str(filing.reported.start),
        form=filing.form,
    )
    source = html(filing)
    good = company_index({"us-gaap": {tag: {"units": {"USD": [row, row]}}}})
    assert (
        next(
            f for f in parse(filing, source, digest(source), good).facts if f.metric == "revenue"
        ).company_facts
        == "agree"
    )
    bad = company_index({"us-gaap": {tag: {"units": {"USD": [row, dict(row, val=2)]}}}})
    assert (
        next(
            f for f in parse(filing, source, digest(source), bad).facts if f.metric == "revenue"
        ).status
        == "conflicting"
    )


def test_precision_reconciliation_requires_compatible_concept_and_company_facts() -> None:
    filing = discover(APPLE, submission(APPLE))[1][3]
    source = html(filing)
    fact = next(f for f in parse(filing, source, digest(source), {}).facts if f.metric == "revenue")
    precise = fact.model_copy(update={"company_facts": "agree"})
    rounded = precise.model_copy(
        update={
            "value": Decimal("1.2E+9"),
            "decimals": "-8",
            "company_facts": "different",
            "status": "conflicting",
        }
    )
    assert _consistent_rounded_fact(rounded, precise)
    assert not _consistent_rounded_fact(rounded, precise.model_copy(update={"tag": "Revenues"}))
    assert not _consistent_rounded_fact(
        rounded, precise.model_copy(update={"company_facts": "absent"})
    )
    assert not _consistent_rounded_fact(
        rounded, precise.model_copy(update={"value": Decimal("1.25E+9")})
    )
    assert not _consistent_rounded_fact(
        rounded, precise.model_copy(update={"value": Decimal("1.26E+9")})
    )


def test_wrong_dei_and_transform_error_are_diagnosed() -> None:
    filing = discover(APPLE, submission(APPLE))[1][0]
    raw = html(filing).replace(b">2024</ix:nonNumeric>", b">2020</ix:nonNumeric>")
    with pytest.raises(DataError, match="sec_filing_dei_mismatch"):
        parse(filing, raw, digest(raw), {})
    raw = html(filing).replace(b">1,234</ix:nonFraction>", b">1,23</ix:nonFraction>")
    assert parse(filing, raw, digest(raw), {}).issues["sec_invalid_financial_number"] == 2


def test_quarterly_dei_taxonomy_namespace() -> None:
    filing = discover(APPLE, submission(APPLE))[1][0]
    source = html(filing).replace(
        b"http://xbrl.sec.gov/dei/2025", b"http://xbrl.sec.gov/dei/2021q4"
    )
    assert b"http://xbrl.sec.gov/dei/2021q4" in source
    assert parse(filing, source, digest(source), {}).filing == filing


def test_acceptance_before_filing_after_weekend() -> None:
    raw = json.loads(submission(APPLE))
    recent = raw["filings"]["recent"]
    recent["filingDate"][0] = "2024-01-08"
    recent["acceptanceDateTime"][0] = "2024-01-05T23:30:00Z"
    assert any(f.filed_on == date(2024, 1, 8) for f in discover(APPLE, json.dumps(raw).encode())[1])


def test_expansion_issuer_identity_accepts_sec_conformed_names() -> None:
    visa = {"cik": 1403161, "name": "VISA INC.", "tickers": ["V"]}
    assert expansion_issuer("0001403161", visa).ticker == "V"
    costco = {"cik": "0000909832", "name": "COSTCO WHOLESALE CORP /NEW", "tickers": ["COST"]}
    assert expansion_issuer("0000909832", costco).ticker == "COST"
    exxon: dict[str, object] = {"cik": 34088, "name": "EXXON MOBIL CORP", "tickers": []}
    assert expansion_issuer("0000034088", exxon).ticker == "XOM"
    with pytest.raises(DataError, match="sec_issuer_mismatch"):
        expansion_issuer("0000034088", dict(exxon, tickers=["OTHER"]))
    with pytest.raises(DataError, match="sec_issuer_mismatch"):
        expansion_issuer("0001403161", dict(visa, tickers=[]))


def test_historical_pages_must_be_for_the_exact_issuer() -> None:
    cik = "0000019617"
    page = {"name": f"CIK{cik}-submissions-001.json", "filingTo": "2024-09-30"}
    old = {"name": f"CIK{cik}-submissions-005.json", "filingTo": "2021-12-31"}
    inventory = {"filings": {"files": [page, old]}}
    assert history_names(cik, json.dumps(inventory).encode()) == (page["name"],)
    page["name"] = "CIK0000002488-submissions-001.json"
    with pytest.raises(DataError, match="invalid_sec_history_inventory"):
        history_names(cik, json.dumps(inventory).encode())


def _request(cik: str = APPLE) -> Request:
    return Request(cik=cik, metric="revenue", period=calendar(cik)[3], as_of=STAMP.date())


def test_resumable_pilot_switch_and_provenance(tmp_path: Path) -> None:
    store = fill(Cache(tmp_path / "raw"))
    path = tmp_path / "pilot.json"
    store.prepare(path)

    def interrupt(_document: object) -> None:
        raise RuntimeError("simulated crash")

    with pytest.raises(RuntimeError, match="simulated crash"):
        store.stage(path, interrupt)
    with pytest.raises(FileNotFoundError):
        store.active()
    snapshot, reused = store.stage(path)
    assert reused == 1 and len(snapshot.documents) == 16
    store.activate(snapshot)
    assert store.stage(path) == (snapshot, 16)
    assert store.active() == snapshot
    r = select(store, snapshot, _request())
    assert r.value == Decimal(1234000000) and r.filing and r.filing.reported == calendar(APPLE)[3]
    comparison = _request().model_copy(
        update={"comparative_accession": snapshot.acquisition.filings[7].accession}
    )
    assert select(store, snapshot, comparison).value == Decimal(1100000000)
    assert select(store, snapshot, _request(MICROSOFT)).value == Decimal(1234000000)
    too_early = _request().model_copy(update={"as_of": date(2025, 1, 1)})
    assert select(store, snapshot, too_early).reason == "unavailable_at_cutoff"
    approximate = too_early.model_copy(update={"availability": "acceptance_approximation"})
    assert select(store, snapshot, approximate).status == "selected"
    assert (
        select(store, snapshot, _request().model_copy(update={"metric": "gross_profit"})).reason
        == "missing_evidence"
    )
    assert (
        select(
            store,
            snapshot,
            _request().model_copy(
                update={
                    "metric": "total_liabilities",
                    "period": _request().period.model_copy(
                        update={"kind": "instant", "start": None}
                    ),
                }
            ),
        ).reason
        == "missing_observation"
    )
    assert r.artifact
    (store.cache.root / "objects" / r.artifact.sha256).unlink()
    assert select(store, snapshot, _request()).reason == "missing_evidence"
    with pytest.raises(FileNotFoundError):
        store.stage(path)
    assert store.active() == snapshot


def test_missing_raw_file_prevents_manifest(tmp_path: Path) -> None:
    store = SecStore(Cache(tmp_path / "raw"))
    with pytest.raises(DataError, match="sec_asset_missing"):
        store.prepare(tmp_path / "pilot.json")


@pytest.mark.parametrize("status", [200, 302])
def test_https_transport_counts_bytes_and_refuses_redirect_following(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    from io import BytesIO

    from cpai.sec.acquire import https_get

    class Response(BytesIO):
        status: int

        def getheader(self, name: str) -> str | None:
            return {
                "Content-Type": "application/json; charset=UTF-8",
                "Location": "https://example.invalid/redirect",
            }.get(name)

    class Connection:
        def __init__(self, host: str, **_kwargs: object) -> None:
            assert host == "data.sec.gov"

        def request(self, method: str, path: str, headers: dict[str, str]) -> None:
            assert method == "GET" and path == "/submissions/CIK0000320193.json"
            assert headers["Accept-Encoding"] == "identity"
            assert headers["User-Agent"] == CONTACT

        def getresponse(self) -> Response:
            response = Response(b"abcdef")
            response.status = status
            return response

        def close(self) -> None:
            pass

    monkeypatch.setattr("http.client.HTTPSConnection", Connection)
    chunks: list[int] = []
    if status == 200:
        with pytest.raises(DataError, match="sec_response_size"):
            https_get(submissions_url(APPLE), CONTACT, 4, 2, chunks.append)
        assert sum(chunks) == 5
    else:
        assert https_get(submissions_url(APPLE), CONTACT, 4, 2, chunks.append)[0] == 302
        assert not chunks


def test_amendment_stays_unlinked_and_original_remains_accessible(tmp_path: Path) -> None:
    cache = Cache(tmp_path / "raw")
    payload = json.loads(submission(APPLE))
    recent = payload["filings"]["recent"]
    for key, value in (
        ("reportDate", "2024-09-28"),
        ("form", "10-K/A"),
        ("accessionNumber", f"{APPLE}-25-000099"),
        ("filingDate", "2025-01-31"),
        ("acceptanceDateTime", "2025-01-31T21:00:00Z"),
        ("primaryDocument", "cpai-amendment.htm"),
        ("isInlineXBRL", 0),
    ):
        recent[key].append(value)
    cache.put(submissions_url(APPLE), "application/json", json.dumps(payload).encode(), STAMP)
    store = fill(cache, reuse_apple_submissions=True)
    path = tmp_path / "pilot.json"
    manifest = store.prepare(path)
    assert sum(f.form.endswith("/A") for f in manifest.filings) == 1
    snapshot, _ = store.stage(path)
    assert select(store, snapshot, _request()).status == "selected"
    latest = _request().model_copy(update={"vintage": "known_as_of"})
    assert select(store, snapshot, latest).reason == "unlinked_amendment"
    earlier = latest.model_copy(
        update={
            "as_of": date(2024, 12, 5),
            "availability": "acceptance_approximation",
        }
    )
    assert select(store, snapshot, earlier).status == "selected"


@pytest.mark.parametrize(
    ("amounts", "expected_reason", "expected_value"),
    [
        ((None, None), "reported_nil", None),
        ((None, "0"), "conflicting_observations", None),
        (("0", "0"), None, Decimal(0)),
        (("1", "0"), "conflicting_observations", None),
    ],
)
def test_sec_duplicate_nil_and_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    amounts: tuple[str | None, str | None],
    expected_reason: str | None,
    expected_value: Decimal | None,
) -> None:
    import sec_cases

    from cpai.sec.scope import SecFiling

    def source(filing: SecFiling) -> bytes:
        raw = html(filing)
        for key, amount in zip(("now", "prev"), amounts, strict=True):
            tag = "RevenueFromContractWithCustomerExcludingAssessedTax"
            if filing.reported == calendar(APPLE)[3]:
                extra = 'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:nil="true"'
                raw = raw.replace(
                    number(tag, "1,234", key).encode(),
                    number(tag, amount or "", key, extra if amount is None else "").encode(),
                )
        return raw

    monkeypatch.setattr(sec_cases, "html", source)
    store = fill(Cache(tmp_path / "raw"))
    path = tmp_path / "pilot.json"
    store.prepare(path)
    snapshot, _ = store.stage(path)
    selected = select(store, snapshot, _request())
    assert (selected.reason, selected.value) == (expected_reason, expected_value)


def test_unknown_metric_returns_typed_gap(tmp_path: Path) -> None:
    store = fill(Cache(tmp_path / "raw"))
    path = tmp_path / "pilot.json"
    store.prepare(path)
    snapshot, _ = store.stage(path)
    request = _request().model_copy(update={"metric": "unsupported"})
    assert select(store, snapshot, request).reason == "unsupported_metric"


def test_foreign_measure_element_cannot_supply_currency() -> None:
    filing = discover(APPLE, submission(APPLE))[1][3]
    source = html(filing).replace(b"xbrli:measure", b"dei:measure")
    with pytest.raises(DataError, match="sec_empty_parsed_document"):
        parse(filing, source, digest(source), {})


def test_database_parity_detects_unexpected_matching_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    import re

    from cpai.sec import postgres

    def query(role: str, sql: str) -> str:
        encoded = re.search(r"decode\('([a-f0-9]+)', 'hex'\)", sql)
        assert role == "cpai_query" and encoded
        scope = json.loads(bytes.fromhex(encoded[1]))
        return json.dumps({"facts": [dict()] if scope[2] == "revenue" else []})

    monkeypatch.setattr(postgres, "_run", query)
    with pytest.raises(DataError, match="sec_database_fact_mismatch"):
        postgres.verify_facts("a" * 64, "0000320193-24-000123", "revenue", ())
