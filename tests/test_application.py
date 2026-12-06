import json
from collections.abc import Callable
from datetime import date
from decimal import Decimal
from functools import partial
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sec_cases import STAMP, fill
from streamlit.testing.v1 import AppTest

from cpai.api import create_app
from cpai.application import BODY_LIMIT, ResearchResponse, WorkerInput, run_research
from cpai.sec.acquire import Cache

QUESTION = {
    "question": "Compare Apple and Microsoft operating margins for FY2024",
    "as_of": str(STAMP.date()),
}


@pytest.fixture(scope="module")
def runner(tmp_path_factory: pytest.TempPathFactory) -> Callable[[WorkerInput], ResearchResponse]:
    root = tmp_path_factory.mktemp("api")
    store = fill(Cache(root / "raw"))
    manifest = root / "manifest.json"
    store.prepare(manifest)
    snapshot, _ = store.stage(manifest)
    store.activate(snapshot)
    return partial(run_research, store=store)


def test_research_http_citations_cutoff_and_request_id(
    runner: Callable[[WorkerInput], ResearchResponse],
) -> None:
    client = TestClient(create_app(runner), base_url="http://127.0.0.1:8000")
    assert client.get("/healthz").json() == {"status": "ok"}
    response = client.post("/v1/research", json=QUESTION)
    assert response.status_code == 200
    result = ResearchResponse.model_validate_json(response.content)
    assert result.status == "answered" and result.data_kind == "synthetic_sec_fixture"
    assert result.trace.provider_mode == "mock" and result.trace.generation_attempts == 0
    assert result.run_id == result.trace.run_id
    assert str(result.run_id) == response.headers["x-request-id"]
    first = result.financial[0].operands[0].selection
    assert first.artifact and first.artifact.url.startswith("https://www.sec.gov/Archives/")
    assert first.observations[0].block_id == first.evidence[0].id

    early = client.post("/v1/research", json={**QUESTION, "as_of": "2023-01-01"}).json()
    assert early["status"] == "abstained"
    assert early["trace"]["generation_attempts"] == 0
    assert all(p["value"] is None for p in early["financial"])


def test_size_errors_and_local_mode_fail_closed() -> None:
    def timeout(_job: WorkerInput) -> ResearchResponse:
        raise TimeoutError("untrusted detail")

    client = TestClient(create_app(timeout), base_url="http://127.0.0.1:8000")
    for response, status, code in (
        (
            client.post("/v1/research", json={**QUESTION, "question": "?!", "secret": "canary"}),
            422,
            "invalid_input",
        ),
        (
            client.post("/v1/research", json={**QUESTION, "mode": "local"}),
            503,
            "local_unconfigured",
        ),
        (
            client.post(
                "/v1/research",
                content=b"x" * (BODY_LIMIT + 1),
                headers={"Content-Type": "application/json"},
            ),
            413,
            "request_too_large",
        ),
        (
            client.post(
                "/v1/research", json=QUESTION, headers={"Origin": "http://example.invalid"}
            ),
            403,
            "origin_denied",
        ),
        (client.get("/healthz", headers={"Host": "example.invalid"}), 400, "invalid_host"),
        (client.post("/v1/research", json=QUESTION), 504, "deadline_exceeded"),
    ):
        assert response.status_code == status
        assert response.json()["code"] == code
        assert response.json()["request_id"] == response.headers["x-request-id"]
        assert "canary" not in response.text and "untrusted detail" not in response.text


def test_clean_workspace_readiness_and_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    client = TestClient(create_app(), base_url="http://127.0.0.1:8000")
    ready = client.get("/readyz")
    assert ready.status_code == 503 and ready.json()["fixture"]
    fixture = client.post("/v1/fixture", json={"text": "Show fixture revenue"})
    assert fixture.status_code == 200
    assert fixture.json()["data_kind"] == "synthetic_fixture"
    assert fixture.json()["request_id"] == fixture.headers["x-request-id"]
    assert not (tmp_path / ".local").exists()


def test_streamlit_financial_journey(
    runner: Callable[[WorkerInput], ResearchResponse], monkeypatch: pytest.MonkeyPatch
) -> None:
    import cpai.ui as ui

    client = TestClient(create_app(runner), base_url="http://127.0.0.1:8000")

    def in_process_request(path: str, payload: str) -> bytes:
        reply = client.post(path, json=json.loads(payload))
        assert reply.status_code == 200
        return reply.content

    def run_ui() -> None:
        from cpai.ui import main

        main()

    monkeypatch.setattr(ui, "ask", in_process_request)
    app = AppTest.from_function(run_ui, default_timeout=30).run()
    assert app.selectbox[0].value == "Compare operating margins"
    assert app.text_area[0].value == QUESTION["question"]
    app.date_input[0].set_value(date.fromisoformat(QUESTION["as_of"]))
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert [tab.label for tab in app.tabs] == ["Answer", "Filing sources", "Execution trace"]
    assert "Answered with verified evidence" in [sub.value for sub in app.subheader]


def test_financial_display_preserves_decimal_digits() -> None:
    from cpai.ui import amount

    assert amount(Decimal("-1234567890123456789012345678.123"), "USD") == (
        "−$1,234,567,890,123,456,789,012,345,678.123"
    )
    assert amount(Decimal("31.5102"), "percent") == "31.5102%"
    assert amount(Decimal("13.1341"), "percentage_points") == "13.1341 pp"


def test_workspace_origin_checks_are_separate_from_json_api() -> None:
    base = "http://127.0.0.1:8000"

    def timeout(_job: WorkerInput) -> ResearchResponse:
        raise TimeoutError

    client = TestClient(create_app(timeout), base_url=base)
    assert (
        client.post("/v1/workspace/research", json=QUESTION, headers={"Origin": base}).status_code
        == 504
    )
    assert (
        client.post(
            "/v1/workspace/research", json=QUESTION, headers={"Origin": "http://example.invalid"}
        ).status_code
        == 403
    )
    assert client.post("/v1/research", json=QUESTION, headers={"Origin": base}).status_code == 403
