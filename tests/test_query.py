import json
import socket
import urllib.request
from collections.abc import Callable
from pathlib import Path

import pytest
from offline_guard import blocked
from pydantic import ValidationError

from cpai.cli import main
from cpai.config import Settings
from cpai.contracts import EVIDENCE_ID, FailureCode, Mode, QueryIn, RunLimits
from cpai.providers import Gateway, Route
from cpai.query import query_fixture

QUERY = "Show fixture revenue"
CANARY = "private@example.invalid /private/example token_placeholder_canary"


class FakeProvider:
    def __init__(self, action: Callable[[], Route]) -> None:
        self.action = action
        self.calls = 0

    def complete(self, text: str, *, limits: RunLimits, timeout_seconds: float) -> Route:
        self.calls += 1
        return self.action()


def test_network_guard_denies_dns_http_and_socket_creation() -> None:
    with pytest.raises(PermissionError):
        socket.getaddrinfo("example.invalid", 80)
    with pytest.raises(PermissionError):
        urllib.request.urlopen("https://example.invalid/", timeout=1)
    with pytest.raises(PermissionError):
        socket.socket()
    assert blocked == ["socket.getaddrinfo", "urllib.Request", "socket.__new__"]
    blocked.clear()


def test_default_settings_are_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CPAI_MODE", raising=False)
    monkeypatch.setenv("CPAI_HOSTED_ENABLED", "true")
    settings = Settings.from_environment()
    assert settings.mode == Mode.MOCK
    assert settings.hosted_enabled is False
    assert settings.authorized_spend_micro_usd == 0


def test_cli_returns_one_synthetic_fact(capsys: pytest.CaptureFixture[str]) -> None:
    assert (
        main(["query", "--fixture", "foundation", "--mode", "mock", "--text", QUERY, "--json"]) == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "answered"
    assert payload["provider_mode"] == "mock"
    assert payload["data_kind"] == "synthetic_fixture"
    assert payload["evidence"][0]["value"] == "1234567"
    assert [item["id"] for item in payload["evidence"]] == [EVIDENCE_ID]
    assert payload["cost_micro_usd"] == payload["external_calls"] == 0
    assert payload["event"]["external_calls"] == 0
    assert payload["event"]["provider_calls"] == payload["event"]["tool_calls"] == 1
    assert payload["event"]["evidence_ids"] == [EVIDENCE_ID]
    assert QUERY not in json.dumps(payload)


def test_mock_abstains_on_unsupported_text() -> None:
    result = query_fixture(QueryIn(text=f"{CANARY} {QUERY}"), Settings(), Gateway())
    assert result.status == "abstained"
    assert not result.evidence
    assert result.event.tool_calls == 0
    assert CANARY not in result.model_dump_json()


@pytest.mark.parametrize("text", ["", "  ", "a" * 2001, "\udcff"])
def test_rejects_invalid_text(text: str) -> None:
    with pytest.raises(ValidationError):
        QueryIn(text=text)


def test_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError):
        QueryIn.model_validate({"text": QUERY, "budget": 10})


def test_cli_does_not_print_bad_flags(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["query", "--fixture", CANARY, "--text", QUERY])
    assert exc.value.code == 2
    output = capsys.readouterr()
    assert json.loads(output.err)["error_code"] == "invalid_input"
    assert CANARY not in output.err + output.out


@pytest.mark.parametrize(
    ("mode", "code"),
    [(Mode.HOSTED, FailureCode.HOSTED_DISABLED), (Mode.LOCAL, FailureCode.MODEL_UNAVAILABLE)],
)
def test_disabled_modes_do_not_invoke_mock(
    mode: Mode, code: FailureCode, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CPAI_HOSTED_ENABLED", "true")
    monkeypatch.setenv("CPAI_LOCAL_WEIGHTS", ".local/models/missing-test-model.gguf")
    fake = FakeProvider(lambda: Route.REVENUE)
    result = query_fixture(
        QueryIn(text=QUERY, mode=mode), Settings.from_environment(mode), Gateway(fake)
    )
    assert result.error_code == code
    assert result.event.external_calls == result.event.provider_calls == fake.calls == 0


def test_local_weights_are_never_loaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    weights = Path(".local/models/fixture.gguf")
    weights.parent.mkdir(parents=True)
    weights.write_text("fictional")
    result = query_fixture(
        QueryIn(text=QUERY, mode=Mode.LOCAL), Settings(local_weights=weights), Gateway()
    )
    assert result.error_code == FailureCode.LOCAL_DISABLED
    assert result.event.provider_calls == 0


@pytest.mark.parametrize(
    ("exception", "code"),
    [(ValueError, FailureCode.PROVIDER_FAILED), (TimeoutError, FailureCode.DEADLINE_EXCEEDED)],
)
def test_mock_failure_is_sanitized(exception: type[Exception], code: FailureCode) -> None:
    def fail() -> Route:
        raise exception(CANARY)

    fake = FakeProvider(fail)
    result = query_fixture(QueryIn(text=QUERY), Settings(), Gateway(fake))
    assert result.status == "failed"
    assert result.error_code == code
    assert result.event.provider_calls == fake.calls == 1
    assert CANARY not in result.model_dump_json()


def test_late_mock_result_is_discarded() -> None:
    times = iter((0.0, 0.1, 7.0, 7.0))
    result = query_fixture(QueryIn(text=QUERY), Settings(), Gateway(clock=lambda: next(times)))
    assert result.error_code == FailureCode.DEADLINE_EXCEEDED
    assert not result.evidence


@pytest.mark.parametrize(
    ("limits", "provider_calls"),
    [
        (RunLimits(max_requests=0), 0),
        (RunLimits(max_input_tokens=1), 0),
        (RunLimits(max_output_tokens=1), 1),
        (RunLimits(max_tool_calls=0), 1),
    ],
)
def test_mock_execution_limits(limits: RunLimits, provider_calls: int) -> None:
    result = query_fixture(QueryIn(text=QUERY), Settings(limits=limits), Gateway())
    assert result.error_code == FailureCode.LIMIT_EXCEEDED
    assert result.event.provider_calls == provider_calls
    assert result.event.tool_calls == 0
