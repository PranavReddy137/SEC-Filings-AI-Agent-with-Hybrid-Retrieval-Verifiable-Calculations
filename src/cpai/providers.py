from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from time import monotonic
from typing import Protocol

from cpai.config import Settings
from cpai.contracts import FailureCode, Mode, QueryIn, RunLimits


class Route(StrEnum):
    REVENUE = "revenue"
    UNSUPPORTED = "unsupported"


class Provider(Protocol):
    def complete(self, text: str, *, limits: RunLimits, timeout_seconds: float) -> Route: ...


class MockProvider:
    def complete(self, text: str, *, limits: RunLimits, timeout_seconds: float) -> Route:
        normalized = " ".join(text.casefold().split()).removesuffix("?").removesuffix(".")
        if normalized in {"show fixture revenue", "what is fixture revenue"}:
            return Route.REVENUE
        return Route.UNSUPPORTED


class ProviderError(Exception):
    def __init__(self, code: FailureCode, calls: int = 0) -> None:
        self.code = code
        self.calls = calls
        super().__init__(code.value)


class Gateway:
    def __init__(
        self, mock: Provider | None = None, *, clock: Callable[[], float] = monotonic
    ) -> None:
        self._mock = mock if mock is not None else MockProvider()
        self.clock = clock

    def route(self, query: QueryIn, settings: Settings, deadline: float) -> Route:
        if query.mode == Mode.HOSTED:
            raise ProviderError(FailureCode.HOSTED_DISABLED)
        if query.mode == Mode.LOCAL:
            code = (
                FailureCode.LOCAL_DISABLED
                if _weights_present(settings.local_weights)
                else FailureCode.MODEL_UNAVAILABLE
            )
            raise ProviderError(code)
        limits = settings.limits
        # The mock has no tokenizer. UTF-8 bytes are conservative fixture work units.
        if not limits.max_requests or len(query.text.encode("utf-8")) > limits.max_input_tokens:
            raise ProviderError(FailureCode.LIMIT_EXCEEDED)
        remaining = deadline - self.clock()
        if remaining <= 0:
            raise ProviderError(FailureCode.DEADLINE_EXCEEDED)
        try:
            route = self._mock.complete(query.text, limits=limits, timeout_seconds=remaining)
        except TimeoutError:
            raise ProviderError(FailureCode.DEADLINE_EXCEEDED, calls=1) from None
        except Exception:
            raise ProviderError(FailureCode.PROVIDER_FAILED, calls=1) from None
        if self.clock() >= deadline:
            raise ProviderError(FailureCode.DEADLINE_EXCEEDED, calls=1)
        if not isinstance(route, Route):
            raise ProviderError(FailureCode.PROVIDER_FAILED, calls=1)
        if len(route.value.encode("utf-8")) > limits.max_output_tokens:
            raise ProviderError(FailureCode.LIMIT_EXCEEDED, calls=1)
        return route


def _weights_present(weights: Path | None) -> bool:
    if weights is None:
        return False
    try:
        model_root = Path.cwd() / ".local/models"
        candidate = weights.absolute()
        if not candidate.is_relative_to(model_root):
            return False
        path = candidate.resolve()
        return path.is_relative_to(model_root) and path.is_file()
    except (OSError, RuntimeError, ValueError):
        return False
