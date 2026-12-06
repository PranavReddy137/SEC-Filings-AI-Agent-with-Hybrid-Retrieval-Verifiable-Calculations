from typing import Literal
from uuid import UUID, uuid4

from cpai.config import Settings
from cpai.contracts import Evidence, ExecutionEvent, FailureCode, QueryIn, QueryOut
from cpai.fixture import FOUNDATION_REVENUE
from cpai.providers import Gateway, ProviderError, Route


def query_fixture(
    request: QueryIn, settings: Settings, gateway: Gateway, *, request_id: UUID | None = None
) -> QueryOut:
    start = gateway.clock()
    request_id, run_id = request_id or uuid4(), uuid4()
    status: Literal["answered", "abstained", "failed"]
    provider_calls = tool_calls = 0
    error_code = None
    evidence: tuple[Evidence, ...] = ()
    answer = None
    try:
        route = gateway.route(request, settings, start + settings.limits.wall_seconds)
        provider_calls = 1
        if route == Route.REVENUE:
            if not settings.limits.max_tool_calls:
                raise ProviderError(FailureCode.LIMIT_EXCEEDED, calls=1)
            fact = FOUNDATION_REVENUE
            evidence = (fact,)
            tool_calls = 1
            answer = (
                f"The synthetic issuer's FY{fact.period_end.year} revenue was USD {fact.value:,}."
            )
            status = "answered"
        else:
            answer = "The synthetic foundation fixture only supports its FY2024 revenue question."
            status = "abstained"
    except ProviderError as exc:
        status = "failed"
        error_code = exc.code
        provider_calls = exc.calls
    return QueryOut(
        request_id=request_id,
        status=status,
        provider_mode=request.mode,
        answer=answer,
        evidence=evidence,
        error_code=error_code,
        event=ExecutionEvent(
            run_id=run_id,
            outcome=status,
            mode=request.mode,
            elapsed_ms=max(0, int((gateway.clock() - start) * 1000)),
            provider_calls=provider_calls,
            tool_calls=tool_calls,
            evidence_ids=tuple(item.id for item in evidence),
            error_code=error_code,
        ),
    )
