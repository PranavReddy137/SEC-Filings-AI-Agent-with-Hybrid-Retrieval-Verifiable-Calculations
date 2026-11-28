from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Final, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_QUERY_CHARS = 2_000
EVIDENCE_ID: Final = "foundation:synthetic-issuer:fy2024:revenue"


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)


class Mode(StrEnum):
    MOCK = "mock"
    LOCAL = "local"
    HOSTED = "hosted"


class FailureCode(StrEnum):
    INVALID_INPUT = "invalid_input"
    HOSTED_DISABLED = "hosted_disabled"
    MODEL_UNAVAILABLE = "model_unavailable"
    LOCAL_DISABLED = "local_disabled"
    PROVIDER_FAILED = "provider_failed"
    LIMIT_EXCEEDED = "limit_exceeded"
    DEADLINE_EXCEEDED = "deadline_exceeded"


class RunLimits(Contract):
    max_input_tokens: Annotated[int, Field(ge=1, le=4096)] = 4096
    max_output_tokens: Annotated[int, Field(ge=1, le=512)] = 128
    max_reasoning_tokens: Literal[0] = 0
    max_requests: Annotated[int, Field(ge=0, le=1)] = 1
    max_retries: Literal[0] = 0
    max_tool_calls: Annotated[int, Field(ge=0, le=1)] = 1
    wall_seconds: Annotated[float, Field(gt=0, le=30)] = 5.0


class QueryIn(Contract):
    text: Annotated[str, Field(min_length=1, max_length=MAX_QUERY_CHARS)]
    fixture: Literal["foundation"] = "foundation"
    mode: Mode = Mode.MOCK

    @field_validator("text", mode="before")
    @classmethod
    def validate_text(cls, value: object) -> str:
        if not isinstance(value, str) or len(value) > MAX_QUERY_CHARS:
            raise ValueError("Invalid query text")
        value.encode("utf-8")
        return value.strip()


class Evidence(Contract):
    id: Literal["foundation:synthetic-issuer:fy2024:revenue"] = EVIDENCE_ID
    title: Literal["Synthetic issuer FY2024 fixture"] = "Synthetic issuer FY2024 fixture"
    kind: Literal["synthetic_fixture"] = "synthetic_fixture"
    period_start: date
    period_end: date
    metric: Literal["revenue"] = "revenue"
    value: Decimal
    currency: Literal["USD"] = "USD"
    unit: Literal["dollars"] = "dollars"


class ExecutionEvent(Contract):
    schema_version: Literal[1] = 1
    run_id: UUID
    seq: Literal[1] = 1
    stage: Literal["query"] = "query"
    kind: Literal["completed"] = "completed"
    outcome: Literal["answered", "abstained", "failed"]
    mode: Mode
    elapsed_ms: Annotated[int, Field(ge=0)]
    provider_calls: Annotated[int, Field(ge=0, le=1)]
    tool_calls: Annotated[int, Field(ge=0, le=1)]
    external_calls: Literal[0] = 0
    evidence_ids: tuple[Literal["foundation:synthetic-issuer:fy2024:revenue"], ...] = ()
    error_code: FailureCode | None = None


class QueryOut(Contract):
    schema_version: Literal[1] = 1
    request_id: UUID
    status: Literal["answered", "abstained", "failed"]
    provider_mode: Mode
    fixture: Literal["foundation"] = "foundation"
    data_kind: Literal["synthetic_fixture"] = "synthetic_fixture"
    answer: str | None = None
    evidence: tuple[Evidence, ...] = ()
    error_code: FailureCode | None = None
    external_calls: Literal[0] = 0
    cost_micro_usd: Literal[0] = 0
    event: ExecutionEvent


class InputError(Contract):
    schema_version: Literal[1] = 1
    status: Literal["failed"] = "failed"
    error_code: Literal[FailureCode.INVALID_INPUT] = FailureCode.INVALID_INPUT
    external_calls: Literal[0] = 0
