"""Shared HTTP contracts and the isolated local research worker."""

import os
import signal
import subprocess
import sys
from contextlib import suppress
from datetime import date
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, field_validator

from cpai.agent.answer import ResearchAnswer
from cpai.agent.generation import DeterministicGenerator, LocalSynthesisGenerator
from cpai.agent.harness import TIME_CAP, RunTrace, Status, run_agent
from cpai.agent.research import (
    Calculation,
    FinancialPoint,
    RetrievalProfile,
    local_disclosure_search,
)
from cpai.agent.verification import QuoteClaim
from cpai.budget import Identifier
from cpai.contracts import MAX_QUERY_CHARS, Contract
from cpai.data.models import FiscalPeriod, Vintage
from cpai.retrieval.search import normalize_query
from cpai.sec.acquire import Cache
from cpai.sec.corpus import Availability, SecStore

BODY_LIMIT = 8 * 1024
RESPONSE_LIMIT = 1024 * 1024
LOCAL_SOCKET = Path(".local/cpai-db/.s.PGSQL.5432")
OVERLAY = Path(".local/cpai-m2/site-packages")
ResearchMode = Literal["mock", "local"]
ErrorCode = Literal[
    "invalid_input",
    "invalid_host",
    "origin_denied",
    "unsupported_media_type",
    "request_too_large",
    "busy",
    "local_unconfigured",
    "research_unavailable",
    "deadline_exceeded",
    "execution_failed",
    "not_found",
    "method_not_allowed",
]


class ResearchRequest(Contract):
    question: Annotated[str, Field(min_length=1, max_length=MAX_QUERY_CHARS)]
    as_of: date
    mode: ResearchMode = "mock"
    availability: Availability = "observed"
    vintage: Vintage = "original"

    @field_validator("question")
    @classmethod
    def valid_question(cls, value: str) -> str:
        return normalize_query(value)


class DisclosureGap(Contract):
    ticker: str
    period: FiscalPeriod
    reason: str


class ResearchResponse(Contract):
    run_id: UUID
    status: Status
    reason: str | None
    data_kind: Literal["sec_edgar", "synthetic_sec_fixture"] | None = None
    as_of: date | None = None
    availability: Availability | None = None
    vintage: Vintage | None = None
    effective_cutoff: date | None = None
    financial: tuple[FinancialPoint, ...] = ()
    calculations: tuple[Calculation, ...] = ()
    narrative_claims: tuple[QuoteClaim, ...] = ()
    answer: ResearchAnswer = ResearchAnswer()
    disclosure_gaps: tuple[DisclosureGap, ...] = ()
    trace: RunTrace


class ErrorResponse(Contract):
    request_id: UUID
    code: ErrorCode
    message: str


class WorkerInput(Contract):
    request_id: UUID
    research: ResearchRequest
    local_scope: Identifier | None


class CorpusUnavailable(OSError):
    pass


def run_research(job: WorkerInput, *, store: SecStore | None = None) -> ResearchResponse:
    query = job.research
    store = store or SecStore(Cache())
    try:
        snapshot = store.active()
    except (OSError, ValueError):
        raise CorpusUnavailable from None
    profile: RetrievalProfile = "scoped-fixed"
    if query.mode == "local" and job.local_scope is None:
        raise ValueError("local_unconfigured")
    generator = (
        LocalSynthesisGenerator(job.local_scope)
        if query.mode == "local" and job.local_scope
        else DeterministicGenerator()
    )
    run = run_agent(
        query.question,
        store,
        snapshot,
        local_disclosure_search(store, snapshot, profile),
        generator,
        mode=query.mode,
        retrieval_profile=profile,
        as_of=query.as_of,
        availability=query.availability,
        vintage=query.vintage,
        run_id=job.request_id,
        recovery_search=local_disclosure_search(store, snapshot, profile, recovery=True),
    )
    result = run.result
    return ResearchResponse(
        run_id=run.trace.run_id,
        status=run.trace.status,
        reason=run.trace.reason,
        data_kind=snapshot.source_kind,
        as_of=query.as_of,
        availability=query.availability,
        vintage=query.vintage,
        effective_cutoff=result.effective_cutoff if result else None,
        financial=result.financial if result else (),
        calculations=result.calculations if result else (),
        narrative_claims=run.claims,
        answer=run.answer,
        disclosure_gaps=tuple(
            DisclosureGap(ticker=row.ticker, period=row.period, reason=row.gap)
            for row in (result.disclosures if result else ())
            if row.gap is not None
        ),
        trace=run.trace,
    )


def run_worker(job: WorkerInput) -> ResearchResponse:
    # The worker and its psql/llama.cpp children share a group. The API can
    # terminate that group if an encoder, driver or tool misses its deadline.
    with subprocess.Popen(
        [sys.executable, "-m", "cpai.application"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        env={
            "PATH": os.defpath,
            "PYTHONPATH": str(OVERLAY.resolve()),
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HUB_OFFLINE": "1",
            "LANGSMITH_TRACING": "false",
            "LANGCHAIN_TRACING_V2": "false",
            "LANGGRAPH_TELEMETRY_ENABLED": "false",
        },
    ) as process:
        try:
            output, _ = process.communicate(job.model_dump_json().encode(), timeout=TIME_CAP)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            raise TimeoutError from None
    if process.returncode == 2:
        raise CorpusUnavailable
    if process.returncode != 0 or len(output) > RESPONSE_LIMIT:
        raise OSError("research_worker_failed")
    response = ResearchResponse.model_validate_json(output)
    if response.run_id != job.request_id or response.trace.run_id != job.request_id:
        raise ValueError("research_worker_mismatch")
    return response


if __name__ == "__main__":
    try:
        request = WorkerInput.model_validate_json(sys.stdin.buffer.read(BODY_LIMIT * 2))
        print(run_research(request).model_dump_json())
    except CorpusUnavailable:
        sys.exit(2)
    except (OSError, ValueError):
        sys.exit(1)
