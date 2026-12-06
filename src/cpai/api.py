"""Loopback-only HTTP interface for cpai."""

import asyncio
import json
import logging
import os
from collections.abc import Awaitable, Callable
from contextlib import suppress
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import Field, TypeAdapter
from starlette.exceptions import HTTPException

from cpai.agent.assets import MODEL, ROOT
from cpai.application import (
    BODY_LIMIT,
    LOCAL_SOCKET,
    OVERLAY,
    CorpusUnavailable,
    ErrorCode,
    ErrorResponse,
    ResearchRequest,
    ResearchResponse,
    WorkerInput,
    run_worker,
)
from cpai.budget import Identifier
from cpai.config import Settings
from cpai.contracts import MAX_QUERY_CHARS, Contract, QueryIn, QueryOut
from cpai.providers import Gateway
from cpai.query import query_fixture
from cpai.retrieval import postgres
from cpai.retrieval.model import DEFAULT_MODEL
from cpai.sec.acquire import Cache
from cpai.sec.corpus import SecStore
from cpai.workspace import compose_workspace

LOG = logging.getLogger("uvicorn.error")
HOSTS = {"localhost", "localhost:8000", "127.0.0.1", "127.0.0.1:8000"}
MESSAGES: dict[ErrorCode, tuple[int, str]] = {
    "invalid_input": (422, "Provide a valid question, filing cutoff and supported options."),
    "invalid_host": (400, "Use the configured loopback address."),
    "origin_denied": (403, "Send queries from a local client without an Origin header."),
    "unsupported_media_type": (415, "Send an application/json request body."),
    "request_too_large": (413, "The request exceeds 8 KiB."),
    "busy": (503, "Another research request is running. Try again when it finishes."),
    "local_unconfigured": (503, "Local generation requires a current operator-approved scope."),
    "research_unavailable": (503, "The active local filing corpus is unavailable."),
    "deadline_exceeded": (504, "The research request reached its deadline."),
    "execution_failed": (500, "The local research worker could not complete the request."),
    "not_found": (404, "The endpoint does not exist."),
    "method_not_allowed": (405, "This method is unavailable for the endpoint."),
}


class Health(Contract):
    status: Literal["ok"] = "ok"


class FixtureRequest(Contract):
    text: Annotated[str, Field(min_length=1, max_length=MAX_QUERY_CHARS)]


class Readiness(Contract):
    status: Literal["ready", "unavailable"]
    fixture: Literal[True] = True
    corpus_available: bool
    retrieval_prerequisites_present: bool
    local_model_present: bool
    local_scope_configured: bool
    financial_ready: bool
    disclosure_ready: bool


def create_app(
    worker: Callable[[WorkerInput], ResearchResponse] = run_worker,
    *,
    local_scope: str | None = None,
    workspace: Path | None = Path(".local/cpai-final/preview"),
) -> FastAPI:
    if local_scope is not None:
        TypeAdapter(Identifier).validate_python(local_scope)
    app = FastAPI(title="cpai", version="0.1.0", redoc_url=None, docs_url=None)
    slot = Lock()

    def failure(request: Request, code: ErrorCode) -> JSONResponse:
        status, message = MESSAGES[code]
        request.state.outcome = code
        error = ErrorResponse(request_id=request.state.request_id, code=code, message=message)
        return JSONResponse(error.model_dump(mode="json"), status_code=status)

    @app.middleware("http")
    async def observe(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request.state.request_id = uuid4()
        start = monotonic()
        response: Response
        if request.headers.get("host") not in HOSTS:
            response = failure(request, "invalid_host")
        elif (
            request.method not in {"GET", "HEAD"}
            and (origin := request.headers.get("origin")) is not None
            and not (
                request.url.path == "/v1/workspace/research"
                and origin == f"http://{request.headers['host']}"
            )
        ):
            response = failure(request, "origin_denied")
        else:
            try:
                response = await call_next(request)
            except Exception:
                response = failure(request, "execution_failed")
        response.headers["X-Request-ID"] = str(request.state.request_id)
        response.headers["Cache-Control"] = "no-store"
        LOG.info(
            "%s",
            json.dumps(
                {
                    "event": "request_completed",
                    "request_id": str(request.state.request_id),
                    "endpoint": getattr(request.state, "endpoint", "unmatched"),
                    "http_status": response.status_code,
                    "outcome": getattr(request.state, "outcome", None),
                    "latency_ms": round((monotonic() - start) * 1000),
                    **getattr(request.state, "metrics", {}),
                }
            ),
        )
        return response

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        code: ErrorCode = "method_not_allowed" if exc.status_code == 405 else "not_found"
        return failure(request, code)

    @app.get("/healthz")
    async def health(request: Request) -> Health:
        request.state.endpoint = "health"
        return Health()

    @app.get("/readyz", response_model=Readiness, responses={503: {"model": Readiness}})
    def readiness(request: Request) -> JSONResponse:
        request.state.endpoint = "readiness"
        try:
            snapshot = SecStore(Cache()).active()
            ready = True
        except (OSError, ValueError):
            ready = False
        prerequisites = (
            LOCAL_SOCKET.is_socket()
            and (DEFAULT_MODEL / "model.onnx").is_file()
            and OVERLAY.is_dir()
        )
        disclosure_ready = False
        if ready and prerequisites:
            with suppress(OSError, ValueError):
                disclosure_ready = postgres.active(snapshot.source_kind).corpus == snapshot.id
        result = Readiness(
            status="ready" if ready else "unavailable",
            corpus_available=ready,
            retrieval_prerequisites_present=prerequisites,
            financial_ready=ready,
            disclosure_ready=disclosure_ready,
            local_model_present=(ROOT / MODEL).is_file(),
            local_scope_configured=local_scope is not None,
        )
        return JSONResponse(result.model_dump(mode="json"), status_code=200 if ready else 503)

    async def body(request: Request) -> bytes | JSONResponse:
        if request.headers.get("content-type", "").split(";", 1)[0].strip() != "application/json":
            return failure(request, "unsupported_media_type")
        payload = bytearray()
        try:
            async with asyncio.timeout(3):
                async for chunk in request.stream():
                    if len(payload) + len(chunk) > BODY_LIMIT:
                        return failure(request, "request_too_large")
                    payload.extend(chunk)
        except TimeoutError:
            return failure(request, "deadline_exceeded")
        return bytes(payload)

    error_docs: dict[int | str, dict[str, type[ErrorResponse]]] = {
        status: {"model": ErrorResponse} for status, _ in MESSAGES.values()
    }

    def json_request(model: type[Contract]) -> dict[str, object]:
        return {
            "requestBody": {
                "required": True,
                "content": {"application/json": {"schema": model.model_json_schema()}},
            }
        }

    @app.post(
        "/v1/research",
        response_model=ResearchResponse,
        responses=error_docs,
        openapi_extra=json_request(ResearchRequest),
    )
    @app.post("/v1/workspace/research", include_in_schema=False, response_model=None)
    async def research(request: Request) -> ResearchResponse | JSONResponse:
        request.state.endpoint = "research"
        payload = await body(request)
        if isinstance(payload, JSONResponse):
            return payload
        try:
            query = ResearchRequest.model_validate_json(payload)
        except ValueError:
            return failure(request, "invalid_input")
        if query.mode == "local" and local_scope is None:
            return failure(request, "local_unconfigured")
        if not slot.acquire(blocking=False):
            return failure(request, "busy")
        try:
            result = await run_in_threadpool(
                worker,
                WorkerInput(
                    request_id=request.state.request_id, research=query, local_scope=local_scope
                ),
            )
        except TimeoutError:
            return failure(request, "deadline_exceeded")
        except CorpusUnavailable:
            return failure(request, "research_unavailable")
        except (OSError, ValueError):
            return failure(request, "execution_failed")
        finally:
            slot.release()
        if result.status == "failed" and result.reason == "deadline_exceeded":
            return failure(request, "deadline_exceeded")
        request.state.outcome = result.status
        request.state.metrics = {
            "mode": result.trace.provider_mode,
            "model": result.trace.model,
            "route": result.trace.route,
            "tool_calls": result.trace.tool_calls,
            "generation_attempts": result.trace.generation_attempts,
            "agent_ms": result.trace.elapsed_ms,
        }
        if request.url.path == "/v1/workspace/research":
            store = SecStore(Cache())
            try:
                snapshot = store.active()
                projection = await run_in_threadpool(
                    compose_workspace,
                    {
                        "id": str(result.run_id),
                        "question": query.question,
                        "response": result.model_dump(mode="json"),
                        "trace": result.trace.model_dump(mode="json"),
                    },
                    store,
                    snapshot,
                )
            except (OSError, ValueError):
                return failure(request, "research_unavailable")
            return JSONResponse(projection | {"origin": "Local SEC research"})
        return result

    @app.post(
        "/v1/fixture",
        response_model=QueryOut,
        responses=error_docs,
        openapi_extra=json_request(FixtureRequest),
    )
    async def fixture(request: Request) -> QueryOut | JSONResponse:
        request.state.endpoint = "fixture"
        payload = await body(request)
        if isinstance(payload, JSONResponse):
            return payload
        try:
            query = QueryIn(text=FixtureRequest.model_validate_json(payload).text)
        except ValueError:
            return failure(request, "invalid_input")
        result = query_fixture(query, Settings(), Gateway(), request_id=request.state.request_id)
        request.state.outcome = result.status
        return result

    if workspace is not None and workspace.is_dir():
        app.mount("/workspace", StaticFiles(directory=workspace, html=True), name="workspace")
    return app


app = create_app(local_scope=os.environ.get("CPAI_LOCAL_SCOPE"))
