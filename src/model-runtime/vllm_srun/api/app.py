"""HTTP routes of the runtime contract (``openapi.yaml``)."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable
from http import HTTPStatus
from pathlib import Path
from typing import Any, TypeVar

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

from ..errors import RequestError, RuntimeServiceError
from ..plugins.decisions import as_systemone
from ..runtime import Runtime
from ..timing import ServerTiming
from . import schemas, wire

OPENAPI_PATH = Path(__file__).with_name("openapi.yaml")
_SURROGATE_ESCAPE = re.compile(rb"\\u[dD][89a-fA-F]")
# The contract version (``info.version`` in openapi.yaml), reported to clients.
API_VERSION = "5.0.0"
# Recorded for a request whose client disconnected before its answer (nginx's code).
CLIENT_CLOSED = 499

T = TypeVar("T")


class JSON(Response):
    media_type = "application/json"

    def render(self, content: Any) -> bytes:
        return json.dumps(
            content, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode("utf-8")


def non_finite() -> RuntimeServiceError:
    return RuntimeServiceError(
        "internal_error", "the model produced a non-finite number"
    )


def respond(content: Any, status: int = 200) -> Response:
    """A JSON response; one holding NaN or infinity becomes the contract's 500."""
    try:
        return JSON(content, status_code=status)
    except ValueError:
        error = non_finite()
        return JSON(error.body(), status_code=error.status)


def respond_bundle(content: dict[str, Any]) -> Response:
    """A bundle response; a task whose result holds NaN or infinity alone answers 500."""
    try:
        return JSON(content)
    except ValueError:
        results = []
        for result in content["results"]:
            try:
                json.dumps(result, allow_nan=False)
                results.append(result)
            except ValueError:
                error = non_finite()
                results.append(
                    {"id": result["id"], "status": error.status, **error.body()}
                )
        return JSON({**content, "results": results})


def stamped(response: Response, timing: ServerTiming, started: float) -> Response:
    """``response`` with its request's ``Server-Timing`` header; ``started`` is the handler's start."""
    response.headers["server-timing"] = timing.header(time.perf_counter() - started)
    return response


def create_app(runtime: Runtime, systemone_schema: str | None = None) -> Starlette:
    """The runtime's routes; ``systemone_schema`` overrides the process's System One schema."""
    schema: str = systemone_schema or str(
        getattr(runtime.config, "systemone_schema", schemas.SCHEMA_50)
    )

    def observe(endpoint: str, status: int, started: float) -> None:
        runtime.metrics.requests.labels(endpoint=endpoint, status=str(status)).inc()
        runtime.metrics.request_seconds.labels(endpoint=endpoint).observe(
            time.perf_counter() - started
        )

    def surface_route(
        surface: str, systemone: bool = False
    ) -> Callable[[Request], Awaitable[Response]]:
        async def handle(request: Request) -> Response:
            endpoint = request.url.path
            started = time.perf_counter()
            timing = ServerTiming()
            status = 200
            decisions = surface == "decisions"
            try:
                body, size = await _read_json(
                    request, runtime.config.max_request_bytes, decisions
                )
                read: schemas.Read | None = None
                if decisions:
                    try:
                        read = schemas.read(schema, endpoint, body, request.headers)
                    except schemas.ReadError as exc:
                        raise RuntimeServiceError("invalid_request", str(exc)) from exc
                    body = read.body
                timing.parse = time.perf_counter() - started
                outcome = await until_disconnect(
                    request, runtime.call(surface, body, size, timing)
                )
                if outcome is None:
                    status = CLIENT_CLOSED
                    return Response(status_code=CLIENT_CLOSED)
                status, response = outcome
                if systemone:
                    status, response = as_systemone(status, response)
                headers: dict[str, str] = {}
                if decisions and status == HTTPStatus.OK:
                    response = schemas.answer(read, response)
                elif decisions:
                    status, response, headers = schemas.error(
                        schema,
                        endpoint,
                        status,
                        response,
                        endpoint == schemas.PATH_BATCH,
                    )
                serializing = time.perf_counter()
                answer = respond(response, status)
                answer.headers.update(headers)
                timing.serialize = time.perf_counter() - serializing
                status = answer.status_code
                return stamped(answer, timing, started)
            except RuntimeServiceError as exc:
                status, failure, headers = exc.status, exc.body(), {}
                if decisions:
                    status, failure, headers = schemas.error(
                        schema,
                        endpoint,
                        status,
                        failure,
                        endpoint == schemas.PATH_BATCH,
                    )
                refused = JSON(failure, status_code=status)
                refused.headers.update(headers)
                return stamped(refused, timing, started)
            except ClientDisconnect:
                # The client left while still sending its body.
                status = CLIENT_CLOSED
                return Response(status_code=CLIENT_CLOSED)
            except Exception:
                # Starlette answers an exception that leaves the handler with 500.
                status = 500
                raise
            finally:
                observe(endpoint, status, started)

        return handle

    async def bundle(request: Request) -> Response:
        started = time.perf_counter()
        timing = ServerTiming()
        status = 200
        try:
            body, size = await _read_json(request, runtime.config.max_request_bytes)
            timing.parse = time.perf_counter() - started
            outcome = await until_disconnect(
                request, runtime.bundle(body, size, timing)
            )
            if outcome is None:
                status = CLIENT_CLOSED
                return Response(status_code=CLIENT_CLOSED)
            status, response = outcome
            serializing = time.perf_counter()
            answer = (
                respond_bundle(response)
                if status == HTTPStatus.OK
                else respond(response, status)
            )
            timing.serialize = time.perf_counter() - serializing
            return stamped(answer, timing, started)
        except RuntimeServiceError as exc:
            status = exc.status
            return stamped(JSON(exc.body(), status_code=exc.status), timing, started)
        except ClientDisconnect:
            # The client left while still sending its body.
            status = CLIENT_CLOSED
            return Response(status_code=CLIENT_CLOSED)
        except Exception:
            # Starlette answers an exception that leaves the handler with 500.
            status = 500
            raise
        finally:
            observe(request.url.path, status, started)

    async def models(request: Request) -> Response:
        # The first call imports every plugin to describe it; /health must not wait for that.
        cards = await run_in_threadpool(runtime.model_cards)
        return JSON(
            {
                "object": "list",
                "api_version": API_VERSION,
                "data": cards,
                "limits": {
                    "max_bundle_tasks": runtime.config.max_bundle_tasks,
                    "max_request_bytes": runtime.config.max_request_bytes,
                },
                "models": schemas.listing(
                    schema,
                    cards,
                    [
                        listed(card)
                        for card in cards
                        if "decisions" in card.get("surfaces", [])
                    ],
                ),
            }
        )

    def only_model() -> str | None:
        """The served model's ID; a process serving several lists them in ``models``."""
        return runtime.served[0].served_id if len(runtime.served) == 1 else None

    async def health(request: Request) -> Response:
        body: dict[str, Any] = {
            "api_version": API_VERSION,
            "status": runtime.health.state,
            "reason": runtime.health.reason,
            "model": only_model(),
        }
        if len(runtime.served) > 1:
            body["models"] = runtime.health.describe()
        return JSON(body, status_code=200 if runtime.health.ready else 503)

    async def live(request: Request) -> Response:
        stalls = runtime.stalls()
        if stalls:
            return JSON(
                {
                    "api_version": API_VERSION,
                    "status": "stalled",
                    "reason": "; ".join(stalls),
                },
                status_code=503,
            )
        return JSON({"api_version": API_VERSION, "status": "alive"})

    async def metrics(request: Request) -> Response:
        runtime.metrics.queue_depth.set(
            sum(
                served.scheduler.depth()
                for served in runtime.served
                if served.scheduler
            )
        )
        runtime.metrics.ready.set(1 if runtime.health.ready else 0)
        runtime.metrics.live.set(0 if runtime.stalls() else 1)
        return Response(
            runtime.metrics.render(), media_type="text/plain; version=0.0.4"
        )

    async def openapi(request: Request) -> Response:
        return PlainTextResponse(
            OPENAPI_PATH.read_text(encoding="utf-8"), media_type="application/yaml"
        )

    return Starlette(
        routes=[
            Route("/v1/decisions", surface_route("decisions"), methods=["POST"]),
            Route(
                "/v1/systemone",
                surface_route("decisions", systemone=True),
                methods=["POST"],
            ),
            Route(
                "/v1/systemone/batch",
                surface_route("decisions", systemone=True),
                methods=["POST"],
            ),
            Route("/v1/classify", surface_route("classify"), methods=["POST"]),
            Route("/v1/embeddings", surface_route("embeddings"), methods=["POST"]),
            Route("/v1/rerank", surface_route("rerank"), methods=["POST"]),
            Route("/v1/bundle", bundle, methods=["POST"]),
            Route("/v1/models", models, methods=["GET"]),
            Route("/health", health, methods=["GET"]),
            Route("/health/live", live, methods=["GET"]),
            Route("/metrics", metrics, methods=["GET"]),
            Route("/openapi.yaml", openapi, methods=["GET"]),
        ],
        exception_handlers={404: _not_found, 405: _not_allowed},
    )


async def until_disconnect(request: Request, work: Awaitable[T]) -> T | None:
    """``work``'s result, or None once the client disconnects first.

    Then ``work`` is cancelled, which cancels its jobs' futures, so the
    scheduler skips their batches that have not run yet and stops the one
    running at its next layer.

    A disconnect observed in the same turn as the work's outcome still wins:
    the client is gone, so the caller answers 499 instead of the work. The
    work's discarded outcome is consumed, so the loop does not report it
    unretrieved, and it never reaches the caller. That includes a failure the
    work raises after its cancellation.
    """
    task = asyncio.ensure_future(work)
    left = asyncio.ensure_future(_disconnected(request))
    disconnected = False
    try:
        done, _pending = await asyncio.wait(
            (task, left), return_when=asyncio.FIRST_COMPLETED
        )
        disconnected = left in done
    finally:
        left.cancel()
        if not task.done():
            task.cancel()
            task.add_done_callback(_consume)
    if disconnected:
        _consume(left)
        _consume(task)
        return None
    return task.result() if task.done() else None


def _consume(task: asyncio.Task[Any]) -> None:
    """Retrieve a finished task's outcome, so the loop does not report it unretrieved."""
    if task.done() and not task.cancelled():
        task.exception()


async def _disconnected(request: Request) -> None:
    """Return when the client disconnects; the body has been read already."""
    while (await request.receive())["type"] != "http.disconnect":
        pass


def listed(card: dict[str, Any]) -> dict[str, str]:
    """A decisions model as System One's model list describes one (``models`` in GET /v1/models)."""
    kinds = ", ".join(card.get("question_types") or [])
    inputs = ", ".join(card.get("modalities") or ["text"])
    return {
        "name": str(card.get("id", "")),
        "description": f"{card.get('family', 'decision')} decision model ({kinds}; reads {inputs})",
        "release_date": "",
    }


async def _read_json(
    request: Request, limit: int, wire_forms: bool = False
) -> tuple[Any, int]:
    """The parsed body and its size in bytes as sent.

    With ``wire_forms`` (the decisions routes) the body may be compressed
    (one layer of gzip or zstd) and may be ``multipart/form-data`` with image
    parts, which become the assets' bytes (``wire``).
    """
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > limit:
        raise RuntimeServiceError(
            "request_too_large", f"the request body exceeds {limit} bytes"
        )
    coding = (
        wire.content_encoding(request.headers.getlist("content-encoding"))
        if wire_forms
        else None
    )
    chunks = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise RuntimeServiceError(
                "request_too_large", f"the request body exceeds {limit} bytes"
            )
        chunks.append(chunk)
    raw = b"".join(chunks)
    files: dict[str, tuple[str | None, bytes]] | None = None
    try:
        if coding is not None:
            raw = await run_in_threadpool(wire.decode, raw, coding, limit)
        mark = (
            wire.boundary(request.headers.get("content-type")) if wire_forms else None
        )
        if mark is not None:
            raw, files = wire.multipart(raw, mark)
    except RequestError as exc:
        raise RuntimeServiceError.invalid(exc) from exc
    try:
        body = json.loads(raw.decode("utf-8"))
        # Strict UTF-8 cannot carry a surrogate, so only a \uD800-\uDFFF escape
        # can leave an unpaired one that no tokenizer accepts. Only a body with
        # such an escape is re-encoded to find out.
        if _SURROGATE_ESCAPE.search(raw):
            json.dumps(body, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError as exc:
        raise RuntimeServiceError(
            "invalid_request", "the request contains an unpaired surrogate"
        ) from exc
    except (UnicodeDecodeError, ValueError) as exc:
        raise RuntimeServiceError(
            "invalid_request", f"the request body is not JSON: {exc}"
        ) from exc
    except RecursionError as exc:
        # How deep a body may nest is the interpreter's limit, not the contract's.
        raise RuntimeServiceError(
            "invalid_request", "the request body is nested too deeply"
        ) from exc
    if files is not None:
        try:
            wire.attach_parts(body, files)
        except RequestError as exc:
            raise RuntimeServiceError.invalid(exc) from exc
    return body, size


async def _not_found(request: Request, exc: Exception) -> Response:
    return JSONResponse(
        {
            "error": {
                "code": "invalid_request",
                "message": f"no route {request.url.path}",
            }
        },
        404,
    )


async def _not_allowed(request: Request, exc: Exception) -> Response:
    return JSONResponse(
        {"error": {"code": "invalid_request", "message": "method not allowed"}}, 405
    )
