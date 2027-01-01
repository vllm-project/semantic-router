"""HTTP request boundary and bounded request observation for the simulator."""

import hashlib
from collections import OrderedDict
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from .provider_contract import ContractViolationError, validate_provider_request

SESSION_HEADER = "x-vsr-test-session-id"
_OBSERVED_HEADER_PREFIX = "x-e2e-"
_MAX_REQUEST_STORE_SESSIONS = 32

router = APIRouter()


class RequestStore:
    def __init__(self) -> None:
        self._store: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def record(
        self,
        session_id: str,
        body: dict[str, Any],
        headers: Mapping[str, str] | None,
        raw_body: bytes,
        path: str,
    ) -> None:
        if session_id in self._store:
            self._store.move_to_end(session_id)
        elif len(self._store) >= _MAX_REQUEST_STORE_SESSIONS:
            self._store.popitem(last=False)
        authorization = (headers or {}).get("authorization")
        observed_headers: dict[str, str] = {}
        header_values: dict[str, list[str]] = {}
        for name, value in (headers or {}).items():
            normalized = name.lower()
            if (
                normalized == SESSION_HEADER
                or normalized.startswith(_OBSERVED_HEADER_PREFIX)
                or (
                    normalized == "anthropic-beta"
                    and session_id.startswith("anthropic-per-message-effort-")
                )
            ):
                observed_headers[normalized] = value
                header_values.setdefault(normalized, []).append(value)
        self._store[session_id] = {
            "body": deepcopy(body),
            "body_sha256": hashlib.sha256(raw_body).hexdigest(),
            "body_bytes": len(raw_body),
            # Expose only presence, never the client credential itself. Azure
            # ingress E2E uses this to catch a key leaking to the provider.
            "api_key_present": any(
                name.lower() == "api-key" for name in (headers or {})
            ),
            "path": path,
            # A digest, never the credential itself, so gateway E2E can check
            # which credential reached the provider.
            "authorization_sha256": (
                hashlib.sha256(authorization.encode()).hexdigest()
                if authorization is not None
                else None
            ),
            "headers": observed_headers,
            "header_values": header_values,
        }

    def get(self, session_id: str) -> dict[str, Any] | None:
        observed = self._store.get(session_id)
        if observed is not None:
            self._store.move_to_end(session_id)
            return deepcopy(observed)
        return None


def invalid_request_response(
    message: str, field: str | None = None, protocol: str = ""
) -> JSONResponse:
    if protocol == "anthropic_messages":
        return JSONResponse(
            status_code=400,
            content={
                "type": "error",
                "error": {"type": "invalid_request_error", "message": message},
                "request_id": "req_mock_invalid",
            },
        )
    return JSONResponse(
        status_code=400,
        content={
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "param": field,
                "code": "invalid_request",
            }
        },
    )


async def parse_provider_request(
    request: Request, protocol: str
) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    try:
        body = await request.json()
    except ValueError:
        return None, invalid_request_response(
            "request body is not valid JSON", protocol=protocol
        )
    try:
        return validate_provider_request(protocol, body), None
    except ContractViolationError as error:
        return None, invalid_request_response(str(error), error.field, protocol)


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/v1/models")
async def models(request: Request) -> dict:
    listed = request.app.state.settings.listed_models
    if listed:
        return {
            "object": "list",
            "data": [
                {"id": model, "object": "model", "owned_by": "provider-mocker"}
                for model in listed
            ],
        }
    return {
        "object": "list",
        "data": [
            {
                "id": request.app.state.settings.model,
                "object": "model",
                "owned_by": "provider-mocker",
            },
            {
                "id": "openai/workflow-planner",
                "object": "model",
                "owned_by": "provider-mocker",
            },
        ],
    }


@router.get("/debug/last-request")
async def debug_last_request(request: Request):
    session_id = (
        request.headers.get(SESSION_HEADER)
        or request.query_params.get(SESSION_HEADER)
        or "__global__"
    )
    observed = request.app.state.request_store.get(session_id)
    if observed is None:
        return JSONResponse(
            status_code=404,
            content={"error": "not_found", "session_id": session_id},
        )
    return {"session_id": session_id, **observed}
