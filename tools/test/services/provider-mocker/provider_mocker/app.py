"""Compose independent provider protocols and optional fixture scenarios."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from . import (
    chat,
    embeddings,
    held_stream,
    images,
    looper,
    messages,
    provider_boundary,
    responses,
    speech,
    systemone,
)
from .cache import SessionCacheTracker
from .fault_schedule import FaultScheduleTracker
from .provider_boundary import RequestStore
from .settings import Settings
from .shadow_control import ShadowControl
from .shadow_control import router as shadow_router
from .unserved_route import UnservedRoute


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    instance = FastAPI(title="provider-mocker")
    instance.state.settings = settings
    instance.state.request_store = RequestStore()
    instance.state.cache_tracker = SessionCacheTracker()
    instance.state.shadow_control = ShadowControl() if settings.shadow_control else None
    instance.state.fault_tracker = FaultScheduleTracker(settings.fault_schedule)
    instance.state.dispatch_counts = {}
    for router in (
        provider_boundary.router,
        systemone.router,
        embeddings.router,
        held_stream.router,
        chat.router,
        responses.router,
        messages.router,
        images.router,
        speech.router,
    ):
        instance.include_router(router)
    if settings.shadow_control:
        instance.include_router(shadow_router)
    if settings.scenario == "looper":
        instance.include_router(looper.router)
    if settings.unserved_route:
        instance.add_middleware(
            UnservedRoute,
            listed=settings.listed_models,
            route_to=settings.unserved_route,
            answered_by=settings.routed_answered_by or settings.unserved_route,
        )

    @instance.post("/debug/fault-schedule")
    async def set_debug_fault_schedule(request: Request):
        body = await request.json()
        instance.state.fault_tracker.set_schedule(body)
        return {"status": "ok", "stats": instance.state.fault_tracker.get_stats()}

    @instance.get("/debug/fault-schedule")
    async def get_debug_fault_schedule():
        return {"status": "ok", "stats": instance.state.fault_tracker.get_stats()}

    @instance.post("/debug/fault-schedule/reset")
    async def reset_debug_fault_schedule():
        instance.state.fault_tracker.reset()
        return {"status": "ok"}

    if settings.scenario == "cli":

        @instance.post("/{path:path}")
        async def cli_prefixed_chat(path: str, request: Request):
            if not path.endswith("/chat/completions"):
                return JSONResponse(status_code=404, content={"error": "not_found"})
            return await chat.chat_completions(request)

    @instance.middleware("http")
    async def authorize_canary(request: Request, call_next):
        # A real OpenAI-compatible server wants its key to list models too, so
        # a wrong key shows when a client connects, not at its first chat.
        expected = settings.expected_authorization
        if (
            expected is not None
            and request.method == "GET"
            and request.url.path == "/v1/models"
            and request.headers.get("Authorization", "") != f"Bearer {expected}"
        ):
            return JSONResponse(
                status_code=401,
                content={
                    "error": {
                        "type": "authentication_error",
                        "message": "invalid authorization",
                    }
                },
            )
        if request.method == "POST" and (
            request.url.path.startswith("/v1/") or settings.scenario == "cli"
        ):
            leaked = [
                name
                for name in settings.forbidden_headers
                if request.headers.get(name) is not None
            ]
            if leaked:
                return JSONResponse(
                    status_code=400,
                    content={
                        "error": {
                            "type": "invalid_request_error",
                            "message": "forbidden header received: "
                            + ", ".join(leaked),
                        }
                    },
                )
            if expected is not None:
                if request.headers.get("Authorization", "") != f"Bearer {expected}":
                    return JSONResponse(
                        status_code=401,
                        content={
                            "error": {
                                "type": "authentication_error",
                                "message": "invalid authorization",
                            }
                        },
                    )
                print("authorization-canary-received", flush=True)
            if settings.scenario == "cli":
                raw_path = request.scope.get(
                    "raw_path", request.url.path.encode("utf-8")
                )
                target = raw_path.decode("latin-1")
                query = request.scope.get("query_string", b"")
                if query:
                    target += "?" + query.decode("latin-1")
                print(target, flush=True)
        return await call_next(request)

    return instance


app = create_app()
