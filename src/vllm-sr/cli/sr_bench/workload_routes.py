"""Capture and workload endpoints for the existing sr-bench service."""

import os
from urllib.parse import parse_qs

from .workload_analysis import human_review, iterations, overview
from .workload_execution import WorkloadExecution
from .workload_plans import freeze, preflight
from .workload_report import report
from .workload_store import EventConflictError
from .workload_views import comparison_page, plan_summary, target_summary

CAPTURE_PATH = "/api/sr-bench/v1/capture/traces"
PROJECT_ACTION_DEPTH = 4
PROJECT_ITEM_DEPTH = 5
RUN_ACTION_DEPTH = 6
RUN_REVIEW_DEPTH = 7


def capture(handler, method):
    if method != "POST":
        handler._send(405, {"error": "Capture accepts POST only"})
        return
    authorization = handler.headers.get("Authorization", "")
    if not authorization.startswith("Bearer srw_"):
        raise PermissionError("A project ingest token is required")
    token = authorization.removeprefix("Bearer ")
    store, issue = handler.server.workload_storage.get()
    if store is None:
        handler._send(503, issue)
        return
    try:
        result = store.ingest(token, handler._body())
    except EventConflictError as exc:
        handler._send(409, {"error": str(exc), "code": "event_conflict"})
    else:
        handler._send(200, result)


def workloads(handler, method, route, actor, query):
    store, issue = handler.server.workload_storage.get()
    if route == ["workloads", "status"] and method == "GET":
        handler._send(
            200,
            {
                "enabled": store is not None,
                "comparison_enabled": store is not None
                and handler.server.workload_worker is not None,
                "storage_issue": issue,
                "capture_origin": os.getenv("SR_WORKLOAD_CAPTURE_ORIGIN")
                or f"http://127.0.0.1:{handler.server.server_port}",
            },
        )
        return
    if store is None:
        handler._send(
            503,
            issue,
        )
        return
    if route == ["workloads", "targets"] and method == "GET":
        handler._send(
            200, {"targets": [target_summary(t) for t in handler._registry_targets()]}
        )
        return
    if route == ["workloads", "projects"]:
        if method == "GET":
            handler._send(200, {"projects": store.projects(actor)})
            return
        if method == "POST":
            body = handler._body_fields({"name"})
            handler._send(201, store.create_project(actor, body.get("name")))
            return
    if len(route) >= PROJECT_ACTION_DEPTH and route[:2] == ["workloads", "projects"]:
        project = route[2]
        if method == "POST" and route[3:] == ["rotate-token"]:
            handler._body_fields(set())
            handler._send(200, store.rotate_token(actor, project))
            return
        if method == "POST" and route[3:] == ["retention"]:
            body = handler._body_fields({"days"})
            if "days" not in body:
                raise ValueError(
                    "Choose a retention period or keep traces indefinitely"
                )
            handler._send(200, store.retention(actor, project, body["days"]))
            return
        if method == "POST" and route[3:] == ["delete"]:
            body = handler._body_fields({"name"})
            handler._send(200, store.delete_project(actor, project, body.get("name")))
            return
        if route[3] in {"plans", "runs"} and handler.server.workload_worker is None:
            handler._send(404, {"error": "Workload comparisons are not available"})
            return
        execution = WorkloadExecution(store)
        if (
            len(route) == PROJECT_ACTION_DEPTH
            and route[3] == "plans"
            and method == "POST"
        ):
            body = handler._body()
            dataset = store.dataset(actor, project, body.get("dataset_id"))
            plan = freeze(body, dataset, handler._registry_targets())
            checks = preflight(plan)
            saved = execution.save_plan(actor, project, plan) if checks["ready"] else {}
            handler._send(
                200, {**saved, "plan": plan_summary(plan), "preflight": checks}
            )
            return
        if len(route) == PROJECT_ACTION_DEPTH and route[3] == "runs":
            if method == "GET":
                handler._send(200, {"runs": execution.runs(actor, project)})
                return
            if method == "POST":
                body = handler._body_fields({"plan_id", "request_key"})
                handler._send(
                    201,
                    execution.start(
                        actor, project, body.get("plan_id"), body.get("request_key")
                    ),
                )
                return
        if len(route) == PROJECT_ITEM_DEPTH and route[3] == "plans" and method == "GET":
            handler._send(200, execution.plan(actor, project, route[4]))
            return
        if route[3:] == ["iterations"] and method == "GET":
            pair = parse_qs(query, max_num_fields=2)
            if set(pair) != {"previous", "current"} or any(
                len(x) != 1 for x in pair.values()
            ):
                raise ValueError("Choose a previous and current run")
            handler._send(
                200,
                iterations(
                    store, actor, project, pair["previous"][0], pair["current"][0]
                ),
            )
            return
        if len(route) >= PROJECT_ITEM_DEPTH and route[3] == "runs":
            if (
                len(route) == RUN_ACTION_DEPTH
                and route[5] == "overview"
                and method == "GET"
            ):
                handler._send(200, overview(store, actor, project, route[4]))
                return
            if len(route) == RUN_REVIEW_DEPTH and route[5] == "review":
                ordinal = int(route[6])
                if method == "GET":
                    handler._send(
                        200, human_review(store, actor, project, route[4], ordinal)
                    )
                    return
                if method == "POST":
                    body = handler._body_fields({"preference"})
                    if not isinstance(body.get("preference"), str):
                        raise ValueError("A preference is required")
                    handler._send(
                        200,
                        human_review(
                            store, actor, project, route[4], ordinal, body["preference"]
                        ),
                    )
                    return
            if len(route) == PROJECT_ITEM_DEPTH and method == "GET":
                filters = parse_qs(query, keep_blank_values=True, max_num_fields=1)
                if set(filters) - {"offset"} or any(
                    len(v) != 1 for v in filters.values()
                ):
                    raise ValueError("Unsupported comparison filters")
                handler._send(
                    200,
                    comparison_page(
                        store,
                        actor,
                        project,
                        route[4],
                        int(filters.get("offset", ["0"])[0]),
                    ),
                )
                return
            if (
                len(route) == RUN_ACTION_DEPTH
                and route[5] == "cancel"
                and method == "POST"
            ):
                execution.cancel(actor, project, route[4], include_details=False)
                handler._send(200, {"cancel_requested": True})
                return
            if (
                len(route) == RUN_ACTION_DEPTH
                and route[5] == "report"
                and method == "GET"
            ):
                detailed = report(execution.run(actor, project, route[4]))
                adoption = overview(store, actor, project, route[4])
                detailed.update(
                    verdict=adoption["verdict"],
                    limitations=adoption["limitations"],
                    gates=adoption["gates"],
                    human_review=adoption["human_review"],
                )
                handler._send(200, detailed)
                return
        if (
            len(route) == PROJECT_ACTION_DEPTH
            and route[3] == "traces"
            and method == "GET"
        ):
            filters = parse_qs(query, keep_blank_values=True, max_num_fields=4)
            if set(filters) - {"before", "limit", "replayable", "q"} or any(
                len(v) != 1 for v in filters.values()
            ):
                raise ValueError("unsupported trace filters")
            before = int(filters["before"][0]) if "before" in filters else None
            handler._send(
                200,
                store.traces(
                    actor,
                    project,
                    before,
                    int(filters.get("limit", ["50"])[0]),
                    filters.get("replayable") == ["1"],
                    filters.get("q", [""])[0],
                ),
            )
            return
        if route[3:] == ["imports", "preview"] and method == "POST":
            body = handler._body_fields({"jsonl"})
            handler._send(200, store.preview_upload(actor, project, body.get("jsonl")))
            return
        if len(route) == PROJECT_ACTION_DEPTH and route[3] == "datasets":
            if method == "GET":
                handler._send(200, {"datasets": store.datasets(actor, project)})
                return
            if method == "POST":
                body = handler._body_fields(
                    {
                        "name",
                        "event_ids",
                        "upload",
                        "upload_ids",
                        "preview_sha256",
                        "references",
                        "split",
                    }
                )
                handler._send(
                    201,
                    store.create_dataset(
                        actor,
                        project,
                        body.get("name"),
                        body.get("event_ids", []),
                        upload=body.get("upload"),
                        upload_ids=body.get("upload_ids"),
                        preview_sha256=body.get("preview_sha256"),
                        references=body.get("references"),
                        split=body.get("split", False),
                    ),
                )
                return
        if (
            len(route) == PROJECT_ITEM_DEPTH
            and route[3] == "datasets"
            and method == "GET"
        ):
            filters = parse_qs(query, keep_blank_values=True, max_num_fields=1)
            if set(filters) - {"offset"} or any(len(v) != 1 for v in filters.values()):
                raise ValueError("unsupported dataset filters")
            handler._send(
                200,
                store.dataset_preview(
                    actor,
                    project,
                    route[4],
                    int(filters.get("offset", ["0"])[0]),
                ),
            )
            return
    handler._send(404, {"error": "workload endpoint not found"})
