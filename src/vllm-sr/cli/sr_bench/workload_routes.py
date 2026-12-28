"""Capture and workload endpoints for the existing sr-bench service."""

import os

PROJECT_ACTION_DEPTH = 4


def workloads(handler, method, route, actor):
    store, issue = handler.server.workload_storage.get()
    if route == ["workloads", "status"] and method == "GET":
        handler._send(
            200,
            {
                "enabled": store is not None,
                "comparison_enabled": False,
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
    if route == ["workloads", "projects"]:
        if method == "GET":
            handler._send(200, {"projects": store.projects(actor)})
            return
        if method == "POST":
            body = handler._body_fields({"name"})
            handler._send(201, store.create_project(actor, body.get("name")))
            return
    if len(route) == PROJECT_ACTION_DEPTH and route[:2] == ["workloads", "projects"]:
        project = route[2]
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
    handler._send(404, {"error": "workload endpoint not found"})
