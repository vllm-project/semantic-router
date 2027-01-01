"""Offline OTLP/gRPC TraceService collector for correlating Go Router and Python Temporal spans."""

from __future__ import annotations

import threading
import time
from concurrent import futures
from dataclasses import dataclass
from typing import Any

import grpc
from opentelemetry.proto.collector.trace.v1 import (
    trace_service_pb2,
    trace_service_pb2_grpc,
)
from opentelemetry.proto.common.v1 import common_pb2
from opentelemetry.proto.trace.v1 import trace_pb2


def _any_value(value: common_pb2.AnyValue) -> Any:
    which = value.WhichOneof("value")
    if which == "string_value":
        return value.string_value
    if which == "bool_value":
        return value.bool_value
    if which == "int_value":
        return value.int_value
    if which == "double_value":
        return value.double_value
    if which == "array_value":
        return [_any_value(item) for item in value.array_value.values]
    if which == "kvlist_value":
        return {kv.key: _any_value(kv.value) for kv in value.kvlist_value.values}
    if which == "bytes_value":
        return value.bytes_value.hex()
    return None


def _attributes_dict(attrs: Any) -> dict[str, Any]:
    return {kv.key: _any_value(kv.value) for kv in attrs}


@dataclass(frozen=True)
class ExportedSpanRecord:
    """Normalized content-free span record received by the local OTLP collector."""

    service_name: str
    scope_name: str
    name: str
    trace_id: str
    span_id: str
    parent_span_id: str
    kind: int
    status_code: int
    status_message: str
    start_time_unix_nano: int
    end_time_unix_nano: int
    attributes: dict[str, Any]
    events: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "service_name": self.service_name,
            "scope_name": self.scope_name,
            "name": self.name,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "kind": trace_pb2.Span.SpanKind.Name(self.kind),
            "status_code": trace_pb2.Status.StatusCode.Name(self.status_code),
            "status_message": self.status_message,
            "start_time_unix_nano": self.start_time_unix_nano,
            "end_time_unix_nano": self.end_time_unix_nano,
            "attributes": dict(self.attributes),
            "events": list(self.events),
        }


class LocalOTLPTraceCollector(trace_service_pb2_grpc.TraceServiceServicer):
    """In-process OTLP/gRPC collector listening on loopback."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._spans: list[ExportedSpanRecord] = []
        self._server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        trace_service_pb2_grpc.add_TraceServiceServicer_to_server(self, self._server)
        self.port = self._server.add_insecure_port("127.0.0.1:0")

    @property
    def endpoint(self) -> str:
        return f"127.0.0.1:{self.port}"

    def start(self) -> None:
        self._server.start()

    def stop(self) -> None:
        self._server.stop(grace=1.0).wait(timeout=2.0)

    def clear(self) -> None:
        with self._lock:
            self._spans.clear()

    def spans(
        self,
        *,
        trace_id: str | None = None,
        name: str | None = None,
        service_name: str | None = None,
    ) -> list[ExportedSpanRecord]:
        with self._lock:
            snapshot = list(self._spans)
        out: list[ExportedSpanRecord] = []
        for span in snapshot:
            if trace_id is not None and span.trace_id != trace_id:
                continue
            if name is not None and span.name != name:
                continue
            if service_name is not None and span.service_name != service_name:
                continue
            out.append(span)
        return out

    def wait_for_spans(
        self,
        predicate: Any,
        *,
        timeout_s: float = 8.0,
    ) -> list[ExportedSpanRecord]:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            current = self.spans()
            if predicate(current):
                return current
            time.sleep(0.05)
        return self.spans()

    def Export(  # noqa: N802 - gRPC servicer contract
        self,
        request: trace_service_pb2.ExportTraceServiceRequest,
        context: grpc.ServicerContext,
    ) -> trace_service_pb2.ExportTraceServiceResponse:
        batch: list[ExportedSpanRecord] = []
        for resource_spans in request.resource_spans:
            res_attrs = _attributes_dict(resource_spans.resource.attributes)
            service_name = str(res_attrs.get("service.name") or "unknown")
            for scope_spans in resource_spans.scope_spans:
                scope_name = scope_spans.scope.name
                for span in scope_spans.spans:
                    events = [
                        {
                            "name": ev.name,
                            "attributes": _attributes_dict(ev.attributes),
                        }
                        for ev in span.events
                    ]
                    batch.append(
                        ExportedSpanRecord(
                            service_name=service_name,
                            scope_name=scope_name,
                            name=span.name,
                            trace_id=span.trace_id.hex(),
                            span_id=span.span_id.hex(),
                            parent_span_id=(
                                span.parent_span_id.hex() if span.parent_span_id else ""
                            ),
                            kind=int(span.kind),
                            status_code=int(span.status.code),
                            status_message=span.status.message,
                            start_time_unix_nano=int(span.start_time_unix_nano),
                            end_time_unix_nano=int(span.end_time_unix_nano),
                            attributes=_attributes_dict(span.attributes),
                            events=events,
                        )
                    )
        with self._lock:
            self._spans.extend(batch)
        return trace_service_pb2.ExportTraceServiceResponse()
