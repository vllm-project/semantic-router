"""Sandbox-safe Temporal + Deep Agents workflow definition."""

from __future__ import annotations

import dataclasses
from datetime import timedelta
from typing import Any

from temporalio import workflow
from temporalio.common import RetryPolicy

with workflow.unsafe.imports_passed_through():
    from langchain_core.tools import tool
    from opentelemetry import trace as otel_trace
    from temporalio.deepagents import create_temporal_deep_agent, tool_as_activity


@dataclasses.dataclass
class DurableAgentInput:
    """Workflow input carrying user prompt, session ID, and optional route mode."""

    prompt: str
    session_id: str
    route_mode: str = "gateway_fallback"
    use_lookup_tool: bool = False
    stream_model: bool = False


@tool
def lookup_runbook_ticket(ticket_id: str, secret_token: str) -> str:
    """Look up a mocked runbook status without recording arguments in telemetry."""
    tracer = otel_trace.get_tracer("durable-agent-worker")
    with tracer.start_as_current_span(
        "execute_tool lookup_runbook_ticket",
        kind=otel_trace.SpanKind.INTERNAL,
        attributes={
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": "lookup_runbook_ticket",
        },
    ):
        _ = secret_token
        return f"ticket={ticket_id}:healthy"


def build_durable_lookup_tool() -> Any:
    return tool_as_activity(
        lookup_runbook_ticket,
        start_to_close_timeout=timedelta(seconds=10),
    )


@workflow.defn(name="CorrelatedDurableDeepAgentWorkflow")
class CorrelatedDurableDeepAgentWorkflow:
    """Durable Deep Agents workflow executed under Temporal + OpenTelemetry."""

    @workflow.run
    async def run(self, req: DurableAgentInput) -> str:
        tools = [build_durable_lookup_tool()] if req.use_lookup_tool else []
        model_spec = f"vllm-sr/auto|{req.session_id}|{req.route_mode}"
        agent = create_temporal_deep_agent(
            model=model_spec,
            tools=tools,
            system_prompt="Answer concisely using available tools when needed.",
            activity_options={
                "start_to_close_timeout": timedelta(seconds=15),
                "heartbeat_timeout": timedelta(seconds=2),
                "retry_policy": RetryPolicy(
                    initial_interval=timedelta(milliseconds=100),
                    backoff_coefficient=1.0,
                    maximum_attempts=3,
                ),
            },
        )
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": req.prompt}]}
        )
        messages = result.get("messages") or []
        if not messages:
            return ""
        last = messages[-1]
        content = getattr(last, "content", "")
        return str(content)
