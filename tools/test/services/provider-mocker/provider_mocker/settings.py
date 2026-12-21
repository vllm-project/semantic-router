"""Explicit, model-free fixture configuration."""

import os
from asyncio import sleep as sleep_for_fixture
from dataclasses import dataclass
from typing import Any

SCENARIOS = {"default", "memory", "looper", "hallucination", "toolcall", "agent", "cli"}


@dataclass(frozen=True)
class Settings:
    scenario: str = "default"
    model: str = "openai/gpt-oss-20b"
    shadow_control: bool = False
    expected_authorization: str | None = None
    fault_schedule: Any = None
    # Lowercase header names an upstream must never receive; a request that
    # carries one is answered 400 so a leak fails the test instead of passing.
    forbidden_headers: tuple[str, ...] = ()
    # A gateway's model list: GET /v1/models lists exactly these. With
    # unserved_route, any other model is answered as that model, whose answers
    # name routed_answered_by (see unserved_route.py).
    listed_models: tuple[str, ...] = ()
    unserved_route: str | None = None
    routed_answered_by: str | None = None

    @classmethod
    def from_env(cls):
        scenario = os.getenv("PROVIDER_MOCKER_SCENARIO", "default")
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown PROVIDER_MOCKER_SCENARIO: {scenario}")
        unserved_route = os.getenv("PROVIDER_MOCKER_UNSERVED_ROUTE") or None
        listed_models = tuple(
            name.strip()
            for name in os.getenv("PROVIDER_MOCKER_LISTED_MODELS", "").split(",")
            if name.strip()
        )
        if unserved_route and unserved_route not in listed_models:
            raise ValueError(
                "PROVIDER_MOCKER_UNSERVED_ROUTE must be one of PROVIDER_MOCKER_LISTED_MODELS"
            )
        return cls(
            scenario=scenario,
            model=os.getenv("PROVIDER_MOCKER_MODEL", "openai/gpt-oss-20b"),
            shadow_control=os.getenv("PROVIDER_MOCKER_SHADOW_CONTROL") == "true",
            expected_authorization=os.getenv("PROVIDER_MOCKER_EXPECT_AUTHORIZATION"),
            fault_schedule=os.getenv("PROVIDER_MOCKER_FAULT_SCHEDULE"),
            forbidden_headers=tuple(
                name.strip().lower()
                for name in os.getenv("PROVIDER_MOCKER_FORBIDDEN_HEADERS", "").split(
                    ","
                )
                if name.strip()
            ),
            listed_models=listed_models,
            unserved_route=unserved_route,
            routed_answered_by=os.getenv("PROVIDER_MOCKER_ROUTED_ANSWERED_BY") or None,
        )


async def apply_fixture_delay() -> None:
    delay_ms = int(os.environ.get("PROVIDER_MOCKER_RESPONSE_DELAY_MS", "0"))
    if delay_ms < 0:
        raise ValueError("PROVIDER_MOCKER_RESPONSE_DELAY_MS must be non-negative")
    if delay_ms:
        await sleep_for_fixture(delay_ms / 1000)
