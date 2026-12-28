"""Replay held tool turns and a new instruction through the native Router."""

import pytest
from recipe_lab.search import delivery_replay as dr
from tests.test_delivery_replay import inputs
from tests.test_recipe_draft import FAST, PUBLIC, STRONG, providers


@pytest.mark.integration
def test_real_router_holds_tools_releases_and_replays_candidate(tmp_path, router_bin):
    doc = providers()
    doc["entrypoints"] = [{"recipe": "coding", "model_names": [PUBLIC, "vllm-sr/auto"]}]
    doc["global"] = {
        "router": {
            "learning": {
                "enabled": True,
                "adaptation": {"enabled": False},
                "protection": {
                    "enabled": True,
                    "scope": "conversation",
                    "hold_decision_on_tool_turns": True,
                },
            }
        }
    }

    def branch(name, priority, model):
        return {
            "name": name,
            "priority": priority,
            "modelRefs": [{"model": model}],
            "rules": {
                "operator": "AND",
                "conditions": (
                    [{"type": "keyword", "name": name}] if priority > 1 else []
                ),
            },
        }

    doc["recipes"] = [
        {
            "name": "coding",
            "signals": {
                "keywords": [
                    {"name": key, "operator": "OR", "keywords": [key]}
                    for key in ("review", "change")
                ]
            },
            "decisions": [
                branch("review", 30, STRONG),
                branch("change", 20, FAST),
                branch("default", 1, FAST),
            ],
        }
    ]
    msg = [{"role": "user", "content": "review change"}]
    tool = [
        *msg,
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "type": "function",
                    "id": "t",
                    "function": {"name": "read", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "t", "content": "ok"},
    ]
    end = [
        *tool,
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "hello"},
    ]
    config, packet, prefixes = inputs(
        tmp_path,
        doc,
        [("review", STRONG, msg), ("review", STRONG, tool), ("default", FAST, end)],
    )
    result = dr.replay(
        config,
        packet,
        prefixes,
        router_bin,
        PUBLIC,
        STRONG,
        FAST,
        search={"max_candidates": 1},
    )
    parent, child = list(result["delivery_replay"]["routes"].values())
    assert parent["strong_mask"] == "110" and child["strong_mask"] == "000"
    assert parent["behavior"] != child["behavior"]
