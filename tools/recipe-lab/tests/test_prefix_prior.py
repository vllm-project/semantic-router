"""A large routing change requires evidence beyond historic call durations."""

import json

import pytest
from recipe_lab import cli
from recipe_lab.evidence import prefix_timings, signal_evidence
from recipe_lab.search import allocator, interactions, prefix_prior
from test_allocator import cls, mode, state, tree
from test_interactions import masked_fixture


def receipt(parent, child, **overrides):
    return json.dumps(
        {
            "schema": "recipe-lab-paired-prefix-timings-v1",
            "split": "dev",
            "parent_config_sha256": parent,
            "pairs": [
                {
                    "parent_request_key": "r",
                    "candidate_config_sha256": child,
                    "parent_call": {
                        "config_hash": parent,
                        "replay_id": "r",
                        "selected_model": "B",
                        "finish_reason": "stop",
                        "status": "completed",
                    },
                    "candidate_call": {
                        "config_hash": child,
                        "replay_id": "r-probe",
                        "selected_model": "A",
                        "finish_reason": "tool_calls",
                        "status": "completed",
                    },
                    "candidate_replay": {
                        "id": "r-probe",
                        "request_body": '{"messages":[{"role":"user","content":"private prompt"}]}',
                        "decision": "fast",
                        "selected_model": "A",
                        "response_status": 200,
                        "lifecycle_state": "completed",
                        "duration_ms": 1500,
                        **overrides,
                    },
                }
            ],
        }
    ).encode()


def test_exact_paired_replay_survives_cli_and_joint_search(tmp_path):
    doc, proposals, rows, scope, args = masked_fixture()
    doc["providers"]["models"][0]["context_window_size"] = 10
    doc["providers"]["models"][0]["max_output_tokens"] = 2
    found, _ = interactions.discover(doc, proposals, rows, scope, **args)
    (candidate,) = found
    body = {"messages": [{"role": "user", "content": "private prompt"}]}
    raw = tmp_path / "replay.json"
    raw.write_text(
        json.dumps(
            [
                {
                    **rows[0],
                    "id": "r",
                    "lifecycle_state": "completed",
                    "response_status": 200,
                    "request_body": body,
                    "route_diagnostics": {
                        "request_demand_snapshots": [
                            {
                                "stage": "provider_bound",
                                "total_demand_tokens": 12,
                                "total_demand_known": True,
                                "reserved_output_tokens": 2,
                            }
                        ]
                    },
                }
            ]
        )
    )
    probes = tmp_path / "paired.json"
    probes.write_bytes(
        receipt(
            args["base_sha"],
            candidate,
            decision=doc["recipes"][0]["decisions"][1]["name"],
        )
    )
    packet = tmp_path / "packet.json"
    assert (
        cli.main(
            [
                "signal-evidence",
                "--records",
                str(raw),
                "--paired-timings",
                str(probes),
                "--output",
                str(packet),
            ]
        )
        == 0
    )
    assert "private prompt" not in packet.read_text()
    rows = json.loads(packet.read_text())["requests"]
    found, _ = interactions.discover(doc, proposals, rows, scope, **args)
    evidence = found[candidate]["delivery"]["prefix_prior"]
    assert evidence == {
        "changed_deliveries": 1,
        "target_budget": {"exceeds": 1, "within_checked_limits": 0, "unknown": 0},
        "paired_deliveries": 1,
        "paired_delta_seconds": 3.5,
        "net_prefix_seconds": 3.5,
    }


@pytest.mark.parametrize(
    "changes",
    [
        {"request_body": {"messages": []}},
        {"request_body_truncated": True},
        {"response_status": 503},
        {"lifecycle_state": "in_progress"},
        {"from_cache": True},
        {"id": "r"},
    ],
)
def test_prefix_pair_rejects_wrong_input_and_unsuccessful_probe(changes):
    source = {
        "id": "r",
        "request_id": "r",
        "decision": "strong",
        "selected_model": "B",
        "response_status": 200,
        "lifecycle_state": "completed",
        "duration_ms": 50,
        "request_body": {"messages": [{"role": "user", "content": "private prompt"}]},
    }
    with pytest.raises(ValueError, match="paired"):
        prefix_timings.attach(
            signal_evidence.normalize([source]),
            [source],
            receipt("a" * 64, "b" * 64, **changes),
        )


@pytest.mark.parametrize(
    "change",
    [
        {"config_hash": "b" * 64},
        {"replay_id": "other"},
        {"finish_reason": "error"},
        {"error": "stream failed"},
        {"selected_model": "other"},
        {"status": "failed"},
    ],
)
def test_timing_cannot_rebind_a_call_to_another_replay_or_config(change):
    replay = {"id": "r", "selected_model": "A"}
    call = {
        "replay_id": "r",
        "selected_model": "A",
        "status": "completed",
        "finish_reason": "tool_calls",
        "config_hash": "a" * 64,
    }
    with pytest.raises(ValueError, match="paired timing"):
        prefix_timings._verify_call(call | change, replay, "a" * 64, None)


def test_partial_pairs_require_matching_parent_child_model_and_lane():
    trial = {
        "parent_config_sha256": "p",
        "decision": "new",
        "model": "b",
        "duration_ms": 10,
    }
    row = {
        "selected_model": "a",
        "duration_ms": 5,
        "paired_prefix_timings": {"c": trial},
        "provider_bound_demand_tokens": 30,
        "provider_bound_reserved_output_tokens": 12,
    }
    rows = [
        (r, ("old", "a"), ("new", "b"))
        for r in (
            row,
            {**row, "paired_prefix_timings": {}},
            {**row, "selected_model": "unverified"},
        )
    ]
    evidence = prefix_prior.summarize(
        rows, {"b": {"context_window_size": 30, "max_output_tokens": 11}}, "p", "c"
    )
    assert evidence["target_budget"] == {
        "exceeds": 2,
        "within_checked_limits": 0,
        "unknown": 1,
    }
    assert evidence["paired_delta_seconds"] == -0.005
    assert evidence["net_prefix_seconds"] is None
    for parent, candidate, probe in (
        ("z", "c", trial),
        ("p", "z", trial),
        ("p", "c", {**trial, "model": "z"}),
        ("p", "c", {**trial, "decision": "z"}),
    ):
        row["paired_prefix_timings"]["c"] = probe
        assert (
            prefix_prior.summarize(rows, {}, parent, candidate)["paired_deliveries"]
            == 0
        )


def test_uncertain_risk_and_measured_prefix_savings_affect_prior_only():
    def candidate(key, count, exceeds, delta, duration):
        node = cls("condition", key, "present", ordered=False, exposure=duration)
        node["delivery"] = {
            "exposure_seconds": duration,
            "prefix_prior": {
                "changed_deliveries": count,
                "target_budget": {"exceeds": exceeds},
                "net_prefix_seconds": delta,
            },
        }
        return node

    nodes = [
        candidate("a-over-budget", 99, 55, None, 5000),
        candidate("b-broad", 36, 0, None, 1000),
        candidate("c-small", 2, 0, None, 5),
    ]

    def rank():
        return allocator.select(tree(nodes), state(), mode("EXPLORE"))["candidates"]

    first = rank()
    assert [node["class_id"] for node in first] == [
        "c-small",
        "b-broad",
        "a-over-budget",
    ]
    assert all(node["Q"] == 0 and node["P_eff"] > 0 for node in first)
    nodes[1]["delivery"]["prefix_prior"]["net_prefix_seconds"] = 1
    assert rank()[0]["class_id"] == "b-broad"
    nodes[1]["partial"] = True
    assert rank()[0]["class_id"] == "c-small"
    nodes[1]["partial"] = False
    nodes[1]["delivery"]["prefix_prior"]["net_prefix_seconds"] = -1
    assert rank()[-1]["class_id"] == "b-broad"
    nodes.append(candidate("0-decision-rename", 0, 0, None, 0))
    last = rank()[-1]
    assert last["class_id"] == "0-decision-rename"
    assert last["P_evidence"] == 0 and last["P_eff"] > 0
    nodes[-1]["partial"] = True
    incomplete = next(node for node in rank() if node["class_id"] == last["class_id"])
    assert incomplete["P_evidence"] > 0
