import re
from typing import get_args

import pytest
from cli.algorithms import AlgorithmConfig, ModelRef
from cli.config_contract import (
    QUORUM_FAILURE_POLICY_VALUES,
    UNKNOWN_POLICY_VALUES,
    QuorumFailurePolicy,
    UnknownPolicy,
    build_projection_reference_index,
    build_signal_reference_index,
    signal_reference_exists,
)
from cli.models import (
    Decision,
    DecisionRetention,
    DecisionToolTurnHold,
    PIIRule,
    Projections,
    RouterLearningProtectionConfig,
    Signals,
    UserConfig,
)
from cli.models_application import TurnRelationRule, UserFeedback
from cli.models_systemone import SystemOneRule
from cli.parser import parse_user_config_data


def test_entrypoints_only_round_trips_as_a_boolean():
    for mode in (False, True):
        router = {"entrypoints_only": mode}
        config = UserConfig.model_validate(
            {"version": "v0.5", "global": {"router": router}}
        )
        assert config.model_dump(by_alias=True)["global"]["router"] == router
    with pytest.raises(
        ValueError, match=r"global\.router\.entrypoints_only must be a boolean"
    ):
        UserConfig.model_validate(
            {"version": "v0.5", "global": {"router": {"entrypoints_only": "false"}}}
        )


def test_pii_input_survives_cli_round_trip_and_rejects_unknown_fields():
    rule = PIIRule(
        name="tool-data", predicate={"gte": 0.8}, input={"tool_results": True}
    )

    assert rule.model_dump(exclude_none=True)["input"] == {
        "history": False,
        "tool_results": True,
    }
    with pytest.raises(ValueError):
        PIIRule(name="invalid", input={"source": "tool_result"})


def test_pii_input_can_leave_the_user_turn_out_only_with_something_else_to_read():
    rule = PIIRule(name="tool-output", input={"tool_results": True, "request": False})

    assert rule.model_dump(exclude_none=True)["input"]["request"] is False
    with pytest.raises(
        ValueError, match=re.escape("input.history or input.tool_results")
    ):
        PIIRule(name="nothing", input={"request": False})


def test_hold_decision_on_tool_turns_loads_as_a_boolean():
    assert RouterLearningProtectionConfig(
        hold_decision_on_tool_turns=True
    ).hold_decision_on_tool_turns
    with pytest.raises(ValueError):
        RouterLearningProtectionConfig(hold_decision_on_tool_turns="yes")


def test_text_state_keys_load_for_systemone_and_application_rules():
    question = {
        "type": "choice",
        "instructions": "What does the instruction ask for?",
        "choices": [{"key": "plan"}, {"key": "implement"}],
    }
    text_input = {"history_turns": 1, "render": "text", "max_state_bytes": 8000}
    rule = SystemOneRule(name="role", question=question, input=text_input)
    assert rule.model_dump(exclude_none=True)["input"]["render"] == "text"
    assert UserFeedback(name="wrong", input=text_input).input.max_state_bytes == 8000
    assert TurnRelationRule(name="reask", input=text_input).input.history_turns == 1
    assert (
        "history_turns"
        not in TurnRelationRule(name="reask", input={"previous_turns": 2}).model_dump(
            exclude_none=True
        )["input"]
    )

    for input_value, message in (
        ({"history_turns": 33}, "less than or equal to 32"),
        ({"render": "json"}, "'parts' or 'text'"),
        ({"render": "text", "tool_results": True}, "never tool results"),
        ({"max_state_bytes": -1}, "greater than or equal to 0"),
    ):
        with pytest.raises(ValueError, match=re.escape(message)):
            SystemOneRule(name="role", question=question, input=input_value)


def test_systemone_pairs_completed_calls_and_selects_active_failures():
    question = {"type": "noul", "instructions": "Does a failed check remain?"}
    for operand in (
        {"recent_tool_calls": 2},
        {"active_tool_failures": True},
        {"task_tool_calls": 12},
    ):
        rule = SystemOneRule(
            name="check", question=question, input={"request": False, **operand}
        )
        fields = rule.model_dump(exclude_unset=True)["input"]
        assert fields == {"request": False, **operand}
    for invalid in (
        {"input": {"recent_tool_calls": -1}},
        {"input": {"recent_tool_calls": 33}},
        {"input": {"task_tool_calls": -1}},
        {"input": {"task_tool_calls": 33}},
        {"input": {"active_tool_failures": True, "render": "text"}},
        {"input": {"recent_tool_calls": 2}, "stage": "response"},
        {"input": {"task_tool_calls": 12}, "stage": "response"},
    ):
        with pytest.raises(ValueError):
            SystemOneRule(name="check", question=question, **invalid)
    with pytest.raises(ValueError, match="non-span"):
        SystemOneRule(
            name="scan",
            question={
                "type": "span",
                "instructions": "Locate tokens",
                "labels": [{"key": "token"}],
            },
            input={"recent_tool_calls": 2},
        )


@pytest.mark.parametrize(
    "operand",
    [
        {"tool_failure_review": True},
        {"tool_failure_probe": "initial"},
        {"tool_failure_probe": "retry"},
    ],
)
def test_systemone_local_failure_input_is_exclusive_and_preserved(operand):
    question = {"type": "noul", "instructions": "Does this result report a failure?"}
    local = {"request": False, **operand}
    rule = SystemOneRule(name="local", question=question, input=local)
    assert rule.model_dump(exclude_unset=True)["input"] == local
    for extra in (
        {"request": None},
        {"history": True},
        {"history_turns": 1},
        {"previous_turns": 1},
        {"tool_results": True},
        {"recent_tool_calls": 2},
        {"task_tool_calls": 12},
        {"active_tool_failures": True},
        {"session_memory": "segment"},
        {"image": True},
    ):
        with pytest.raises(ValueError, match="exclusive"):
            SystemOneRule(name="local", question=question, input={**local, **extra})
    for invalid in (
        {"input": {**local, "render": "text"}},
        {"input": local, "stage": "response"},
    ):
        with pytest.raises(ValueError):
            SystemOneRule(name="local", question=question, **invalid)


def test_systemone_failure_probe_rejects_mixed_or_unknown_inputs():
    for fields in (
        {"tool_failure_probe": "initial", "tool_failure_review": True},
        {"tool_failure_probe": "follow_up"},
    ):
        with pytest.raises(ValueError, match="tool_failure_probe"):
            SystemOneRule(
                name="probe",
                question={"type": "noul", "instructions": "Did it fail?"},
                input={"request": False, **fields},
            )


@pytest.mark.parametrize("mode", [None, "failure_clear", "repair", "progress"])
@pytest.mark.parametrize("reserve", [None, 0, 30])
def test_tool_turn_hold_survives_cli_config_projection(mode, reserve):
    hold = {"steps": 2}
    if reserve is not None:
        hold["retry_steps"] = reserve
    if mode:
        hold["exit"] = mode
    decision = {
        "name": "recover",
        "modelRefs": [{"model": "helper"}],
        "tool_turn_hold": hold,
    }
    config = parse_user_config_data(
        {"version": "v0.5", "recipes": [{"name": "agent", "decisions": [decision]}]},
        log_summary=False,
    )
    exported = config.model_dump(by_alias=True, exclude_none=True)
    assert exported["recipes"][0]["decisions"][0]["tool_turn_hold"] == hold


@pytest.mark.parametrize("reserve", [-1, 2, True, "1"])
def test_tool_turn_hold_rejects_invalid_reserve(reserve):
    with pytest.raises(ValueError):
        DecisionToolTurnHold(steps=31, retry_steps=reserve)


def test_ladder_keys_survive_the_cli():
    ref = ModelRef(model="mid-a", rung=1)
    assert ref.model_dump(exclude_none=True) == {"model": "mid-a", "rung": 1}
    assert DecisionRetention(move="up").move == "up"
    assert DecisionRetention(move="next_model").move == "next_model"
    for retention, message in (
        ({"move": "sideways"}, "'up', 'down', 'keep' or 'next_model'"),
        ({"move": "keep", "keep_current_model": True}, "use move: keep"),
    ):
        with pytest.raises(ValueError, match=re.escape(message)):
            DecisionRetention(**retention)
    with pytest.raises(ValueError, match=re.escape("greater than or equal to 0")):
        ModelRef(model="mid-a", rung=-1)


def test_unknown_policy_literal_matches_allowed_values():
    assert get_args(UnknownPolicy) == UNKNOWN_POLICY_VALUES
    assert UNKNOWN_POLICY_VALUES == ("no_match", "match", "fail_request")


def test_quorum_failure_policy_literal_matches_allowed_values():
    assert get_args(QuorumFailurePolicy) == QUORUM_FAILURE_POLICY_VALUES
    assert QUORUM_FAILURE_POLICY_VALUES == ("fail", "fallback")


def test_build_signal_reference_index_names_complexity_rules_and_authz_roles():
    signals = Signals(
        complexity=[{"name": "difficulty", "labels": ["hard"]}],
        role_bindings=[
            {
                "name": "admin-access",
                "role": "admin",
                "subjects": [{"kind": "User", "name": "alice"}],
            }
        ],
        keywords=[
            {
                "name": "critical_event",
                "operator": "OR",
                "keywords": ["payment_failed", "critical"],
            }
        ],
    )

    signal_names = build_signal_reference_index(signals)

    assert signal_names["complexity"] == {"difficulty"}
    assert signal_names["authz"] == {"admin"}
    assert signal_names["keyword"] == {"critical_event"}


def test_signal_reference_exists_is_scoped_by_family_and_exact_runtime_name():
    signal_names = {
        "keyword": {"security"},
        "authz": {"admin-access"},
    }

    assert signal_reference_exists(signal_names, "keyword", "security")
    assert not signal_reference_exists(signal_names, "keyword", "security:match")
    assert signal_reference_exists(signal_names, "authz", "admin-access")
    assert not signal_reference_exists(signal_names, "complexity", "security:match")
    assert not signal_reference_exists(signal_names, "authz", "security")


def test_projection_reference_index_collects_mapping_outputs():
    projections = Projections(
        mappings=[
            {
                "name": "difficulty_band",
                "source": "difficulty_score",
                "method": "threshold_bands",
                "outputs": [
                    {"name": "balance_simple", "lt": 0.15},
                    {"name": "balance_medium", "gte": 0.15, "lt": 0.45},
                ],
            }
        ]
    )

    assert build_projection_reference_index(projections) == {
        "balance_simple",
        "balance_medium",
    }


def test_decision_accepts_typed_output_contract_spec():
    decision = Decision(
        name="gpqa",
        description="strict choice route",
        priority=100,
        rules={"operator": "AND", "conditions": []},
        output_contract="Return exactly one answer letter: A, B, C, or D.",
        output_contract_spec={
            "type": "choice",
            "choice_set": {"values": ["A", "B", "C", "D"]},
            "render": {"mode": "value"},
            "extract": {"mode": "exact", "sources": ["content"]},
        },
        modelRefs=[{"model": "model-a", "use_reasoning": False}],
    )

    assert decision.output_contract_spec is not None
    assert decision.output_contract_spec.choice_set is not None
    assert decision.output_contract_spec.choice_set.values == ["A", "B", "C", "D"]


def test_decision_without_rules_is_a_match_all_fallback():
    decision = Decision(
        name="fallback",
        description="terminal route",
        priority=1,
        modelRefs=[{"model": "model-a", "use_reasoning": False}],
    )

    assert decision.rules.operator == "AND"
    assert decision.rules.conditions == []


def test_decision_enforces_minimum_candidates_after_materialization():
    with pytest.raises(ValueError, match="minimum_candidates=2"):
        Decision(
            name="panel",
            priority=1,
            modelRefs=[{"model": "model-a", "use_reasoning": False}],
            algorithm=AlgorithmConfig(type="fusion", minimum_candidates=2),
        )

    model_free = Decision(
        name="model-free-panel",
        priority=1,
        modelRefs=[],
        algorithm=AlgorithmConfig(type="fusion", minimum_candidates=2),
    )
    assert model_free.modelRefs == []


def test_decision_accepts_terminal_action_output_contract_spec():
    decision = Decision(
        name="terminal",
        description="terminal action route",
        priority=100,
        rules={"operator": "AND", "conditions": []},
        output_contract="Return one terminal action JSON object.",
        output_contract_spec={
            "type": "structured_json",
            "json_schema": {"schema_ref": "terminal_action_v1"},
            "extract": {
                "mode": "json_object",
                "sources": ["content", "candidate_responses"],
            },
        },
        modelRefs=[{"model": "model-a", "use_reasoning": False}],
    )

    assert decision.output_contract_spec is not None
    assert decision.output_contract_spec.json_schema is not None
    assert decision.output_contract_spec.json_schema.schema_ref == "terminal_action_v1"
