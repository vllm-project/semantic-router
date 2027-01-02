import json
from copy import deepcopy
from pathlib import Path

import pytest
import yaml
from cli.commands.optimize import optimize
from cli.commands.recipe_learning import build_recipe_learning_artifact
from cli.commands.recipe_learning_findings import build_run_findings
from cli.commands.recipe_learning_runs import (
    build_run_model_choice,
    group_runs,
    wilson_interval,
)
from click.testing import CliRunner


def _record(conversation, turn, model, cost, decision="code", outcome=None, stamp="t"):
    record = {
        "id": f"{conversation}-{turn}",
        "session_id": "s-" + conversation,
        "conversation_id": conversation,
        "turn_index": turn,
        "timestamp": f"2026-10-20T00:00:{turn:02d}Z",
        "decision": decision,
        "selected_model": model,
        "actual_cost": cost,
        "outcomes": [],
    }
    if outcome is not None:
        record["outcomes"].append(
            {
                "timestamp": stamp,
                "target": "model",
                "target_ref": model,
                "verdict": outcome,
            }
        )
    return record


def _runs(model, n, successes, cost_per_turn, turns=3, decision="code", prefix=None):
    records = []
    for i in range(n):
        conv = f"{prefix or model}-{i}"
        verdict = "good_fit" if i < successes else "underpowered"
        for turn in range(turns):
            records.append(
                _record(
                    conv,
                    turn,
                    model,
                    cost_per_turn,
                    decision,
                    verdict if turn == 0 else None,
                )
            )
    return records


def test_run_cost_sums_every_turn_and_outcome_comes_from_any_record():
    records = [
        _record("a", 0, "cheap", 0.01),
        _record("a", 1, "cheap", 0.02),
        _record("a", 2, "cheap", 0.03, outcome="good_fit"),
    ]
    runs, unidentified = group_runs(records)
    assert unidentified == 0
    assert abs(runs["a"].cost - 0.06) < 1e-12
    assert runs["a"].model == "cheap"
    assert runs["a"].outcome[1] is True


def test_latest_outcome_wins_and_failed_counts_as_failure():
    records = [
        _record(
            "a", 0, "cheap", 0.01, outcome="good_fit", stamp="2026-10-20T01:00:00Z"
        ),
        _record("a", 1, "cheap", 0.01, outcome="failed", stamp="2026-10-20T02:00:00Z"),
    ]
    runs, _ = group_runs(records)
    assert runs["a"].outcome[1] is False


def test_switched_run_belongs_to_its_first_model_but_stays_out_of_the_statistics():
    records = [
        _record("a", 1, "strong", 0.5),
        _record("a", 0, "cheap", 0.01, outcome="good_fit"),
    ]
    payload = build_run_model_choice(records)
    models = payload["per_decision"]["code"]["models"]
    assert list(models) == ["cheap"]
    assert models["cheap"]["runs"] == 1
    assert models["cheap"]["switched_runs"] == 1
    assert models["cheap"]["labeled_runs"] == 0


def test_times_compare_as_times_not_strings():
    # replay timestamps drop trailing zeros: .1Z is earlier than .15Z
    early = _record(
        "a", 0, "cheap", 0.01, outcome="underpowered", stamp="2026-10-20T00:00:03.1Z"
    )
    late = _record(
        "a", 0, "cheap", 0.01, outcome="good_fit", stamp="2026-10-20T00:00:03.15Z"
    )
    late["id"] = "a-0b"
    runs, _ = group_runs([late, early])
    assert runs["a"].outcome[1] is True


def test_under_sampled_model_can_block_a_confident_call():
    # "rare" has only 10 runs, too few to be recommended, but its wide interval
    # still overlaps the leader's, so the leader is not confident.
    records = _runs("lead", 300, 180, 0.01, turns=1) + _runs(
        "rare", 10, 7, 0.01, turns=1
    )
    rec = build_run_model_choice(records, [1.0])["per_decision"]["code"][
        "recommendations"
    ][0]
    assert rec["model"] == "lead"
    assert rec["confident"] is False
    assert "rare" in rec["reason"]


def test_cost_uncertainty_can_block_a_confident_call():
    # Same success rates; a's runs cost 0.10 on average but vary widely.
    records = []
    for i in range(40):
        records.append(
            _record(f"a{i}", 0, "a", 0.0 if i % 2 else 0.2, outcome="good_fit")
        )
        records.append(_record(f"b{i}", 0, "b", 0.15, outcome="good_fit"))
    rec = build_run_model_choice(records, [1.0])["per_decision"]["code"][
        "recommendations"
    ][0]
    assert rec["model"] == "a"
    assert rec["confident"] is False


def test_records_without_identity_are_counted_not_grouped():
    record = _record("a", 0, "cheap", 0.01)
    record["conversation_id"] = ""
    record["session_id"] = ""
    payload = build_run_model_choice([record])
    assert payload["runs"] == 0
    assert payload["unidentified_records"] == 1


def test_wilson_interval_brackets_the_rate():
    low, high = wilson_interval(30, 50)
    assert low < 0.6 < high
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_recommendation_depends_on_value_per_success():
    # cheap: 60% at $0.05 per run; strong: 75% at $0.75 per run. At $10 per success
    # the strong model wins only once enough runs narrow both intervals.
    records = _runs("cheap", 1000, 600, 0.05, turns=1) + _runs(
        "strong", 1000, 750, 0.75, turns=1
    )
    payload = build_run_model_choice(records, [1.0, 10.0])
    low_value, high_value = payload["per_decision"]["code"]["recommendations"]
    assert low_value["model"] == "cheap" and low_value["confident"]
    assert high_value["model"] == "strong" and high_value["confident"]


def test_wide_intervals_are_not_confident():
    records = _runs("cheap", 200, 120, 0.05 / 3) + _runs("strong", 200, 150, 0.25)
    rec = build_run_model_choice(records, [10.0])["per_decision"]["code"][
        "recommendations"
    ][0]
    assert rec["model"] == "strong"
    assert rec["confident"] is False


def test_close_models_are_not_confident():
    records = _runs("a", 30, 15, 0.01) + _runs("b", 30, 16, 0.01)
    rec = build_run_model_choice(records, [1.0])["per_decision"]["code"][
        "recommendations"
    ][0]
    assert rec["model"] == "b"
    assert rec["confident"] is False


def test_too_few_labeled_runs_gives_no_recommendation():
    rec = build_run_model_choice(_runs("a", 5, 3, 0.01), [1.0])["per_decision"]["code"][
        "recommendations"
    ][0]
    assert rec["model"] is None


def test_confident_recommendation_becomes_default_model_patch():
    records = _runs("cheap", 200, 120, 0.05 / 3) + _runs("strong", 200, 150, 0.25)
    recipe = {
        "decisions": [
            {"name": "code", "modelRefs": [{"model": "strong"}, {"model": "cheap"}]}
        ]
    }
    artifact = build_recipe_learning_artifact(
        records, {}, recipe, values_per_success=[1.0]
    )
    findings = [f for f in artifact["findings"] if f["type"] == "default_model"]
    assert len(findings) == 1
    assert findings[0]["evidence"]["current_default"] == "strong"
    suggestion = next(
        s
        for s in artifact["recipe_patch"]["suggestions"]
        if s["finding_type"] == "default_model"
    )
    assert suggestion["path"] == "/decisions/code/modelRefs"
    assert suggestion["action"] == "reorder"
    candidate = next(
        c
        for c in artifact["candidate_recipes"]
        if c["patch"]["suggestions"][0] == suggestion
    )
    refs = candidate["recipe"]["decisions"][0]["modelRefs"]
    assert [r["model"] for r in refs] == ["cheap", "strong"]


def test_no_finding_when_recommendation_is_already_the_default():
    records = _runs("cheap", 200, 120, 0.05 / 3) + _runs("strong", 200, 150, 0.25)
    recipe = {
        "decisions": [
            {"name": "code", "modelRefs": [{"model": "cheap"}, {"model": "strong"}]}
        ]
    }
    artifact = build_recipe_learning_artifact(
        records, {}, recipe, values_per_success=[1.0]
    )
    assert not [f for f in artifact["findings"] if f["type"] == "default_model"]


def test_no_values_means_no_recommendations():
    payload = build_run_model_choice(_runs("a", 30, 15, 0.01))
    assert payload["per_decision"]["code"]["recommendations"] == []


def _typed_escalate_runs():
    records = _runs("native-kai", 200, 150, 0.05, decision="typed-escalate")
    records += _runs("native-vega", 200, 120, 0.25, decision="typed-escalate")
    for record in records:
        record["recipe"] = "native-handwritten"
    return records


def test_recipe_owned_decision_reads_its_recipe_default():
    config = yaml.safe_load(
        (Path(__file__).parents[3] / "config" / "config.yaml").read_text()
    )
    runs = build_run_model_choice(_typed_escalate_runs(), [1.0])
    (rec,) = runs["per_decision"]["native-handwritten/typed-escalate"][
        "recommendations"
    ]
    assert rec["model"] == "native-kai" and rec["confident"]
    assert build_run_findings(runs, config) == []


def test_recipe_owned_decision_patch_lands_in_its_recipe():
    default = {"name": "typed-escalate", "modelRefs": [{"model": "native-vega"}]}
    recipe = {
        "recipes": [
            {"name": "default", "decisions": [default]},
            {
                "name": "native-handwritten",
                "decisions": [
                    {
                        "name": "typed-escalate",
                        "modelRefs": [
                            {"model": "native-vega"},
                            {"model": "native-kai"},
                        ],
                    }
                ],
            },
        ],
    }
    artifact = build_recipe_learning_artifact(
        _typed_escalate_runs(), {}, recipe, values_per_success=[1.0]
    )
    (candidate,) = [
        c
        for c in artifact["candidate_recipes"]
        if c["patch"]["suggestions"][0]["finding_type"] == "default_model"
    ]
    assert candidate["patch"]["suggestions"][0]["recipe"] == "native-handwritten"
    owned = candidate["recipe"]["recipes"][1]["decisions"][0]
    assert [r["model"] for r in owned["modelRefs"]] == ["native-kai", "native-vega"]
    assert candidate["recipe"]["recipes"][0]["decisions"][0] == default


def _unpriced(row):
    del row["actual_cost"]
    row["cost_accounting"] = {"unpriced_reason": "pricing_not_configured"}


def test_missing_price_cannot_establish_a_cheaper_default():
    a = _runs("A", 20, 20, 0.0, turns=1)
    b = _runs("B", 20, 20, 0.25, turns=1)
    for row in a:
        _unpriced(row)
    result = build_run_model_choice(a + b, [1.0])["per_decision"]["code"]
    assert result["models"]["A"]["labeled_runs"] == 20
    assert result["models"]["A"]["unpriced_runs"] == 20
    assert not result["recommendations"][0]["confident"]


def test_explicit_zero_remains_a_known_price():
    a = _runs("A", 20, 20, 0.0, turns=1)
    b = _runs("B", 20, 20, 0.25, turns=1)
    result = build_run_model_choice(a + b, [1.0])["per_decision"]["code"]
    rec = result["recommendations"][0]
    assert result["models"]["A"]["unpriced_runs"] == 0
    assert rec["model"] == "A" and rec["confident"]


def test_unpriced_second_turn_keeps_the_outcome_but_not_cost_confidence():
    a = _runs("A", 20, 20, 0.01, turns=2)
    b = _runs("B", 20, 20, 0.125, turns=2)
    for row in a:
        if row["turn_index"] == 1:
            _unpriced(row)
    result = build_run_model_choice(a + b, [1.0])["per_decision"]["code"]
    assert result["models"]["A"]["labeled_runs"] == 20
    assert not result["recommendations"][0]["confident"]


def _shadow_outcome(
    verdict="failed",
    stamp="2026-10-20T02:00:00Z",
    target_ref="shadow-candidate",
    source="shadow_dispatch",
    redacted=False,
):
    outcome = {
        "timestamp": stamp,
        "source": source,
        "target": "model",
        "verdict": verdict,
    }
    if redacted:
        outcome["content_redacted"] = True
    else:
        outcome["target_ref"] = target_ref
        outcome["reason"] = "timeout" if verdict == "failed" else "completed"
    return outcome


@pytest.mark.parametrize(
    "shadow",
    [
        _shadow_outcome(verdict="failed", target_ref="shadow-candidate"),
        _shadow_outcome(verdict="failed", redacted=True),
        _shadow_outcome(verdict="failed", source=" SHADOW_DISPATCH ", redacted=True),
    ],
    ids=["with-target-ref", "redacted-without-target-ref", "trimmed-case-source"],
)
def test_failed_shadow_outcome_alone_leaves_run_unlabeled(shadow):
    record = _record("run-1", 0, "primary-a", 0.01)
    record["outcomes"].append(shadow)

    payload = build_run_model_choice([record])
    stats = payload["per_decision"]["code"]["models"]["primary-a"]
    assert payload["runs"] == 1
    assert payload["labeled_runs"] == 0
    assert stats["runs"] == 1
    assert stats["labeled_runs"] == 0
    assert stats["success_rate"] is None
    assert stats["success_interval"] is None
    assert stats["cost_per_run"] is None


@pytest.mark.parametrize(
    "shadow_first", [False, True], ids=["primary-first", "shadow-first"]
)
@pytest.mark.parametrize("redacted", [False, True], ids=["full", "redacted"])
def test_later_shadow_failure_does_not_override_primary_good_fit(
    shadow_first, redacted
):
    primary = {
        "timestamp": "2026-10-20T01:00:00Z",
        "source": "agent",
        "target": "model",
        "target_ref": "primary-a",
        "verdict": "good_fit",
    }
    shadow = _shadow_outcome(
        verdict="failed",
        stamp="2026-10-20T02:00:00Z",
        target_ref="shadow-b",
        redacted=redacted,
    )
    record = _record("run-1", 0, "primary-a", 0.01)
    record["outcomes"] = [shadow, primary] if shadow_first else [primary, shadow]

    payload = build_run_model_choice([record])
    stats = payload["per_decision"]["code"]["models"]["primary-a"]
    assert payload["labeled_runs"] == 1
    assert stats["labeled_runs"] == 1
    assert stats["success_rate"] == 1.0


@pytest.mark.parametrize("reverse_turns", [False, True], ids=["in-order", "reversed"])
def test_later_turn_shadow_failure_does_not_override_earlier_primary_outcome(
    reverse_turns,
):
    turn0 = _record(
        "run-1", 0, "primary-a", 0.01, outcome="good_fit", stamp="2026-10-20T01:00:00Z"
    )
    turn1 = _record("run-1", 1, "primary-a", 0.02)
    turn1["outcomes"].append(
        _shadow_outcome(verdict="failed", stamp="2026-10-20T02:00:00Z")
    )
    records = [turn1, turn0] if reverse_turns else [turn0, turn1]

    payload = build_run_model_choice(records)
    stats = payload["per_decision"]["code"]["models"]["primary-a"]
    assert payload["labeled_runs"] == 1
    assert stats["labeled_runs"] == 1
    assert stats["success_rate"] == 1.0
    assert stats["cost_per_run"] == pytest.approx(0.03)


@pytest.mark.parametrize(
    ("source", "verdict"),
    [("agent", "failed"), ("eval", "underpowered")],
)
def test_non_shadow_primary_failures_still_count(source, verdict):
    record = _record("run-1", 0, "primary-a", 0.01)
    record["outcomes"].append(
        {
            "timestamp": "2026-10-20T01:00:00Z",
            "source": source,
            "target": "model",
            "target_ref": "primary-a",
            "verdict": verdict,
        }
    )

    payload = build_run_model_choice([record])
    stats = payload["per_decision"]["code"]["models"]["primary-a"]
    assert payload["labeled_runs"] == 1
    assert stats["labeled_runs"] == 1
    assert stats["success_rate"] == 0.0


def test_latest_valid_primary_outcome_wins_when_shadow_outcomes_are_present():
    turn0 = _record("run-1", 0, "primary-a", 0.01)
    turn0["outcomes"] = [
        {
            "timestamp": "2026-10-20T01:00:00Z",
            "source": "agent",
            "target": "model",
            "target_ref": "primary-a",
            "verdict": "failed",
        },
        _shadow_outcome(verdict="failed", stamp="2026-10-20T03:00:00Z"),
    ]
    turn1 = _record("run-1", 1, "primary-a", 0.01)
    turn1["outcomes"] = [
        {
            "timestamp": "2026-10-20T02:00:00Z",
            "source": "agent",
            "target": "model",
            "target_ref": "primary-a",
            "verdict": "good_fit",
        },
        _shadow_outcome(verdict="failed", stamp="2026-10-20T04:00:00Z"),
    ]
    runs, _ = group_runs([turn1, turn0])
    assert runs["run-1"].outcome is not None
    assert runs["run-1"].outcome[1] is True


def test_switched_runs_handling_unchanged_with_shadow_outcomes():
    turn0 = _record(
        "run-1", 0, "cheap", 0.01, outcome="good_fit", stamp="2026-10-20T01:00:00Z"
    )
    turn0["outcomes"].append(
        _shadow_outcome(verdict="failed", stamp="2026-10-20T02:00:00Z")
    )
    turn1 = _record("run-1", 1, "strong", 0.5)
    payload = build_run_model_choice([turn1, turn0])
    models = payload["per_decision"]["code"]["models"]
    assert list(models) == ["cheap"]
    assert models["cheap"]["runs"] == 1
    assert models["cheap"]["switched_runs"] == 1
    assert models["cheap"]["labeled_runs"] == 0
    assert models["cheap"]["success_rate"] is None


def test_shadow_failures_do_not_change_recommendation_and_keep_shadow_evidence(
    tmp_path,
):
    a_records = _runs("A", 20, 20, 0.01, turns=1)
    b_records = _runs("B", 20, 10, 0.01, turns=1)
    for row in a_records + b_records:
        row["outcomes"][0]["source"] = "agent"
        row["outcomes"][0]["timestamp"] = "2026-10-20T01:00:00Z"

    baseline = build_run_model_choice(a_records + b_records, [1.0])
    baseline_code = baseline["per_decision"]["code"]
    assert baseline_code["models"]["A"]["success_rate"] == 1.0
    assert baseline_code["recommendations"][0]["model"] == "A"
    assert baseline_code["recommendations"][0]["confident"] is True

    with_shadows = deepcopy(a_records) + deepcopy(b_records)
    for row in with_shadows[:20]:
        row["outcomes"].append(
            _shadow_outcome(
                verdict="failed",
                stamp="2026-10-20T02:00:00Z",
                target_ref="shadow-c",
            )
        )

    recipe = {
        "decisions": [{"name": "code", "modelRefs": [{"model": "B"}, {"model": "A"}]}]
    }
    artifact = build_recipe_learning_artifact(
        with_shadows, {}, recipe, values_per_success=[1.0]
    )
    runs_code = artifact["metrics"]["runs"]["per_decision"]["code"]
    assert runs_code["models"]["A"] == baseline_code["models"]["A"]
    assert runs_code["models"]["B"] == baseline_code["models"]["B"]
    assert runs_code["recommendations"] == baseline_code["recommendations"]

    default_findings = [f for f in artifact["findings"] if f["type"] == "default_model"]
    assert len(default_findings) == 1
    assert default_findings[0]["evidence"]["recommended_model"] == "A"

    # Shadow outcomes stay intact for decision metrics and per-model experience seeds.
    assert (
        artifact["metrics"]["per_decision"]["code"]["outcomes"]["model"]["failed"] == 20
    )
    seeds = {
        item["model"]: item for item in artifact["experience_seed_pack"]["records"]
    }
    assert seeds["A"]["good_fit_count"] == 20
    assert seeds["A"]["failed_count"] == 0
    assert seeds["shadow-c"]["failed_count"] == 20

    replay_path = tmp_path / "replay.json"
    replay_path.write_text(
        json.dumps({"object": "router_replay.list", "data": with_shadows}),
        encoding="utf-8",
    )
    result = CliRunner().invoke(
        optimize,
        [
            "recipe-learning",
            "--replay-file",
            str(replay_path),
            "--value-per-success",
            "1",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    cli_artifact = json.loads(result.stdout)
    cli_code = cli_artifact["metrics"]["runs"]["per_decision"]["code"]
    assert cli_code["models"]["A"]["success_rate"] == 1.0
    assert cli_code["recommendations"][0]["model"] == "A"
    assert cli_code["recommendations"][0]["confident"] is True
    assert (
        cli_artifact["metrics"]["per_decision"]["code"]["outcomes"]["model"]["failed"]
        == 20
    )


def _keep_warm_outcome(
    verdict="failed",
    stamp="2026-10-20T02:00:00Z",
    target_ref="primary-a",
    source="prompt_cache_keep_warm",
    redacted=False,
):
    outcome = {
        "timestamp": stamp,
        "source": source,
        "target": "model",
        "verdict": verdict,
    }
    if redacted:
        outcome["content_redacted"] = True
    else:
        outcome["target_ref"] = target_ref
        outcome["reason"] = "call_failed" if verdict == "failed" else "kept_warm"
    return outcome


@pytest.mark.parametrize(
    "warm_read",
    [
        _keep_warm_outcome(verdict="failed", target_ref="primary-a"),
        _keep_warm_outcome(verdict="failed", redacted=True),
        _keep_warm_outcome(
            verdict="failed", source=" PROMPT_CACHE_KEEP_WARM ", redacted=True
        ),
    ],
    ids=["with-target-ref", "redacted-without-target-ref", "trimmed-case-source"],
)
def test_failed_prompt_cache_keep_warm_outcome_alone_leaves_run_unlabeled(warm_read):
    record = _record("run-1", 0, "primary-a", 0.01)
    record["outcomes"].append(warm_read)

    payload = build_run_model_choice([record])
    stats = payload["per_decision"]["code"]["models"]["primary-a"]
    assert payload["runs"] == 1
    assert payload["labeled_runs"] == 0
    assert stats["runs"] == 1
    assert stats["labeled_runs"] == 0
    assert stats["success_rate"] is None


@pytest.mark.parametrize(
    "warm_first", [False, True], ids=["primary-first", "warm-first"]
)
@pytest.mark.parametrize("redacted", [False, True], ids=["full", "redacted"])
def test_later_prompt_cache_keep_warm_failure_does_not_override_primary_good_fit(
    warm_first, redacted
):
    primary = {
        "timestamp": "2026-10-20T01:00:00Z",
        "source": "agent",
        "target": "model",
        "target_ref": "primary-a",
        "verdict": "good_fit",
    }
    warm_read = _keep_warm_outcome(
        verdict="failed",
        stamp="2026-10-20T02:00:00Z",
        target_ref="primary-a",
        redacted=redacted,
    )
    record = _record("run-1", 0, "primary-a", 0.01)
    record["outcomes"] = [warm_read, primary] if warm_first else [primary, warm_read]

    payload = build_run_model_choice([record])
    stats = payload["per_decision"]["code"]["models"]["primary-a"]
    assert payload["labeled_runs"] == 1
    assert stats["labeled_runs"] == 1
    assert stats["success_rate"] == 1.0


def test_redacted_shadow_failure_skips_experience_attribution_and_preserves_evidence():
    unlabeled_record = _record("run-unlabeled", 0, "A", 0.01)
    unlabeled_record["outcomes"].append(
        _shadow_outcome(verdict="failed", stamp="2026-10-20T02:00:00Z", redacted=True)
    )
    unlabeled_artifact = build_recipe_learning_artifact([unlabeled_record], {})
    assert unlabeled_artifact["metrics"]["runs"]["labeled_runs"] == 0
    assert (
        unlabeled_artifact["metrics"]["per_decision"]["code"]["outcomes"]["model"][
            "failed"
        ]
        == 1
    )
    assert unlabeled_artifact["experience_seed_pack"]["records"] == []

    labeled_record = _record(
        "run-labeled",
        0,
        "A",
        0.01,
        outcome="good_fit",
        stamp="2026-10-20T01:00:00Z",
    )
    labeled_record["outcomes"][0]["source"] = "agent"
    labeled_record["outcomes"].append(
        _shadow_outcome(verdict="failed", stamp="2026-10-20T02:00:00Z", redacted=True)
    )
    labeled_artifact = build_recipe_learning_artifact([labeled_record], {})
    assert (
        labeled_artifact["metrics"]["runs"]["per_decision"]["code"]["models"]["A"][
            "success_rate"
        ]
        == 1.0
    )
    assert (
        labeled_artifact["metrics"]["per_decision"]["code"]["outcomes"]["model"][
            "failed"
        ]
        == 1
    )
    seeds = {
        item["model"]: item
        for item in labeled_artifact["experience_seed_pack"]["records"]
    }
    assert list(seeds) == ["A"]
    assert seeds["A"]["good_fit_count"] == 1
    assert seeds["A"]["failed_count"] == 0


@pytest.mark.parametrize(
    "warm_read",
    [
        _keep_warm_outcome(
            verdict="failed", stamp="2026-10-20T02:00:00Z", target_ref="A"
        ),
        _keep_warm_outcome(
            verdict="failed", stamp="2026-10-20T02:00:00Z", redacted=True
        ),
        _keep_warm_outcome(
            verdict="failed",
            stamp="2026-10-20T02:00:00Z",
            target_ref="A",
            source=" PROMPT_CACHE_KEEP_WARM ",
        ),
    ],
    ids=["with-target-ref", "redacted-without-target-ref", "trimmed-case-source"],
)
def test_failed_prompt_cache_keep_warm_skips_experience_seed_and_preserves_evidence(
    warm_read,
):
    unlabeled_record = _record("run-unlabeled", 0, "A", 0.01)
    unlabeled_record["outcomes"].append(deepcopy(warm_read))
    unlabeled_artifact = build_recipe_learning_artifact([unlabeled_record], {})
    assert unlabeled_artifact["metrics"]["runs"]["labeled_runs"] == 0
    assert (
        unlabeled_artifact["metrics"]["per_decision"]["code"]["outcomes"]["model"][
            "failed"
        ]
        == 1
    )
    assert unlabeled_artifact["experience_seed_pack"]["records"] == []

    labeled_record = _record(
        "run-labeled",
        0,
        "A",
        0.01,
        outcome="good_fit",
        stamp="2026-10-20T01:00:00Z",
    )
    labeled_record["outcomes"][0]["source"] = "agent"
    labeled_record["outcomes"].append(deepcopy(warm_read))
    labeled_artifact = build_recipe_learning_artifact([labeled_record], {})
    assert (
        labeled_artifact["metrics"]["runs"]["per_decision"]["code"]["models"]["A"][
            "success_rate"
        ]
        == 1.0
    )
    assert (
        labeled_artifact["metrics"]["per_decision"]["code"]["outcomes"]["model"][
            "failed"
        ]
        == 1
    )
    seeds = {
        item["model"]: item
        for item in labeled_artifact["experience_seed_pack"]["records"]
    }
    assert list(seeds) == ["A"]
    assert seeds["A"]["good_fit_count"] == 1
    assert seeds["A"]["failed_count"] == 0
    assert seeds["A"]["support"]["model_outcomes"] == 1
