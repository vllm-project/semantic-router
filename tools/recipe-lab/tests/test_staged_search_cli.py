"""Exercise the public staged-search loop on deterministic graded development packets."""

import copy
import shutil

import pytest
import yaml
from recipe_lab.loop import Ledger
from recipe_lab.search import search_tree
from tests import test_improver_eval as evaluation
from tests import test_schedule as schedules
from tests import test_signature as prefixes
from tests.test_loop import get, put
from tests.test_rule_branch_action import document

METHOD = "tree_guided"
STUDY = "staged-dev"
SIGNALS = ["difficulty", "analysis", "failure", "editing"]


@pytest.fixture
def trial():
    pilot = schedules.ScheduleTest()
    pilot.setUp()
    try:
        # Reuse just the two-task runner fixture, with a separate study ledger.
        pilot.run.workspace = pilot.root / "staged-workspace"
        pilot.ledger = Ledger(pilot.run.workspace)
        yield pilot
    finally:
        pilot.doCleanups()


def install_recipe(trial):
    config = document()
    parent = trial.root / "fixed/config.yaml"
    config["providers"] = get(parent)["providers"]
    recipe = config["recipes"][0]
    recipe["signals"]["systemone"] = [
        {
            "name": name,
            "question": {"type": "choice", "choices": [{"key": "yes"}, {"key": "no"}]},
        }
        for name in SIGNALS
    ]
    strong, fast = recipe["decisions"]
    strong["modelRefs"] = [{"model": "A"}]
    fast["modelRefs"] = [{"model": "B"}]
    strong["rules"]["conditions"] = [
        {"type": "systemone", "name": name, "label": "yes"} for name in SIGNALS
    ]
    put(parent, config)


def observed_prefixes(trial, arm):
    """Emit the evaluator's per-request observations for this deployed OR rule."""
    root = trial.root / arm
    config = root / "config.yaml"
    decisions = yaml.safe_load(config.read_bytes())["recipes"][0]["decisions"]
    active = {c["name"] for c in decisions[0]["rules"]["conditions"]}
    rows = []
    for task in ("guard", "task"):
        binding = root / "dsh/bindings" / task / f"{arm}.json"
        put(
            binding, {**get(binding), "source_sha256": evaluation.pin(config)["sha256"]}
        )
        folder = root / "dsh/runs" / task / arm / "main"
        result = folder / "result.json"
        put(
            result,
            {**get(result), "model_requests": 12, "agent_seconds": 4 + 2 * len(active)},
        )
        log = prefixes.receipts([1] * 12)
        native = []
        for index, reply in enumerate(log[1::2]):
            hit = SIGNALS[index % len(SIGNALS)]
            strong = hit in active
            model = "A" if strong else "B"
            decision = "strong" if strong else "fast"
            rid = f"{arm}-{task}-{index}"
            reply.update(
                selected_model=model,
                returned_model=model,
                selected_decision=decision,
                replay_id=rid,
                elapsed_s=0.1,
            )
            native.append(
                {
                    "request_id": rid,
                    "response_headers": {
                        "x-vsr-replay-id": rid,
                        "x-vsr-selected-model": model,
                    },
                }
            )
            rows.append(
                {
                    "request_id": rid,
                    "decision": decision,
                    "duration_ms": 100,
                    "signals": {"decision": [f"{hit}:yes"]},
                    "signal_values": {
                        f"systemone:{name}:{label}": float(
                            (name == hit) == (label == "yes")
                        )
                        for name in SIGNALS
                        for label in ("yes", "no")
                    },
                }
            )
        (folder / "requests.jsonl").write_bytes(prefixes.encode_rows(log))
        (root / task).mkdir(exist_ok=True)
        (root / task / "requests.jsonl").write_bytes(prefixes.encode_rows(native))
    packet = trial.root / f"{arm}-signals.json"
    put(
        packet,
        {
            "schema": "recipe-lab-signal-evidence-v1",
            "router_config_sha256": evaluation.pin(config)["sha256"],
            "requests": rows,
        },
    )
    return packet


def enroll(trial, episodes=12, slots=("stage-one", "stage-two"), **protocol_fields):
    root = trial.root
    splits = {}
    for split, ids in (("dev", ["a" * 64, "f" * 64]), ("holdout", ["9" * 64])):
        path = root / f"{split}.json"
        put(
            path,
            {
                "schema": "recipe-lab-search-split-v2",
                "study": STUDY,
                "methods": [METHOD],
                "split": split,
                "instruction_sha256": ids,
            },
        )
        splits[split] = evaluation.pin(path)
    protocol = root / "staged-protocol.json"
    put(
        protocol,
        {
            "schema": "recipe-lab-search-preflight-v3",
            "study": STUDY,
            "based_on": trial.base,
            "prefixes": trial.base,
            "seed": 7,
            "methods": [METHOD],
            "stage_transitions": True,
            "tree": None,
            "action_spaces": [],
            "budget": {"episodes": episodes, "proposal_model_tokens": 0},
            "split_plans": splits,
            **protocol_fields,
        },
    )
    allocation = root / "staged-allocation.json"
    put(
        allocation,
        {
            "schema": "recipe-lab-search-allocation-v1",
            "study": STUDY,
            "protocol_sha256": evaluation.pin(protocol)["sha256"],
            "methods": {METHOD: slots},
        },
    )
    common = [
        "--protocol",
        protocol,
        "--candidate-trials-per-method",
        len(slots),
        "--target-prefixes",
        trial.base,
    ]
    enrollment = trial.run.cli("search-enroll", *common, "--allocation", allocation)
    return protocol, common, enrollment


def build_card(root, trial, current, evidence, name):
    cli = trial.run.cli
    stage = ["search-stage", "--study", STUDY]
    decision = cli(*stage, "--decide")
    receipt = decision["receipt"]
    selected = receipt["selected"] or receipt["measurement"]["target"]
    candidate_sha = selected.get("config_sha256") or selected["candidate_sha256"]
    assert selected["proposal"]["space"]["action"] == "remove_rule_branch"
    saved = root / f"{name}-decision.json"
    put(saved, decision)
    candidate = root / f"{name}-candidate.yaml"
    proposed = cli(
        "propose", "--base", trial.base, "--decision-receipt", saved, "--out", candidate
    )
    assert (
        proposed["config_sha256"]
        == candidate_sha
        == evaluation.pin(candidate)["sha256"]
    )
    shutil.copyfile(candidate, trial.candidate)
    next_packet = observed_prefixes(trial, "draft")
    space = root / f"{name}-space.json"
    put(space, selected["proposal"]["space"])
    signature = root / f"{name}-signature.json"
    put(
        signature,
        cli(
            "signature",
            "--base",
            trial.base,
            "--prefixes",
            trial.base,
            "--candidate",
            candidate,
            "--space",
            space,
            "--value",
            selected["proposal"]["value"],
            "--signal-evidence",
            evidence,
            "--fast",
            "B",
        ),
    )
    card = root / f"{name}.json"
    put(
        card,
        {
            **{
                key: trial.protocol[key]
                for key in (
                    "hypotheses",
                    "prediction",
                    "target_task",
                    "guard_task",
                    "decisions",
                    "budget_episodes",
                    "repeats",
                )
            },
            "schema": "recipe-lab-schedule-v3",
            "study": name,
            "based_on": trial.base,
            "search_stage_sha256": current["stage_sha256"],
            "mode": receipt["mode"],
            "allocator_receipt": receipt,
            **(
                {"measurement": {"cases": selected["cases"]}}
                if receipt["mode"] == "MEASURE"
                else {}
            ),
            "tree_node": {
                "family": selected["family"],
                "class_id": selected["class_id"],
                "tree_sha256": receipt["tree_sha256"],
                "config_sha256": candidate_sha,
            },
            "prediction_detail": {
                "expected_change": "fewer strong calls",
                "mechanism": "remove one OR condition",
                "success": "the guard holds and the target finishes faster",
            },
            "signal_evidence": evidence.relative_to(root).as_posix(),
            "space": space.name,
            "signature": signature.name,
            "signature_sha256": evaluation.pin(signature)["sha256"],
            "candidate": candidate.name,
        },
    )
    return card, candidate, next_packet


def run_card(trial, card, grade=lambda slot: True):
    cli = trial.run.cli
    stage = ["search-stage", "--study", STUDY]
    schedule = ["schedule", "--card", card]
    step = cli(*schedule)
    assert cli(*stage, "--decide")["status"] == "resume_open_trial"
    while step["status"] == "run":
        slot = step["next"]
        attempt = trial.fresh_run(
            slot,
            strict=grade(slot),
            seconds=12 if slot["role"] == "baseline" else 8,
            fresh_replay_ids=True,
        )
        put(trial.attempt, attempt)
        step = cli(*schedule, "--attempt", trial.attempt)
    assert set(step["baseline_feedback"]) == {"parent"}
    return step


def paired_stage(root, trial, current, evidence, name):
    cli = trial.run.cli
    stage = ["search-stage", "--study", STUDY]
    card, candidate, next_packet = build_card(root, trial, current, evidence, name)
    step = run_card(trial, card)
    assert step["status"] == "advance" and step["spent_episodes"] == 4
    measured = trial.run.record("draft")
    promote = [
        *stage,
        "--from-stage",
        current["stage_sha256"],
        "--promote",
        card,
        "--parent",
        measured,
        "--fast",
        "B",
        "--signal-evidence",
        next_packet,
    ]
    promoted = cli(*promote)
    assert promoted == cli(*promote) == cli(*stage)
    assert promoted["parent"]["measurement"] == measured
    return promoted, card, candidate, next_packet


def test_register_promote_resume_and_freeze(trial):
    root, cli = trial.root, trial.run.cli
    install_recipe(trial)
    evidence = observed_prefixes(trial, "fixed")
    trial.base = trial.run.record("fixed")
    protocol, common, enrollment = enroll(trial)
    assert set(enrollment["baselines"]) == {"parent"}
    assert enrollment["stage_selection"] == "declared_baselines"
    stage = ["search-stage", "--study", STUDY]
    first = cli(
        *stage, "--parent", trial.base, "--fast", "B", "--signal-evidence", evidence
    )
    second, first_card, child, evidence = paired_stage(
        root, trial, first, evidence, "stage-one"
    )
    assert second["completed_trials"] == 1 and second["prefix_episodes"] == 2
    assert second["selection_status"] == "baseline_qualified"
    assert second["remaining_episodes"] == 6
    # New deployment directory preserves every byte of the first trial.
    following = copy.copy(trial)
    following.run = copy.copy(trial.run)
    following.root = following.run.root = root / "next-deployment"
    following.base = second["parent"]["measurement"]
    for arm in ("fixed", "draft"):
        shutil.copytree(root / arm, following.root / arm)
    following.candidate = following.root / "draft/config.yaml"
    shutil.copyfile(child, following.root / "fixed/config.yaml")
    observed_prefixes(following, "fixed")
    third, second_card, grandchild, _ = paired_stage(
        root, following, second, evidence, "stage-two"
    )

    def conditions(path):
        recipe = yaml.safe_load(path.read_bytes())["recipes"][0]
        return {c["name"] for c in recipe["decisions"][0]["rules"]["conditions"]}

    assert conditions(grandchild) < conditions(child) < set(SIGNALS)
    assert third["best"]["config_sha256"] == evaluation.pin(grandchild)["sha256"]
    assert third["completed_trials"] == 2 and third["prefix_episodes"] == 4
    assert cli(*stage, "--decide")["status"] == "budget_exhausted"
    rolled = cli(
        *stage,
        "--from-stage",
        third["stage_sha256"],
        "--rollback",
        first["stage_sha256"],
    )
    assert rolled["parent"] == first["parent"] and rolled["best"] == third["best"]
    assert rolled["remaining_episodes"] == third["remaining_episodes"] == 0
    frozen = freeze(
        root,
        cli,
        enrollment,
        protocol,
        common,
        third["best"]["config_sha256"],
        [first_card, second_card],
    )
    assert frozen["methods"][METHOD]["dev_episodes"] == 12
    assert frozen["methods"][METHOD]["stage_history"]["stage_count"] == 4
    manifest = evaluation.ImproverEvalTest.write_holdout_matrix(root, frozen)
    report = cli("improver-eval", "--study", STUDY, "--manifest", manifest)
    acceptance = report["acceptance"][METHOD]
    assert (
        acceptance["status"] == acceptance["by_baseline"]["parent"]["status"] == "met"
    )
    assert (
        report["conclusion"] == "met"
        and report["conclusion_scope"] == "declared_baselines"
    )
    assert report["tried_candidates_per_method"][METHOD] == 2


def test_local_advance_can_seed_a_stage_without_displacing_the_qualified_best(
    trial, capsys
):
    root, cli = trial.root, trial.run.cli
    install_recipe(trial)
    evidence = observed_prefixes(trial, "fixed")
    trial.base = trial.run.record("fixed")
    protocol, common, enrollment = enroll(
        trial,
        slots=("stage-one",),
        baselines=[
            {"id": "parent", "source": {"kind": "initial_parent"}, "objective": "fast"}
        ],
        objectives={
            "fast": {
                "guards": [{"metric": "lost_passes"}],
                "improve_all": [
                    {"metric": "seconds", "scale": "relative", "min_improvement": 0.5}
                ],
            }
        },
    )
    stage = ["search-stage", "--study", STUDY]
    first = cli(
        *stage, "--parent", trial.base, "--fast", "B", "--signal-evidence", evidence
    )
    second, card, candidate, _ = paired_stage(root, trial, first, evidence, "stage-one")
    summary = cli("decision-summary", "--card", card)
    assert (
        summary["decision"] == "advance" and summary["baseline_acceptance"] == "not_met"
    )
    assert second["parent"]["config_sha256"] == evaluation.pin(candidate)["sha256"]
    assert second["best"] == first["best"]
    assert second["selection_status"] == "initial_parent_fallback"
    assert search_tree._reward(summary, trial.ledger.measure(trial.base)) == 0
    with pytest.raises(SystemExit):
        freeze(
            root,
            cli,
            enrollment,
            protocol,
            common,
            second["parent"]["config_sha256"],
            [card],
        )
    assert "freeze the best verified staged policy" in capsys.readouterr().err
    frozen = freeze(
        root, cli, enrollment, protocol, common, second["best"]["config_sha256"], [card]
    )
    assert frozen["methods"][METHOD]["stage_history"]["best"] == first["best"]
    assert (
        frozen["methods"][METHOD]["stage_history"]["selection_status"]
        == "initial_parent_fallback"
    )


def freeze(root, cli, enrollment, protocol, common, policy, cards):
    usage = root / "tree-usage.json"
    put(
        usage,
        {
            "schema": "recipe-lab-search-usage-v1",
            "method": METHOD,
            "enrollment": enrollment["enrollment"],
            "calls": [],
        },
    )
    choices = root / "staged-selections.json"
    put(
        choices,
        {
            "schema": "recipe-lab-search-selections-v2",
            "protocol_sha256": evaluation.pin(protocol)["sha256"],
            "holdout_repeats": 1,
            "methods": {
                METHOD: {
                    "policy_sha256": policy,
                    "trial_cards": [evaluation.pin(card) for card in cards],
                    "usage": evaluation.pin(usage),
                }
            },
        },
    )
    return cli("search-freeze", *common, "--selections", choices)


@pytest.mark.parametrize("initialized", [False, True])
def test_frozen_parent_without_a_trial(trial, initialized):
    root, cli = trial.root, trial.run.cli
    install_recipe(trial)
    config = root / "fixed/config.yaml"
    recipe = get(config)
    # No supported disjunct removal remains when OR already has two leaves.
    recipe["recipes"][0]["decisions"][0]["rules"]["conditions"] = recipe["recipes"][0][
        "decisions"
    ][0]["rules"]["conditions"][:2]
    put(config, recipe)
    evidence = observed_prefixes(trial, "fixed")
    trial.base = trial.run.record("fixed")
    protocol, common, enrollment = enroll(trial, episodes=4 if initialized else 3)
    stage = ["search-stage", "--study", STUDY]
    if initialized:
        cli(
            *stage, "--parent", trial.base, "--fast", "B", "--signal-evidence", evidence
        )
        assert cli(*stage, "--decide")["status"] == "no_eligible_candidate"
    else:
        idle = cli(*stage, "--decide")
        assert (
            idle["status"] == "budget_exhausted" and idle["minimum_trial_episodes"] == 4
        )
    parent = evaluation.pin(config)["sha256"]
    frozen = freeze(root, cli, enrollment, protocol, common, parent, [])
    result = frozen["methods"][METHOD]
    assert result["policy_sha256"] == parent and result["dev_episodes"] == 0
    assert result["stage_history"]["stage_count"] == int(initialized)
    manifest = evaluation.ImproverEvalTest.write_holdout_matrix(root, frozen)
    scored = cli("improver-eval", "--study", STUDY, "--manifest", manifest)
    assert "parent" in scored["acceptance"][METHOD]["by_baseline"]


def test_native_signature_cannot_substitute_other_stage_prefix_evidence(trial, capsys):
    root, cli = trial.root, trial.run.cli
    install_recipe(trial)
    evidence = observed_prefixes(trial, "fixed")
    trial.base = trial.run.record("fixed")
    enroll(trial)
    current = cli(
        "search-stage",
        "--study",
        STUDY,
        "--parent",
        trial.base,
        "--fast",
        "B",
        "--signal-evidence",
        evidence,
    )
    path, candidate, _ = build_card(root, trial, current, evidence, "stage-one")
    card = get(path)
    selected = card["allocator_receipt"]["selected"]
    other_measurement = trial.run.record(
        "fixed", "--hypothesis", "another prefix measurement"
    )
    other_packet = root / "other-signals.json"
    other_packet.write_bytes(evidence.read_bytes() + b"\n")
    for measurement, packet, error in (
        (other_measurement, evidence, "different stage prefixes"),
        (trial.base, other_packet, "different stage signal packet"),
    ):
        signature = root / "other-signature.json"
        put(
            signature,
            cli(
                "signature",
                "--base",
                trial.base,
                "--prefixes",
                measurement,
                "--candidate",
                candidate,
                "--space",
                root / card["space"],
                "--value",
                selected["proposal"]["value"],
                "--signal-evidence",
                packet,
                "--fast",
                "B",
            ),
        )
        other = root / "other-card.json"
        put(
            other,
            {
                **card,
                "signature": signature.name,
                "signal_evidence": packet.name,
                "signature_sha256": evaluation.pin(signature)["sha256"],
            },
        )
        with pytest.raises(SystemExit):
            cli("schedule", "--card", other)
        assert error in capsys.readouterr().err
    assert cli("schedule", "--card", path)["status"] == "run"


@pytest.mark.parametrize("scored", [False, True])
def test_requested_measurement_runs_against_the_exact_candidate_and_cases(
    trial, scored, capsys
):
    root, cli = trial.root, trial.run.cli
    install_recipe(trial)
    evidence = observed_prefixes(trial, "fixed")
    trial.base = trial.run.record("fixed")
    slots = ["first", "second", "repeat", "next"]
    enroll(trial, episodes=24, slots=slots)
    stage = ["search-stage", "--study", STUDY]
    current = cli(
        *stage, "--parent", trial.base, "--fast", "B", "--signal-evidence", evidence
    )
    count = 2 if scored else 1

    def initial_grade(slot):
        return slot["role"] == "baseline" if scored else slot["task"] != "guard"

    for name in slots[:count]:
        card, candidate, _ = build_card(root, trial, current, evidence, name)
        if name == "first":
            too_small = root / "undersized-card.json"
            put(too_small, {**get(card), "repeats": 2})
            with pytest.raises(SystemExit):
                cli("schedule", "--card", too_small)
            assert "at least 8 episodes" in capsys.readouterr().err
        result = run_card(trial, card, initial_grade)
        assert result["status"] == ("drop" if scored else "defer")
        if scored and name == "first":
            # The general tree still includes the fresh guard baseline's 12
            # requests. Only the enrolled stage fixes its exposure cohort.
            with pytest.raises(SystemExit):
                cli(
                    "tree",
                    "--parent",
                    trial.base,
                    "--fast",
                    "B",
                    "--signal-evidence",
                    evidence,
                    "--schedule-card",
                    card,
                )
            assert "24 of 36 scoped requests" in capsys.readouterr().err
    decision = cli(*stage, "--decide")["receipt"]
    assert decision["mode"] == "MEASURE" and decision["selected"] is None
    target = decision["measurement"]["target"]
    assert target["candidate_sha256"] == evaluation.pin(candidate)["sha256"]
    assert set(target["cases"]) == {"guard", "task"}
    repeat, same, _ = build_card(root, trial, current, evidence, slots[count])
    assert same.read_bytes() == candidate.read_bytes()
    changed_cohort = root / "changed-cohort.json"
    put(changed_cohort, {**get(repeat), "guard_task": "task", "target_task": "guard"})
    with pytest.raises(SystemExit):
        cli("schedule", "--card", changed_cohort)
    assert "trial stage differs" in capsys.readouterr().err
    result = (
        run_card(trial, repeat, initial_grade) if scored else run_card(trial, repeat)
    )
    assert result["status"] == ("drop" if scored else "advance")
    following = cli(*stage, "--decide")["receipt"]
    expected_modes = {"STOP"} if scored else {"EXPLORE", "EXPLOIT"}
    assert following["mode"] in expected_modes
