"""Exercise the public staged-search loop on deterministic graded development packets."""

import copy
import shutil

import pytest
import yaml
from recipe_lab.loop import Ledger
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


def enroll(trial):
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
            "budget": {"episodes": 12, "proposal_model_tokens": 16},
            "split_plans": splits,
        },
    )
    allocation = root / "staged-allocation.json"
    put(
        allocation,
        {
            "schema": "recipe-lab-search-allocation-v1",
            "study": STUDY,
            "protocol_sha256": evaluation.pin(protocol)["sha256"],
            "methods": {METHOD: ["stage-one", "stage-two"]},
        },
    )
    common = [
        "--protocol",
        protocol,
        "--candidate-trials-per-method",
        2,
        "--target-prefixes",
        trial.base,
    ]
    enrollment = trial.run.cli("search-enroll", *common, "--allocation", allocation)
    return protocol, common, enrollment


def paired_stage(root, trial, current, evidence, name):
    cli = trial.run.cli
    stage = ["search-stage", "--study", STUDY]
    decision = cli(*stage, "--decide")
    receipt = decision["receipt"]
    selected = receipt["selected"]
    assert selected["proposal"]["space"]["action"] == "remove_rule_branch"
    saved = root / f"{name}-decision.json"
    put(saved, decision)
    candidate = root / f"{name}-candidate.yaml"
    proposed = cli(
        "propose", "--base", trial.base, "--decision-receipt", saved, "--out", candidate
    )
    assert (
        proposed["config_sha256"]
        == selected["config_sha256"]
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
            "tree_node": {
                "family": selected["family"],
                "class_id": selected["class_id"],
                "tree_sha256": receipt["tree_sha256"],
                "config_sha256": selected["config_sha256"],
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
    schedule = ["schedule", "--card", card]
    step = cli(*schedule)
    assert cli(*stage, "--decide")["status"] == "resume_open_trial"
    while step["status"] == "run":
        slot = step["next"]
        attempt = trial.fresh_run(slot, seconds=12 if slot["role"] == "baseline" else 8)
        put(trial.attempt, attempt)
        step = cli(*schedule, "--attempt", trial.attempt)
    assert step["status"] == "advance" and step["spent_episodes"] == 4
    assert set(step["baseline_feedback"]) == {"parent"}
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
    stage = ["search-stage", "--study", STUDY]
    first = cli(
        *stage, "--parent", trial.base, "--fast", "B", "--signal-evidence", evidence
    )
    second, first_card, child, evidence = paired_stage(
        root, trial, first, evidence, "stage-one"
    )
    assert second["completed_trials"] == 1 and second["prefix_episodes"] == 2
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
                    "policy_sha256": third["best"]["config_sha256"],
                    "trial_cards": [
                        evaluation.pin(first_card),
                        evaluation.pin(second_card),
                    ],
                    "usage": evaluation.pin(usage),
                }
            },
        },
    )
    frozen = cli("search-freeze", *common, "--selections", choices)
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
