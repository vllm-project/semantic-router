"""Exercise the public staged-search loop on deterministic graded development packets."""

import copy
import json
import shutil

import pytest
import yaml
from recipe_lab.loop import Ledger
from recipe_lab.search import baselines, mode_control, search_tree, stages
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


def observed_prefixes(trial, arm, mask=None):
    """Emit the evaluator's per-request observations for this deployed OR rule."""
    root = trial.root / arm
    config = root / "config.yaml"
    decisions = yaml.safe_load(config.read_bytes())["recipes"][0]["decisions"]
    active = (
        {c["name"] for c in decisions[0]["rules"]["conditions"]}
        if mask is None
        else set()
    )
    seconds = (4 + 2 * len(active)) if mask is None else (12 if arm == "fixed" else 8)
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
            {**get(result), "model_requests": 12, "agent_seconds": seconds},
        )
        log = prefixes.receipts([1] * 12)
        native = []
        for index, reply in enumerate(log[1::2]):
            hit = SIGNALS[index % len(SIGNALS)]
            strong = hit in active if mask is None else mask[len(rows)] == "1"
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
            if mask is not None:
                rows[-1] = {
                    "request_id": rid,
                    "decision": decision,
                    "selected_model": model,
                    "duration_ms": 100,
                }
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
    folder = trial.ledger.path.parent / "search-enrollments" / STUDY
    put(
        folder / f"{METHOD}-usage.json",
        {
            "schema": "recipe-lab-search-usage-v1",
            "enrollment": enrollment["enrollment"],
            "method": METHOD,
            "calls": [],
        },
    )
    return protocol, common, enrollment


def build_card(root, trial, current, evidence, name):
    cli = trial.run.cli
    stage = ["search-stage", "--study", STUDY]
    decision = cli(*stage, "--decide")
    receipt = decision["receipt"]
    selected = receipt["selected"] or receipt["measurement"]["target"]
    candidate_sha = selected.get("config_sha256") or selected["candidate_sha256"]
    native = get(evidence).get("delivery_replay")
    if native is None:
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
    next_packet = observed_prefixes(
        trial,
        "draft",
        native["routes"][candidate_sha]["strong_mask"] if native else None,
    )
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
            str(selected["proposal"]["value"]),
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


def run_card(trial, card, grade=lambda slot: True, baselines=("parent",)):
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
    assert set(step["baseline_feedback"]) == set(baselines)
    return step


def paired_stage(root, trial, current, evidence, name, *, reuse=True):
    cli = trial.run.cli
    stage = ["search-stage", "--study", STUDY]
    card, candidate, next_packet = build_card(root, trial, current, evidence, name)
    step = run_card(trial, card)
    assert step["status"] == "advance"
    assert step["spent_episodes"] == (2 if reuse else 4)
    summary = cli("decision-summary", "--card", card)
    assert summary["cost"]["spent_episodes"] == step["spent_episodes"]
    assert summary["baseline_feedback"] == step["baseline_feedback"]
    assert summary["reused_parent"] == step["reused_parent"]
    if reuse:
        assert step["reused_parent"]["measurement"] == current["parent"]["measurement"]
        for stats in summary["by_task"].values():
            assert [a["role"] for a in stats["attempts"]] == ["candidate"]
            assert stats["parent_reference"]["strict"] is True
            assert stats["paired"]["baseline_passes"] == 1
    else:
        assert step["reused_parent"] is None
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


@pytest.mark.parametrize("reuse", [True, False])
def test_register_promote_resume_and_freeze(trial, reuse):
    root, cli = trial.root, trial.run.cli
    install_recipe(trial)
    evidence = observed_prefixes(trial, "fixed")
    trial.base = trial.run.record("fixed")
    options = {} if reuse else {"parent_evaluation": "fresh_paired"}
    budget = 8 if reuse else 12
    protocol, common, enrollment = enroll(trial, episodes=budget, **options)
    assert enrollment["parent_evaluation"] == (
        "reuse_verified" if reuse else "fresh_paired"
    )
    assert set(enrollment["baselines"]) == {"parent"}
    assert enrollment["stage_selection"] == "declared_baselines"
    stage = ["search-stage", "--study", STUDY]
    first = cli(
        *stage, "--parent", trial.base, "--fast", "B", "--signal-evidence", evidence
    )
    report = first["coverage"]
    assert report == cli(*stage, "--decide")["coverage"]
    assert report["changed_requests"] == report["observed_requests"] == 24
    assert report["affected_tasks"] == 2 and not report["partial"]
    assert report["exposure_seconds"] == 2.4
    assert report["behavior_classes"] == 4
    assert not report["uncovered_failures"]
    second, first_card, child, evidence = paired_stage(
        root, trial, first, evidence, "stage-one", reuse=reuse
    )
    assert second["completed_trials"] == 1 and second["prefix_episodes"] == 2
    assert second["selection_status"] == "baseline_qualified"
    assert second["remaining_episodes"] == budget // 2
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
        root, following, second, evidence, "stage-two", reuse=reuse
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
    assert rolled["coverage"] == report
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
    assert frozen["methods"][METHOD]["dev_episodes"] == budget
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


@pytest.mark.parametrize("scores_only", [False, True])
def test_prior_study_reuse_separates_exploration_and_scoring(
    trial, monkeypatch, scores_only
):
    root, cli = trial.root, trial.run.cli
    install_recipe(trial)
    evidence = observed_prefixes(trial, "fixed")
    trial.base = trial.run.record("fixed")
    options = {
        "parent_selection": "portfolio",
        "ranking": {"priorities": ["resolved", "seconds"]},
        "objectives": {
            "batch": {
                "guards": [{"metric": "resolved"}],
                "improve_all": [{"metric": "seconds"}],
            }
        },
        "baselines": [
            {"id": "parent", "source": {"kind": "initial_parent"}, "objective": "batch"}
        ],
    }
    enroll(trial, slots=("previous",), **options)
    stage = ["search-stage", "--study", STUDY]
    start = ["--parent", trial.base, "--fast", "B", "--signal-evidence", evidence]
    first = cli(*stage, *start)
    card, candidate, _ = build_card(root, trial, first, evidence, "previous")
    run_card(trial, card, lambda _: False)
    old = evaluation.pin(candidate)["sha256"]
    settings = {
        "prior_studies": [{"workspace": str(trial.ledger.path.parent), "study": STUDY}]
    }
    if scores_only:
        settings["prior_mode"] = "scores_only"
    monkeypatch.setitem(globals(), "STUDY", "next-study")
    _, _, enrolled = enroll(trial, slots=("current",), stability=settings, **options)
    assert len(enrolled["stability"]["history"]) == 1
    stage = ["search-stage", "--study", STUDY]
    cli(*stage, *start)
    choice = cli(*stage, "--decide")
    assert choice["mode"]["history"] == []
    assert (choice["receipt"]["selected"]["config_sha256"] == old) is scores_only
    assert ("F2=1.0 (untried classes)" in choice["mode"]["basis"]) is scores_only
    skipped = {x["reason"] for x in choice["receipt"]["excluded"]}
    assert ("previously_measured_behavior" in skipped) is not scores_only
    assert cli(*stage)["trial_episodes"] == 0


def test_portfolio_opens_a_sibling_and_resumes_the_preferred_child(trial, capsys):
    root, cli = trial.root, trial.run.cli
    install_recipe(trial)
    evidence = observed_prefixes(trial, "fixed")
    trial.base = trial.run.record("fixed")
    protocol, common, enrolled = enroll(
        trial,
        slots=("stage-one", "stage-two", "stage-three"),
        parent_selection="portfolio",
        ranking={"priorities": ["resolved", "seconds"]},
    )
    stage = ["search-stage", "--study", STUDY]
    args = ["--fast", "B", "--signal-evidence", evidence]
    other = trial.run.record("fixed", "--hypothesis", "new prefixes")
    with pytest.raises(SystemExit):
        cli(*stage, "--parent", other, *args)
    assert "starting measurement" in capsys.readouterr().err
    first = cli(*stage, "--parent", trial.base, *args)
    second, card, child, packet = paired_stage(
        root, trial, first, evidence, "stage-one"
    )
    info = second["parent_search"]
    assert info["comparisons"]["stage-one"]["relation"] == "better"
    assert info["main_stage_sha256"] == second["stage_sha256"]
    choice = cli(*stage, "--decide")
    assert choice["search_stage_sha256"] == first["stage_sha256"]
    assert choice["packet"] == stages._pinned(evidence)
    assert len(choice["receipt"]["parent_search"]["proposals"]) == 2
    assert (
        choice["receipt"]["selected"]["config_sha256"]
        != evaluation.pin(child)["sha256"]
    )

    def deploy(name, source, config):
        following = copy.copy(trial)
        following.run = copy.copy(trial.run)
        following.root = following.run.root = root / name
        following.base = source["parent"]["measurement"]
        for arm in ("fixed", "draft"):
            shutil.copytree(root / arm, following.root / arm)
        following.candidate = following.root / "draft/config.yaml"
        shutil.copyfile(config, following.root / "fixed/config.yaml")
        observed_prefixes(following, "fixed")
        return following

    sibling = deploy("sibling", first, root / "fixed/config.yaml")
    card2, _, packet2 = build_card(root, sibling, first, evidence, "stage-two")
    invalid = get(card2)
    invalid["allocator_receipt"]["parent_search"]["head_stage_sha256"] = first[
        "stage_sha256"
    ]
    stale = root / "stale.json"
    put(stale, invalid)
    with pytest.raises(SystemExit):
        cli("schedule", "--card", stale)
    assert "stale portfolio head" in capsys.readouterr().err
    run_card(sibling, card2)
    ready = cli(*stage, "--decide")
    assert ready["status"] == "prepare_parent"
    assert (
        ready["parent_search"]["prepare"]["source_stage_sha256"]
        == first["stage_sha256"]
    )
    third = cli(
        *stage,
        "--from-stage",
        second["stage_sha256"],
        "--promote",
        card2,
        "--parent",
        sibling.run.record("draft"),
        "--fast",
        "B",
        "--signal-evidence",
        packet2,
    )
    assert third["parent_search"]["branches"][first["stage_sha256"]]["trials"] == 2
    final = cli(*stage, "--decide")
    assert final["search_stage_sha256"] == second["stage_sha256"]
    assert final["receipt"]["parent_search"]["reason"] == "last_trial_frontier"
    deeper = deploy("descendant", second, child)
    card3, _, _ = build_card(root, deeper, second, packet, "stage-three")
    run_card(deeper, card3)
    done = cli(*stage, "--decide")
    assert done["status"] == "budget_exhausted"
    assert done["parent_search"]["prepare"] is None
    assert done["prefix_episodes"] == 4 and done["trial_episodes"] == 6
    frozen = freeze(
        root,
        cli,
        enrolled,
        protocol,
        common,
        done["best"]["config_sha256"],
        [card, card2, card3],
    )
    assert (
        frozen["methods"][METHOD]["stage_history"]["parent_search"]
        == done["parent_search"]
    )


def test_reuse_binds_verified_parent_and_charges_only_new_attempts(trial, capsys):
    root, cli = trial.root, trial.run.cli
    install_recipe(trial)
    evidence = observed_prefixes(trial, "fixed")
    trial.base = trial.run.record("fixed")
    with pytest.raises(SystemExit):
        enroll(trial, parent_evaluation="unknown")
    assert "parent_evaluation" in capsys.readouterr().err
    _, _, enrollment = enroll(trial, episodes=3, parent_evaluation="reuse_verified")
    stage = ["search-stage", "--study", STUDY]
    current = cli(
        *stage, "--parent", trial.base, "--fast", "B", "--signal-evidence", evidence
    )
    assert current["minimum_trial_episodes"] == 2
    card, _, _ = build_card(root, trial, current, evidence, "stage-one")
    bad = root / "duplicate-parent.json"
    put(bad, {**get(card), "repeats": 2})
    with pytest.raises(SystemExit):
        cli("schedule", "--card", bad)
    assert "fresh_paired" in capsys.readouterr().err
    parent = trial.ledger.measure(trial.base)
    with pytest.raises(ValueError, match="controls"):
        baselines.parent_reference(parent, {"task": "0" * 64})
    schedule = ["schedule", "--card", card]
    initial = cli(*schedule)
    assert initial["next"]["role"] == "candidate"
    assert initial["baseline_acceptance"] == "insufficient_evidence"
    assert (
        initial["reused_parent"]["config_sha256"] == enrollment["initial_parent_sha256"]
    )
    invalid = trial.fresh_run(initial["next"], status="grader_error", seconds=4)
    put(trial.attempt, invalid)
    step = cli(*schedule, "--attempt", trial.attempt)
    assert step["next"]["task"] == initial["next"]["task"]
    assert step["next"]["assignment_id"] != initial["next"]["assignment_id"]
    assert step["spent_episodes"] == step["invalid_attempts"] == 1
    assert step == cli(*schedule)
    step = run_card(trial, card)
    assert step["spent_episodes"] == 3 and step["invalid_attempts"] == 1
    assert cli(*stage)["remaining_episodes"] == 0
    state = get(trial.run.workspace / "schedules" / "stage-one" / "state.json")
    assert [a["role"] for a in state["attempts"]] == ["candidate"] * 3
    assert (
        cli("decision-summary", "--card", card)["baseline_feedback"]
        == step["baseline_feedback"]
    )


def set_parallelism(root, width):
    for arm in ("fixed", "draft"):
        for task in ("guard", "task"):
            path = root / arm / "dsh/runs" / task / arm / "main/protocol.json"
            put(path, {**get(path), "concurrency": width})


def test_parallel_assignment_resume_retry_and_accounting(trial, capsys):
    root, cli = trial.root, trial.run.cli
    install_recipe(trial)
    evidence = observed_prefixes(trial, "fixed")
    trial.base = trial.run.record("fixed")
    for bad in (0, True, -1, 1.5, "2"):
        with pytest.raises(SystemExit):
            enroll(trial, max_concurrency=bad)
        assert "positive integer" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        enroll(trial, parent_evaluation="fresh_paired", max_concurrency=2)
    assert "reuse_verified" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        enroll(trial, max_concurrency=2)
    assert "frozen development controls" in capsys.readouterr().err

    set_parallelism(root, 2)
    trial.base = trial.run.record("fixed")
    protocol, common, enrollment = enroll(trial, episodes=3, max_concurrency=2)
    stage = ["search-stage", "--study", STUDY]
    current = cli(
        *stage, "--parent", trial.base, "--fast", "B", "--signal-evidence", evidence
    )
    assert current["max_concurrency"] == enrollment["max_concurrency"] == 2
    card, _, _ = build_card(root, trial, current, evidence, "stage-one")
    schedule = ["schedule", "--card", card]
    initial = cli(*schedule)
    assert "next" not in initial and initial["reserved_episodes"] == 2
    first, second = initial["assignments"]
    assert first["role"] == second["role"] == "candidate"
    assert first["task"] != second["task"]
    assert cli(*schedule) == initial

    def submit(slot, **kwargs):
        put(trial.attempt, trial.fresh_run(slot, **kwargs))
        return cli(*schedule, "--attempt", trial.attempt)

    step = submit(second, status="grader_error", seconds=4, fresh_replay_ids=True)
    assert step == cli(*schedule, "--attempt", trial.attempt) == cli(*schedule)
    outstanding, retry = step["assignments"]
    assert outstanding == first and retry["task"] == second["task"]
    assert retry["assignment_id"] != second["assignment_id"]
    assert step["spent_episodes"] + step["reserved_episodes"] == 3
    with pytest.raises(SystemExit):
        submit(dict(retry, assignment_id="1" * 64), strict=True, fresh_replay_ids=True)
    assert "scheduled slot" in capsys.readouterr().err
    assert cli(*schedule) == step
    step = submit(retry, strict=True, fresh_replay_ids=True)
    assert step["assignments"] == [first]
    step = submit(first, strict=True, fresh_replay_ids=True)
    assert step["status"] == "advance" and not step["assignments"]
    assert step["spent_episodes"] == 3 and step["invalid_attempts"] == 1
    assert cli(*stage)["remaining_episodes"] == 0
    frozen = freeze(
        root, cli, enrollment, protocol, common, first["config_sha256"], [card]
    )
    manifest = evaluation.ImproverEvalTest.write_holdout_matrix(root, frozen)
    source = root / second["assignment_id"] / second["task"] / "requests.jsonl"
    log = root / "usage-0.jsonl"
    native, end, scores = (
        root / name for name in ("native-0.json", "end-0.json", "scores.json")
    )
    for copied in (True, False):
        if copied:
            log.write_bytes(source.read_bytes())
        else:
            row = json.loads(source.read_bytes().splitlines()[0])
            put(log, {**row, "request_id": "different-request"})
        put(native, {**get(native), "usage_receipts": {"native": evaluation.pin(log)}})
        put(end, {**get(end), "native_run": evaluation.pin(native)})
        rows = get(scores)
        rows[0]["outcome"] = evaluation.pin(end)
        put(scores, rows)
        put(
            manifest,
            {**get(manifest), "scores_sha256": evaluation.pin(scores)["sha256"]},
        )
        with pytest.raises(SystemExit):
            cli("improver-eval", "--study", STUDY, "--manifest", manifest)
        assert "holdout requests reused" in capsys.readouterr().err
    assert (
        cli("decision-summary", "--card", card)["baseline_feedback"]
        == step["baseline_feedback"]
    )


@pytest.mark.parametrize("portfolio", [False, True])
@pytest.mark.parametrize(
    "local_repeat,fail",
    [(False, None), (True, None), (False, "guard"), (False, "task")],
)
def test_confirmation_replays_original_edit_after_promotion(
    trial, portfolio, local_repeat, fail, monkeypatch
):
    root, cli = trial.root, trial.run.cli
    install_recipe(trial)
    evidence = observed_prefixes(trial, "fixed")
    trial.base = trial.run.record("fixed")
    gain = (
        sum(c["seconds"] for c in trial.ledger.measure(trial.base)["cases"].values())
        - 20
    )
    protocol, common, enrolled = enroll(
        trial,
        stability={"confirmation_trials": 1},
        ranking={"priorities": ["seconds"]},
        protected_tasks=[fail] if fail else [],
        **({"parent_selection": "portfolio"} if portfolio else {}),
        baselines=[
            {"id": "parent", "source": {"kind": "initial_parent"}, "objective": "time"}
        ],
        objectives={
            "time": {
                "guards": [{"metric": "resolved"}],
                "improve_all": [{"metric": "seconds", "min_improvement": gain}],
            }
        },
    )
    stage = ["search-stage", "--study", STUDY]
    first = cli(
        *stage, "--parent", trial.base, "--fast", "B", "--signal-evidence", evidence
    )
    if portfolio:
        card, child, _ = build_card(root, trial, first, evidence, "stage-one")
        run_card(trial, card)
        promoted = cli(*stage)
        assert promoted["parent_search"]["prepare"] is None
        assert promoted["parent_search"]["confirmation"] == "stage-one"
        assert promoted["parent"] == first["parent"]
    else:
        promoted, card, child, _ = paired_stage(
            root, trial, first, evidence, "stage-one"
        )
    assert promoted["stability"]["no_qualifier"]
    if local_repeat:
        # Supply two local losses without spending the reserved final slot.
        def history(tree):
            return [
                {
                    "study": name,
                    "candidate_sha256": name * 64,
                    "class_id": "other",
                    "parent": tree["root"]["record_id"],
                    "cases": ["guard", "task"],
                    "decision": "drop",
                    "reward": -1,
                    "mode": "EXPLORE",
                }
                for name in ("a", "b")
            ]

        monkeypatch.setattr(mode_control, "previous_from_tree", history)
    repeat = cli(*stage, "--decide")
    assert repeat["receipt"]["measurement"]["confirmation_of"] == "stage-one"
    if local_repeat:
        assert repeat["receipt"]["measurement"]["deferred_repeat"] == "b"
    if portfolio:
        assert (
            repeat["receipt"]["parent_search"]["reason"] == "confirm_sensitive_result"
        )
    assert repeat["search_stage_sha256"] == first["stage_sha256"]
    second, copy_path, _ = build_card(root, trial, first, evidence, "stage-two")
    assert copy_path.read_bytes() == child.read_bytes()
    result = run_card(trial, second, lambda slot: slot["task"] != fail)
    status = cli(*stage)
    key = evaluation.pin(child)["sha256"]
    if fail:
        assert result["status"] == "drop"
        assert status["best"] == first["best"]
        with pytest.raises(SystemExit):
            freeze(root, cli, enrolled, protocol, common, key, [card, second])
        freeze(
            root,
            cli,
            enrolled,
            protocol,
            common,
            first["parent"]["config_sha256"],
            [card, second],
        )
        return
    assert status["stability"]["policies"][key]["observations"] == 2
    assert status["remaining_trials"] == 0 and status["trial_episodes"] == 4
    assert status["parent"] == promoted["parent"]
    frozen = freeze(root, cli, enrolled, protocol, common, key, [card, second])
    assert (
        frozen["methods"][METHOD]["stage_history"]["stability"] == status["stability"]
    )


def test_ranked_stage_uses_the_enrolled_priorities_through_promotion_and_freeze(trial):
    root, cli = trial.root, trial.run.cli
    install_recipe(trial)
    evidence = observed_prefixes(trial, "fixed")
    trial.base = trial.run.record("fixed")
    order = {"priorities": ["penalized_seconds", "resolved"]}
    protocol, common, enrolled = enroll(
        trial,
        slots=("stage-one",),
        ranking=order,
        baselines=[
            {
                "id": "parent",
                "source": {"kind": "initial_parent"},
                "objective": "delivery",
            }
        ],
        objectives={
            "delivery": {
                "guards": [{"metric": "resolved"}],
                "improve_all": [{"metric": "seconds"}, {"metric": "penalized_seconds"}],
            }
        },
    )
    stage = ["search-stage", "--study", STUDY]
    first = cli(
        *stage, "--parent", trial.base, "--fast", "B", "--signal-evidence", evidence
    )
    assert first["ranking"] == enrolled["ranking"]
    promoted, card, child, _ = paired_stage(root, trial, first, evidence, "stage-one")
    # Valid attempts use the recorded agent duration, not the driver's wall clock.
    assert promoted["best"]["rank"] == [-20, 2]
    result = cli("decision-summary", "--card", card)
    assert result["ranking"] == first["ranking"]
    baseline = sum(
        c["seconds"] for c in trial.ledger.measure(trial.base)["cases"].values()
    )
    assert result["objective_reward"] == pytest.approx(1 - 20 / baseline)
    assert search_tree._reward(result, {}) == result["objective_reward"]
    frozen = freeze(
        root, cli, enrolled, protocol, common, evaluation.pin(child)["sha256"], [card]
    )
    assert frozen["ranking"] == first["ranking"]
    assert frozen["methods"][METHOD]["stage_history"]["best"] == promoted["best"]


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
    assert (
        first["initial_assessment"]["baseline_feedback"]["parent"]["reason"]
        == "same_policy"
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


@pytest.mark.parametrize("require_intervention", [False, True])
def test_portfolio_local_step_opens_branch_without_qualifying(
    trial, require_intervention
):
    root, cli = trial.root, trial.run.cli
    install_recipe(trial)
    evidence = observed_prefixes(trial, "fixed")
    trial.base = trial.run.record("fixed")
    control = external_baseline(trial, "reference", 11, 1)
    _, _, enrolled = enroll(
        trial,
        parent_selection="portfolio",
        ranking={"priorities": ["resolved", "seconds"]},
        promotion={
            "guards": [{"metric": "resolved"}],
            "inherit_guards_from": ["origin"],
            "cost_guards": [{"metric": "seconds"}],
            "frontier": ["resolved", "seconds"],
            "require_stable": True,
            "require_intervention": require_intervention,
        },
        baselines=[
            {
                "id": "origin",
                "source": {"kind": "initial_parent"},
                "objective": "speed",
            },
            {**control, "objective": "speed"},
        ],
        objectives={
            "speed": {
                "guards": [{"metric": "seconds"}],
                "improve_all": [{"metric": "seconds"}],
            }
        },
    )
    stage = ["search-stage", "--study", STUDY]
    first = cli(
        *stage, "--parent", trial.base, "--fast", "B", "--signal-evidence", evidence
    )
    card, _, packet = build_card(root, trial, first, evidence, "stage-one")
    result = run_card(trial, card, baselines=enrolled["baselines"])
    if require_intervention:
        # Dispatch IDs alone do not establish which decision won on the child.
        assert result["status"] == "revise" and result["objective_reward"] == 0
        check = cli(*stage)["parent_search"]
        assert check["comparisons"]["stage-one"]["intervention"] == "unknown"
        assert check["prepare"] is None
        assert check["measured_frontier"]["expansion_members"] == [
            enrolled["initial_parent_sha256"]
        ]
        return
    assert result["status"] == "advance" and result["objective_reward"] == 0
    assert result["baseline_acceptance"] == "not_met"
    assert not result["baseline_feedback"]["reference"]["guards"][0]["passed"]
    summary = cli("decision-summary", "--card", card)
    assert summary["local_feedback"] == result["local_feedback"]
    assert summary["local_feedback"]["immediate_parent"]["guard_status"] == "met"
    ready = cli(*stage, "--decide")
    assert ready["status"] == "prepare_parent"
    assert ready["best"]["rank"] is None
    second = cli(
        *stage,
        "--from-stage",
        first["stage_sha256"],
        "--promote",
        card,
        "--parent",
        trial.run.record("draft"),
        "--fast",
        "B",
        "--signal-evidence",
        packet,
    )
    assert len(second["parent_search"]["branches"]) == 2
    assert second["best"] == first["best"]


def external_baseline(trial, name, priority, seconds):
    root = trial.root / name
    shutil.copytree(trial.root / "fixed", root)
    config = root / "config.yaml"
    doc = get(config)
    if priority is not None:
        doc["recipes"][0]["decisions"][0]["priority"] = priority
        put(config, doc)
    for binding in (root / "dsh/bindings").glob("*/fixed.json"):
        put(
            binding, {**get(binding), "source_sha256": evaluation.pin(config)["sha256"]}
        )
    for path in (root / "dsh/runs").glob("*/fixed/main/result.json"):
        put(path, {**get(path), "agent_seconds": seconds})
    measured = trial.run.cli(
        "record",
        "--run",
        root,
        "--arm",
        "fixed",
        "--config",
        config,
        "--public-model",
        "public",
        "--strong",
        "A",
        "--hypothesis",
        name,
    )
    return {
        "id": name,
        "source": {"kind": "frozen_recipe", "measurement": measured["record_id"]},
        "objective": "preserve_guards_improve_delivery_or_time",
    }


@pytest.mark.parametrize(
    "seed_seconds, winner",
    [(6, "initial_parent"), (10, "initial_parent"), (12, "trial")],
)
def test_measured_start_competes_with_advancing_trial_and_can_freeze(
    trial, seed_seconds, winner
):
    root, cli = trial.root, trial.run.cli
    install_recipe(trial)
    evidence = observed_prefixes(trial, "fixed")
    for path in (root / "fixed/dsh/runs").glob("*/fixed/main/result.json"):
        put(path, {**get(path), "agent_seconds": seed_seconds})
    trial.base = trial.run.record("fixed")
    refs = [
        external_baseline(trial, "original", 11, 20),
        external_baseline(trial, "deployed", 12, 30),
    ]
    protocol, common, enrollment = enroll(trial, slots=("stage-one",), baselines=refs)
    stage = ["search-stage", "--study", STUDY]
    before = cli(*stage)
    assert before["best"]["origin"] == "initial_parent"
    assert before["best"]["rank"] == [2, -2 * seed_seconds]
    assert before["initial_assessment"]["baseline_acceptance"] == "met"
    assert all(
        r["paired_cells"] == 2
        for r in before["initial_assessment"]["baseline_feedback"].values()
    )
    opened = cli(
        *stage, "--parent", trial.base, "--fast", "B", "--signal-evidence", evidence
    )
    card, child, packet = build_card(root, trial, opened, evidence, "stage-one")
    # The freshly paired parent loses the target, so even a slower child
    # advances locally. Frozen external baselines and the incumbent remain distinct.
    run = run_card(
        trial,
        card,
        lambda s: s["task"] != "task" or s["role"] == "candidate",
        baselines=["original", "deployed"],
    )
    assert run["status"] == "advance" and run["baseline_acceptance"] == "met"
    best = cli(*stage)["best"]
    assert best["origin"] == winner
    assert best["config_sha256"] == (
        evaluation.pin(child)["sha256"]
        if winner == "trial"
        else before["best"]["config_sha256"]
    )
    promoted = cli(
        *stage,
        "--from-stage",
        opened["stage_sha256"],
        "--promote",
        card,
        "--parent",
        trial.run.record("draft"),
        "--fast",
        "B",
        "--signal-evidence",
        packet,
    )
    assert promoted["best"]["config_sha256"] == best["config_sha256"]
    frozen = freeze(
        root, cli, enrollment, protocol, common, best["config_sha256"], [card]
    )
    result = frozen["methods"][METHOD]["stage_history"]
    assert result["selection_status"] == "baseline_qualified"
    assert result["best"]["origin"] == winner
    assert result["initial_assessment"] == before["initial_assessment"]


@pytest.mark.parametrize("guard_passes", [True, False])
def test_starting_rank_uses_the_trial_task_subset_and_does_not_invent_repeats(
    trial, guard_passes
):
    install_recipe(trial)
    observed_prefixes(trial, "fixed")
    if not guard_passes:
        guard = trial.root / "fixed/dsh/runs/guard/fixed/main"
        grade = {"correct": False, "criteria": {"delivered": {"passed": False}}}
        put(guard / "grade/score.json", grade)
        put(guard / "result.json", {**get(guard / "result.json"), "grade": grade})
    trial.base = trial.run.record("fixed")
    _, _, enrollment = enroll(
        trial, baselines=[external_baseline(trial, "original", 11, 30)]
    )
    full = enrollment["initial_assessment"]
    controls = {"guard": full["controls_sha256"]["guard"]}
    trial_record = {"child": {"rank": [1, -20], "candidate_sha256": "a" * 64}}

    def compare(repeats):
        paired = baselines.initial_assessment(
            trial.ledger,
            enrollment,
            full["task_measurements"],
            controls,
            repeats,
        )
        return stages._selection(
            enrollment, {}, trial_record, {"initial_assessment": paired}
        )

    best, evidence = compare(1)
    assert list(evidence["initial_assessment"]["task_measurements"]) == ["guard"]
    if guard_passes:
        assert best["rank"] == [1, -12]
    else:
        # The full cohort improved on the target, but the guard has no joint success time.
        assert best["rank"] == full["rank"]
        assert (
            evidence["incumbent_comparison"] == "insufficient_starting_cohort_evidence"
        )
    best, evidence = compare(2)
    assert best["origin"] == "initial_parent" and best["rank"] == full["rank"]
    assert (
        evidence["initial_assessment"]["baseline_acceptance"] == "insufficient_evidence"
    )
    assert evidence["incumbent_comparison"] == "unpaired_starting_repeats"
    assert evidence["incumbent_assessment"] == full


def test_rewrapped_episodes_cannot_qualify_start_and_legacy_enrollment_is_unchanged(
    trial,
    capsys,
):
    install_recipe(trial)
    observed_prefixes(trial, "fixed")
    trial.base = trial.run.record("fixed")
    protocol, common, enrollment = enroll(
        trial, baselines=[external_baseline(trial, "rewrapped", 11, 12)]
    )
    result = enrollment["initial_assessment"]
    assert (
        result["rank"] is None
        and result["baseline_acceptance"] == "insufficient_evidence"
    )
    assert (
        "share a physical episode" in result["baseline_feedback"]["rewrapped"]["reason"]
    )
    # A study enrolled under trial-only selection must keep its old freeze bytes.
    path = trial.run.workspace / "search-enrollments" / STUDY / "enrollment.json"
    forged = copy.deepcopy(enrollment)
    forged["initial_assessment"]["rank"] = [2, -1]
    put(path, forged)
    with pytest.raises(SystemExit):
        freeze(
            trial.root,
            trial.run.cli,
            forged,
            protocol,
            common,
            forged["initial_parent_sha256"],
            [],
        )
    assert "starting policy assessment changed" in capsys.readouterr().err
    enrollment.pop("initial_assessment")
    put(path, enrollment)
    assert (
        trial.run.cli(
            "search-enroll",
            *common,
            "--allocation",
            trial.root / "staged-allocation.json",
        )
        == enrollment
    )
    current = trial.run.cli("search-stage", "--study", STUDY)
    assert current["selection_status"] == "initial_parent_fallback"
    assert "origin" not in current["best"] and "initial_assessment" not in current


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
    # A rule-less fallback has no editable label or disjunct. A two-leaf
    # OR now has editable labels even with an implicit static algorithm.
    recipe["recipes"][0]["decisions"] = recipe["recipes"][0]["decisions"][1:]
    put(config, recipe)
    evidence = observed_prefixes(trial, "fixed", mask="0" * 24)
    trial.base = trial.run.record("fixed")
    protocol, common, enrollment = enroll(trial, episodes=2 if initialized else 1)
    stage = ["search-stage", "--study", STUDY]
    if initialized:
        cli(
            *stage, "--parent", trial.base, "--fast", "B", "--signal-evidence", evidence
        )
        assert cli(*stage, "--decide")["status"] == "no_eligible_candidate"
    else:
        idle = cli(*stage, "--decide")
        assert (
            idle["status"] == "budget_exhausted" and idle["minimum_trial_episodes"] == 2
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
    enroll(trial, episodes=24, slots=slots, parent_evaluation="fresh_paired")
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


def test_new_delivery_coverage_can_precede_confirmation_on_a_complete_cohort(trial):
    root, cli = trial.root, trial.run.cli
    install_recipe(trial)
    evidence = observed_prefixes(trial, "fixed")
    trial.base = trial.run.record("fixed")
    slots = ["first", "second", "third", "confirm"]
    enroll(
        trial,
        slots=slots,
        episodes=8,
        baselines=[
            {"id": "parent", "source": {"kind": "initial_parent"}, "objective": "batch"}
        ],
        objectives={
            "batch": {
                "guards": [{"metric": "resolved"}],
                "improve_all": [{"metric": "seconds"}],
            }
        },
    )
    stage = ["search-stage", "--study", STUDY]
    current = cli(
        *stage, "--parent", trial.base, "--fast", "B", "--signal-evidence", evidence
    )
    tried = set()
    for name in slots[:3]:
        decision = cli(*stage, "--decide")
        winner = decision["receipt"]["selected"]
        assert decision["mode"]["mode"] == "EXPLORE"
        assert winner["config_sha256"] not in tried
        tried.add(winner["config_sha256"])
        if name == "third":
            gain = decision["mode"]["untried_coverage"]
            assert gain["class_id"] == winner["class_id"]
            assert gain["new_tasks"] == gain["overlap_requests"] == 0
            assert gain["new_requests"] == 6
        card, _, _ = build_card(root, trial, current, evidence, name)
        step = run_card(trial, card, lambda s: False)
        assert step["status"] == "drop" and step["spent_episodes"] == 2
    # The longer streak still requests a confirmation and keeps the budget fixed.
    resume = cli(*stage, "--decide")
    assert resume["mode"]["mode"] == "MEASURE"
    assert resume["receipt"]["measurement"]["target"]["candidate_sha256"] in tried
    assert cli(*stage)["remaining_episodes"] == 2


@pytest.mark.parametrize("protect", [False, True])
def test_development_cohort_can_trade_a_pass_unless_explicitly_protected(
    trial, protect
):
    root, cli = trial.root, trial.run.cli
    install_recipe(trial)
    evidence = observed_prefixes(trial, "fixed")
    trial.base = trial.run.record("fixed")
    protocol, common, enrollment = enroll(
        trial,
        slots=("cohort",),
        parent_evaluation="fresh_paired",
        baselines=[
            {
                "id": "original",
                "source": {"kind": "initial_parent"},
                "objective": "batch",
            }
        ],
        objectives={
            "batch": {
                "guards": [{"metric": "resolved"}],
                "improve_all": [{"metric": "seconds"}],
            }
        },
        protected_tasks=["guard"] if protect else [],
    )
    stage = ["search-stage", "--study", STUDY]
    current = cli(
        *stage, "--parent", trial.base, "--fast", "B", "--signal-evidence", evidence
    )
    card, child, _ = build_card(root, trial, current, evidence, "cohort")
    step = run_card(
        trial,
        card,
        lambda s: (s["task"] == "guard") == (s["role"] == "baseline"),
        baselines=["original"],
    )
    result = cli("decision-summary", "--card", card)
    best = cli(*stage)["best"]
    if protect:
        assert step["status"] == "drop" and step["spent_episodes"] == 2
        assert result["explanation_class"] == "guard_regression"
        assert best == current["best"]
        return
    assert step["spent_episodes"] == 4
    assert step["status"] == result["decision"] == "advance"
    assert step["baseline_acceptance"] == "met"
    assert search_tree._reward(result, {}) == step["objective_reward"] > 0
    assert best["config_sha256"] == evaluation.pin(child)["sha256"]
    frozen = freeze(
        root, cli, enrollment, protocol, common, best["config_sha256"], [card]
    )
    assert frozen["methods"][METHOD]["policy_sha256"] == best["config_sha256"]


def test_delivery_receipt_survives_schedule_feedback_and_freeze(trial, monkeypatch):
    import json

    from recipe_lab.search import delivery_replay

    root, cli = trial.root, trial.run.cli
    install_recipe(trial)
    config = root / "fixed/config.yaml"
    signals = observed_prefixes(trial, "fixed", "0011" * 6)
    put(signals, {**get(signals), "split": "dev"})
    trial.base = trial.run.record("fixed")
    requests = root / "prefixes.jsonl"
    rows = get(signals)["requests"]
    with requests.open("w", encoding="utf-8") as stream:
        for index, row in enumerate(rows):
            stream.write(
                json.dumps(
                    {
                        "session": str(index // 12),
                        "sequence": index % 12 + 1,
                        "split": "dev",
                        "request_id": row["request_id"],
                        "request": {
                            "model": "public",
                            "messages": [{"role": "user", "content": "inspect"}],
                        },
                    }
                )
                + "\n"
            )

    put(
        signals, {**get(signals), "prefixes_sha256": evaluation.pin(requests)["sha256"]}
    )

    def probe(doc, public, binary, cases, expected):
        assert len(cases) == 2
        if doc == get(config):
            return {row["request_id"]: row for row in rows}
        return {key: {"decision": "fast", "selected_model": "B"} for key in expected}

    monkeypatch.setattr(delivery_replay, "_probe", probe)
    packet = delivery_replay.replay(
        config, signals, requests, config, "public", "A", "B"
    )
    evidence = root / "delivery-packet.json"
    put(evidence, packet)
    protocol, common, enrollment = enroll(trial)
    stage = ["search-stage", "--study", STUDY]
    current = cli(
        *stage, "--parent", trial.base, "--fast", "B", "--signal-evidence", evidence
    )
    card, child, _ = build_card(root, trial, current, evidence, "stage-one")
    signature = get(root / get(card)["signature"])
    assert (
        signature["native_replay"]["candidate_sha256"]
        == evaluation.pin(child)["sha256"]
    )
    assert signature["total"]["observed"] == 24
    assert signature["total"]["changed"] > 0 and not signature["total"]["unknown"]
    assert run_card(trial, card)["status"] == "advance"
    assert cli("decision-summary", "--card", card)["objective_reward"] > 0
    # The closed card must be readable when the next allocation rebuilds the tree.
    assert cli(*stage, "--decide")["receipt"]
    frozen = freeze(
        root, cli, enrollment, protocol, common, evaluation.pin(child)["sha256"], [card]
    )
    manifest = evaluation.ImproverEvalTest.write_holdout_matrix(root, frozen)
    assert (
        cli("improver-eval", "--study", STUDY, "--manifest", manifest)["conclusion"]
        == "met"
    )


@pytest.mark.parametrize("pinned", [True, False])
def test_measured_control_and_timing_noise_do_not_create_a_winner(trial, pinned):
    root, cli = trial.root, trial.run.cli
    install_recipe(trial)
    evidence = observed_prefixes(trial, "fixed")
    trial.base = trial.run.record("fixed")
    options = (
        {"baselines": [external_baseline(trial, "control", None, 3)]} if pinned else {}
    )
    protocol, common, enrolled = enroll(
        trial, ranking={"priorities": ["resolved", "seconds"]}, **options
    )
    stage = ["search-stage", "--study", STUDY]
    first = cli(
        *stage, "--parent", trial.base, "--fast", "B", "--signal-evidence", evidence
    )
    card, child, _ = build_card(root, trial, first, evidence, "stage-one")
    if not pinned:
        put(card, {**get(card), "mde_seconds": 10})
    result = run_card(trial, card, baselines=["control" if pinned else "parent"])
    summary = cli("decision-summary", "--card", card)
    if pinned:
        assert result["baseline_acceptance"] == "not_met"
    else:
        assert result["status"] == "revise"
        assert summary["within_noise"]
        assert search_tree._reward(summary, {}) is None
        follow = cli(*stage, "--decide")["receipt"]
        assert (
            not follow["selected"]
            or follow["selected"]["config_sha256"] != evaluation.pin(child)["sha256"]
        )
    assert cli(*stage)["best"] == first["best"]
    freeze(
        root, cli, enrolled, protocol, common, first["parent"]["config_sha256"], [card]
    )
