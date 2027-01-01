"""Three independent searches over synthetic graded episodes, through the public CLI."""

import contextlib
import io
import json
import shutil
import unittest
from pathlib import Path

from recipe_lab.core.loop_evidence import digest
from recipe_lab.core.loop_evidence import target as target_recipe
from recipe_lab.eval import improver_eval
from recipe_lab.eval.improver_eval import METHODS
from recipe_lab.evidence.schedule import canonical, episode_ids
from recipe_lab.search import search_accounting, search_protocol
from tests import test_loop as fixtures
from tests import test_schedule as scheduling
from tests import test_signature as prefixes


def pin(path):
    return {"file": path.name, "sha256": digest(path.read_bytes())}


class ImproverEvalTest(unittest.TestCase):
    def setUp(self):
        trial = self.trial = scheduling.ScheduleTest()
        trial.setUp()
        self.addCleanup(trial.doCleanups)
        run = trial.run
        root = trial.root
        self.cli = run.cli
        source = root / "target"
        shutil.copytree(root / "fixed", source)
        folder = source / "dsh/runs/task/fixed/main"
        (folder / "requests.jsonl").write_bytes(
            prefixes.encode_rows(prefixes.receipts([4, 8, 9]))
        )
        fixtures.put(
            folder / "result.json",
            dict(fixtures.get(folder / "result.json"), model_requests=3),
        )
        target = self.cli(
            "record",
            "--run",
            source,
            "--arm",
            "fixed",
            "--config",
            source / "config.yaml",
            "--public-model",
            "public",
            "--strong",
            "A",
            "--hypothesis",
            "assess two target windows",
        )["record_id"]
        space = root / "three-windows.json"
        fixtures.put(space, dict(fixtures.get(trial.space), allowed_upper=[3, 4, 8]))
        seed = next(
            s
            for s in range(100)
            if digest(canonical([s, 8]).encode()) < digest(canonical([s, 4]).encode())
        )
        splits = {}
        for split, ids in (("dev", ["a" * 64, "f" * 64]), ("holdout", ["9" * 64])):
            path = root / (split + ".json")
            fixtures.put(
                path,
                {
                    "schema": "recipe-lab-search-split-v1",
                    "methods": METHODS,
                    "study": "three",
                    "split": split,
                    "instruction_sha256": ids,
                },
            )
            splits[split] = pin(path)
        protocol = root / "search.json"
        fixtures.put(
            protocol,
            {
                "schema": "recipe-lab-search-preflight-v1",
                "study": "three",
                "based_on": trial.base,
                "prefixes": trial.base,
                "space": space.name,
                "space_sha256": pin(space)["sha256"],
                "seed": seed,
                "budget": {"episodes": 4, "proposal_model_tokens": 16},
                "split_plans": splits,
            },
        )
        common = [
            "--protocol",
            protocol,
            "--candidate-trials-per-method",
            "1",
            "--target-prefixes",
            target,
        ]
        allocation = root / "allocation.json"
        fixtures.put(
            allocation,
            {
                "schema": "recipe-lab-search-allocation-v1",
                "study": "three",
                "protocol_sha256": pin(protocol)["sha256"],
                "methods": {m: [m] for m in METHODS},
            },
        )
        self.enrollment = self.cli(
            "search-enroll", *common, "--allocation", allocation
        )["enrollment"]
        arms = {}
        for method in METHODS:
            trial.card = root / (method + "-trial.json")
            fixtures.put(trial.card, dict(trial.protocol, study=method))
            step = trial.poll()
            while step["status"] == "run":
                step = trial.poll(trial.fresh_run(step["next"]))
            self.assertEqual(step["status"], "advance")
            usage = root / (method + "-tokens.json")
            calls = []
            if method != "random":
                receipt = root / (method + "-call.json")
                fixtures.put(
                    receipt,
                    {
                        "schema": "recipe-lab-proposal-call-v1",
                        "method": method,
                        "trial_study": method,
                        "enrollment": self.enrollment,
                        "response": {
                            "id": "call-" + method,
                            "usage": {
                                "prompt_tokens": 10,
                                "completion_tokens": 2,
                                "total_tokens": 12,
                            },
                        },
                    },
                )
                calls.append(pin(receipt))
            fixtures.put(
                usage,
                {
                    "schema": "recipe-lab-search-usage-v1",
                    "enrollment": self.enrollment,
                    "method": method,
                    "calls": calls,
                },
            )
            policy = (
                trial.report["base_config_sha256"]
                if method == "random"
                else pin(trial.candidate)["sha256"]
            )
            arms[method] = {
                "policy_sha256": policy,
                "trial_cards": [pin(trial.card)],
                "usage": pin(usage),
            }
        direct = root / "direct"
        shutil.copytree(root / "fixed", direct)
        doc = fixtures.get(direct / "config.yaml")
        recipe = target_recipe(doc, "public")
        recipe.pop("signals", None)
        recipe["decisions"] = [
            {
                "name": "strong",
                "priority": 0,
                "algorithm": {"type": "static"},
                "modelRefs": [{"model": "A"}],
            }
        ]
        fixtures.put(direct / "config.yaml", doc)
        direct_sha = digest((direct / "config.yaml").read_bytes())
        for binding in (direct / "dsh/bindings").glob("*/fixed.json"):
            fixtures.put(binding, dict(fixtures.get(binding), source_sha256=direct_sha))
        self.direct = self.cli(
            "record",
            "--run",
            direct,
            "--arm",
            "fixed",
            "--config",
            direct / "config.yaml",
            "--public-model",
            "public",
            "--strong",
            "A",
            "--hypothesis",
            "direct strong control",
        )["record_id"]
        self.selections = root / "choices.json"
        fixtures.put(
            self.selections,
            {
                "schema": "recipe-lab-search-selections-v1",
                "protocol_sha256": pin(protocol)["sha256"],
                "methods": arms,
                "direct_strong_sha256": direct_sha,
                "holdout_repeats": 1,
            },
        )
        self.args = ["search-freeze", *common, "--selections", self.selections]

    def invalid(self, *args):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.cli(*args)

    def rewrite(
        self,
        manifest,
        index,
        *,
        episode=None,
        grade_correct=None,
        native_assessment=None,
        native_seconds=None,
    ):
        root = self.trial.root
        scores = root / "scores.json"
        rows = fixtures.get(scores)
        row = rows[index]
        if episode is not None:
            row["episode_sha256"] = episode
        native = root / f"native-{index}.json"
        native_row = dict(fixtures.get(native), episode_sha256=row["episode_sha256"])
        if native_assessment is not None:
            native_row["assessment"] = native_assessment
        if native_seconds is not None:
            native_row["seconds"] = native_seconds
        fixtures.put(native, native_row)
        outcome = root / f"end-{index}.json"
        result = fixtures.get(outcome)
        result["episode_sha256"] = row["episode_sha256"]
        result["native_run"] = pin(native)
        if "grade" in result:
            grade = root / f"grade-{index}.json"
            correct = result["strict"] if grade_correct is None else grade_correct
            fixtures.put(
                grade,
                {
                    "episode_sha256": row["episode_sha256"],
                    "correct": correct,
                },
            )
            result["grade"] = pin(grade)
        fixtures.put(outcome, result)
        row["outcome"] = pin(outcome)
        fixtures.put(scores, rows)
        fixtures.put(
            manifest,
            dict(fixtures.get(manifest), scores_sha256=pin(scores)["sha256"]),
        )

    def matrix(self, freeze):
        return self.write_holdout_matrix(self.trial.root, freeze)

    @staticmethod
    def write_holdout_matrix(root, freeze, *, controls=None):
        policies = {
            m: metadata["policy_sha256"] for m, metadata in freeze["methods"].items()
        }
        policies.update(freeze["controls"])
        rows = [
            {
                "study": freeze["study"],
                "split": "holdout",
                "assessment": "valid",
                "repeat": 1,
                "task": "H1",
                "arm": arm,
                "instruction_sha256": "9" * 64,
                "policy_sha256": policy,
                "controls_sha256": (
                    digest(canonical(controls).encode()) if controls else "c" * 64
                ),
                "seconds": 20 + i,
                "strict": arm != "random",
                "episode_sha256": digest(arm.encode() + b"-holdout"),
                "freeze_sha256": freeze["freeze_sha256"],
            }
            for i, (arm, policy) in enumerate(policies.items())
        ]
        scores, manifest = root / "scores.json", root / "matrix.json"
        aborted = dict(
            rows[0], episode_sha256="7" * 64, seconds=3, reason="judge unavailable"
        )
        assigned = {r["arm"]: r["assignment_id"] for r in freeze["holdout_assignments"]}
        for index, row in enumerate([*rows, aborted]):
            binding = root / f"start-{index}.json"
            outcome = root / f"end-{index}.json"
            fixtures.put(
                binding,
                dict(
                    assignment_id=assigned[row["arm"]],
                    **{
                        k: row[k]
                        for k in (
                            "instruction_sha256",
                            "policy_sha256",
                            "controls_sha256",
                        )
                    },
                ),
            )
            native = root / f"native-{index}.json"
            requests = root / f"usage-{index}.jsonl"
            requests.write_text(
                json.dumps(
                    {
                        "request_id": f"request-{index}",
                        "input_tokens": 100,
                        "output_tokens": 10,
                        "response_headers": {
                            "x-vsr-selected-model": "A",
                            "x-vsr-replay-id": f"rp-{index}",
                        },
                    }
                ),
                encoding="utf-8",
            )
            refs = {"native": pin(requests)}
            if (
                freeze.get("baselines", {})
                .get(row["arm"], {})
                .get("effective_settings")
            ):
                replay = root / f"replay-{index}.jsonl"
                replay.write_text(
                    json.dumps(
                        {
                            "id": f"rp-{index}",
                            "selected_model": "A",
                            "reasoning_mode": "off",
                        }
                    )
                )
                refs["replay"] = pin(replay)
            fixtures.put(
                native,
                {
                    "assignment_id": assigned[row["arm"]],
                    "usage_receipts": refs,
                    **({"controls": controls} if controls else {}),
                    "episode_sha256": row["episode_sha256"],
                    "instruction_sha256": row["instruction_sha256"],
                    "policy_sha256": row["policy_sha256"],
                    "controls_sha256": row["controls_sha256"],
                    "assessment": "invalid" if row is aborted else "valid",
                    "seconds": row["seconds"],
                },
            )
            result = {
                "assignment_id": assigned[row["arm"]],
                "episode_sha256": row["episode_sha256"],
                "seconds": row["seconds"],
                "native_run": pin(native),
            }
            if row is aborted:
                result.update({"assessment": "invalid", "reason": row["reason"]})
            else:
                grade = root / f"grade-{index}.json"
                fixtures.put(
                    grade,
                    {
                        "episode_sha256": row["episode_sha256"],
                        "correct": row["strict"],
                    },
                )
                result.update(
                    {
                        "assessment": "valid",
                        "strict": row["strict"],
                        "grade": pin(grade),
                    }
                )
            fixtures.put(outcome, result)
            row.update(binding=pin(binding), outcome=pin(outcome))
        fixtures.put(scores, rows)
        fixtures.put(
            manifest,
            {
                "study": freeze["study"],
                "split": "holdout",
                "repeats": [1],
                "arms": list(policies),
                "tasks": ["H1"],
                "scores": scores.name,
                "scores_sha256": pin(scores)["sha256"],
                "freeze_sha256": freeze["freeze_sha256"],
                "invalid_attempts": [aborted],
            },
        )
        return manifest

    def test_holdout_time_budget_is_bound_to_controls(self):
        frozen = self.cli(*self.args)
        root = self.trial.root
        self.write_holdout_matrix(root, frozen, controls={"timeout_seconds": 90})
        row = fixtures.get(root / "scores.json")[0]

        def read():
            return improver_eval.verify_holdout_sources(
                root, row, frozen["freeze_sha256"], True, set(), {}, timed=True
            )

        self.assertEqual(read()["timeout_seconds"], 90)
        path = root / "native-0.json"
        fixtures.put(path, dict(fixtures.get(path), controls={"timeout_seconds": 80}))
        result = root / "end-0.json"
        fixtures.put(result, dict(fixtures.get(result), native_run=pin(path)))
        row["outcome"] = pin(result)
        with self.assertRaisesRegex(ValueError, "holdout controls"):
            read()

    def test_frozen_priority_aliases_keep_hashes_but_do_not_diverge(self):
        frozen = self.cli(*self.args)
        study = fixtures.get(Path(frozen["freeze"]))
        methods = study["methods"]
        first, other = (methods[m]["policy_sha256"] for m in ("guided", "random"))
        self.assertNotEqual(first, other)
        study["priority_aliases"] = {other: first}
        methods["random"]["tried"] = [other]
        report = improver_eval.score(
            self.trial.ledger, study, frozen["freeze_sha256"], self.matrix(frozen)
        )
        self.assertEqual(report["conclusion"], "INCONCLUSIVE")
        self.assertEqual(report["unique_final_candidates"], 1)
        self.assertTrue(report["guided_versus_other_methods"]["random"]["same_policy"])
        self.assertTrue(all(row["same_sequence"] for row in report["arm_divergence"]))
        self.assertEqual(report["methods"]["random"]["policy_sha256"], other)

    def test_seal_then_grade_and_replay_once(self):
        freeze = self.cli(*self.args)
        self.assertEqual(freeze, self.cli(*self.args))
        manifest = self.matrix(freeze)
        args = ["improver-eval", "--study", "three", "--manifest", manifest]
        result = self.cli(*args)
        self.assertEqual(result["methods"]["guided"]["dev_episodes"], 4)
        self.assertEqual(
            result["guided_versus_other_methods"]["random"]["gained_strict_cells"],
            [["H1", 1]],
        )
        self.assertTrue(
            result["guided_versus_other_methods"]["existing_skill"]["same_policy"]
        )
        self.assertEqual(result["unique_final_candidates"], 2)
        self.assertEqual(result["conclusion"], "comparison_available")
        self.assertEqual(
            result["tried_candidates_per_method"], dict.fromkeys(METHODS, 1)
        )
        self.assertTrue(all(p["shared"] == 1 for p in result["arm_divergence"]))
        self.assertEqual(result["unused_episodes"], dict.fromkeys(METHODS, 0))
        self.assertEqual(result["within_noise"], {m: [] for m in METHODS})
        self.assertEqual(result["invalid_holdout"]["existing_skill"]["wall_seconds"], 3)
        usage = result["execution_usage"]["existing_skill"]
        self.assertEqual(usage["summary"]["attempts"], 2)
        self.assertEqual(
            usage["summary"]["by_model"]["A"]["input_tokens"]["total"], 200
        )
        self.assertEqual(usage["attempts"][-1]["termination"], "judge unavailable")
        self.assertIsNone(usage["summary"]["amount"])
        self.assertEqual(self.cli(*args), result)
        fixtures.put(manifest, dict(fixtures.get(manifest), invalid_attempts=[]))
        self.invalid(*args)
        choices = fixtures.get(self.selections)
        fixtures.put(self.selections, dict(choices, holdout_repeats=2))
        self.invalid(*self.args)

    def tree_protocol(self, schema="recipe-lab-search-preflight-v2", study="three"):
        common = self.args[1 : self.args.index("--selections")]
        protocol_path = common[common.index("--protocol") + 1]
        protocol = fixtures.get(protocol_path)
        space_path = protocol_path.parent / protocol.pop("space")
        protocol.pop("space_sha256")
        methods = ["random", "guided", "tree_guided"]
        protocol["schema"] = schema
        protocol["study"] = study
        protocol["methods"] = methods
        protocol["tree"] = None
        space = fixtures.get(space_path)
        if schema == "recipe-lab-search-preflight-v3":
            # Counts 4, 8 and 9 distinguish both non-parent window choices.
            space["allowed_upper"] = [3, 8, 9]
            fixtures.put(space_path, space)
            tree = protocol_path.parent / "tree.json"
            fixtures.put(
                tree,
                self.cli(
                    "tree",
                    "--parent",
                    self.trial.base,
                    "--fast",
                    "B",
                    "--edit-space",
                    space_path,
                ),
            )
            protocol["tree"] = pin(tree)
        record = protocol_path.parent / "qualification.json"
        fixtures.put(
            record,
            {
                "schema": "recipe-lab-action-space-qualification-v1",
                "space_sha256": digest(space_path.read_bytes()),
                "parent_config_sha256": space["base_config_sha256"],
                "family": "trigger",
                "exposure_requests": 8,
                "classes": 2,
                "headroom": {
                    "status": "positive",
                    "outcome_delta": 0.5,
                    "method": "paired-pilot",
                    "tasks": ["task"],
                    "episodes": 2,
                },
                "capability": {"status": "pass", "reasons": []},
            },
        )
        protocol["action_spaces"] = [
            {
                "file": space_path.name,
                "sha256": digest(space_path.read_bytes()),
                "qualification": pin(record),
            }
        ]
        for split in ("dev", "holdout"):
            ref = protocol["split_plans"][split]
            path = protocol_path.parent / ref["file"]
            plan = fixtures.get(path)
            plan["schema"] = "recipe-lab-search-split-v2"
            plan["study"] = study
            plan["methods"] = methods
            fixtures.put(path, plan)
            ref["sha256"] = digest(path.read_bytes())
        fixtures.put(protocol_path, protocol)
        return common, protocol_path, protocol, methods

    def test_fixed_v2_refuses_a_v1_card_without_an_allocator(self):
        common, path, protocol, methods = self.tree_protocol(study="fixed-v2")
        space = path.parent / protocol["action_spaces"][0]["file"]
        tree = path.parent / "tree.json"
        fixtures.put(
            tree,
            self.cli(
                "tree",
                "--parent",
                self.trial.base,
                "--fast",
                "B",
                "--edit-space",
                space,
            ),
        )
        fixtures.put(path, {**protocol, "tree": pin(tree)})
        allocation = path.parent / "fixed-v2.json"
        slots = {method: ["v2-" + method] for method in methods}
        fixtures.put(
            allocation,
            {
                "schema": "recipe-lab-search-allocation-v1",
                "study": "fixed-v2",
                "protocol_sha256": pin(path)["sha256"],
                "methods": slots,
            },
        )
        self.cli("search-enroll", *common, "--allocation", allocation)
        self.trial.card = path.parent / "v2-card.json"
        fixtures.put(
            self.trial.card, dict(self.trial.protocol, study=slots["tree_guided"][0])
        )
        with self.assertRaisesRegex(ValueError, "tree_guided"):
            self.trial.poll()

        # Same allocation names, different instructions: refuse before issuing a slot.
        parent = self.trial.ledger.measure(self.trial.base)
        controls = {
            t: digest(canonical(row["controls"]).encode())
            for t, row in parent["cases"].items()
        }
        controls["task"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "matching controls"):
            search_accounting.before_trial(
                self.trial.ledger,
                slots["guided"][0],
                "0" * 64,
                "a" * 64,
                stage={
                    "parent_measurement": self.trial.base,
                    "controls_sha256": controls,
                },
            )

    def test_v2_protocol_declares_tree_guided(self):
        common, protocol_path, protocol, methods = self.tree_protocol()
        report = self.cli("search-preflight", *common)
        self.assertEqual(report["comparison"]["methods"], methods)
        self.assertIsNone(report["comparison"]["tree_sha256"])
        self.assertEqual(len(report["qualified_action_spaces"]), 1)
        self.assertEqual(report["excluded_action_spaces"], [])
        self.assertIsNone(report["allowed_upper"])
        protocol["methods"] = ["random", "guided"]
        fixtures.put(protocol_path, protocol)
        self.invalid("search-preflight", *common)

    def exercise_configured_study(self, variant):
        root = self.trial.root
        common, path, protocol, methods = self.tree_protocol(
            "recipe-lab-search-preflight-v3", "configured"
        )
        parent = {
            "id": "original",
            "source": {"kind": "initial_parent"},
            "objective": "preserve_guards_improve_delivery_or_time",
        }
        deployed = {
            "id": "production",
            "source": {"kind": "frozen_recipe", "measurement": self.trial.measured},
            "objective": "preserve_guards_improve_delivery_or_time",
        }
        direct = root / "direct"
        if variant in ("dual", "three"):
            config = direct / "config.yaml"
            doc = fixtures.get(config)
            target_recipe(doc, "public")["decisions"][0]["rules"] = {
                "operator": "AND",
                "conditions": [],
            }
            fixtures.put(config, doc)
            for binding in (direct / "dsh/bindings").glob("*/fixed.json"):
                fixtures.put(
                    binding,
                    dict(fixtures.get(binding), source_sha256=pin(config)["sha256"]),
                )
            # Re-import native evidence from each actual direct task. The bridge
            # copied its measured latency into the synthetic DSH transport log.
            for case in ("task", "guard"):
                log = direct / "dsh/runs" / case / "fixed/main/requests.jsonl"
                rows = [json.loads(line) for line in log.read_bytes().splitlines()]
                native, replay = [], []
                for row in rows:
                    if row["event"] == "response":
                        key = f"{case}-{row['call']}"
                        row["replay_id"] = key
                        replay.append(
                            {"id": key, "selected_model": "A", "reasoning_mode": "off"}
                        )
                        native.append(
                            {
                                "request_id": f"req-{key}",
                                "response_headers": {
                                    "x-vsr-replay-id": key,
                                    "x-vsr-selected-model": "A",
                                },
                            }
                        )
                log.write_bytes(prefixes.encode_rows(rows))
                (direct / case).mkdir(exist_ok=True)
                (direct / case / "requests.jsonl").write_bytes(
                    prefixes.encode_rows(native)
                )
                (direct / case / "router-replay.jsonl").write_bytes(
                    prefixes.encode_rows(replay)
                )
            record = self.cli(
                "record",
                "--run",
                direct,
                "--arm",
                "fixed",
                "--config",
                direct / "config.yaml",
                "--public-model",
                "public",
                "--strong",
                "A",
                "--hypothesis",
                "verify direct requests",
            )["record_id"]
            all_strong = {
                "id": "all_strong",
                "source": {
                    "kind": "direct_model",
                    "model": "A",
                    "use_reasoning": False,
                    "measurement": record,
                },
                "objective": "preserve_quality_reduce_strong_usage",
            }
            if variant == "dual":
                parent["objective"], all_strong["objective"] = (
                    "speed",
                    "speed_and_usage",
                )
                protocol["objectives"] = {
                    name: {
                        "guards": [{"metric": "lost_passes"}],
                        "improve_all": [{"metric": m} for m in metrics],
                    }
                    for name, metrics in (
                        ("speed", ["seconds"]),
                        ("speed_and_usage", ["seconds", "strong_requests"]),
                    )
                }
            protocol["baselines"] = (
                [parent, all_strong]
                if variant == "dual"
                else [deployed, all_strong, parent]
            )
        elif variant == "single":
            protocol["baselines"] = [deployed]
        elif variant == "ranked":
            protocol["baselines"] = [dict(parent, objective="delivery")]
            protocol["objectives"] = {
                "delivery": {
                    "guards": [{"metric": "resolved"}],
                    "improve_all": [
                        {"metric": "penalized_seconds", "failure_seconds": 120}
                    ],
                }
            }
            protocol["ranking"] = {"priorities": ["penalized_seconds", "resolved"]}
        expected = {b["id"] for b in protocol.get("baselines", [{"id": "parent"}])}
        fixtures.put(path, protocol)
        allocation = root / "config-allocation.json"
        slots = {m: [f"cfg-{m}"] for m in methods}
        fixtures.put(
            allocation,
            {
                "schema": "recipe-lab-search-allocation-v1",
                "study": "configured",
                "protocol_sha256": pin(path)["sha256"],
                "methods": slots,
            },
        )
        enrollment = self.cli("search-enroll", *common, "--allocation", allocation)
        self.assertEqual(set(enrollment["baselines"]), expected)
        chosen = {}
        for method in methods:
            card_refs = []
            policy = self.trial.report["base_config_sha256"]
            if method == "tree_guided":
                trial = self.trial
                trial.card = root / "configured-card.json"
                initial = dict(trial.protocol, study=slots[method][0])
                fixtures.put(trial.card, initial)
                with self.assertRaisesRegex(ValueError, "tree_guided"):
                    trial.poll()
                receipt = self.cli("search-stage", "--study", "configured", "--decide")[
                    "receipt"
                ]
                selected = receipt["selected"]
                self.assertEqual(
                    selected["config_sha256"], pin(trial.candidate)["sha256"]
                )
                card = dict(
                    initial,
                    schema="recipe-lab-schedule-v3",
                    mode=receipt["mode"],
                    allocator_receipt=receipt,
                    tree_node={
                        **{
                            k: selected[k]
                            for k in ("family", "class_id", "config_sha256")
                        },
                        "tree_sha256": receipt["tree_sha256"],
                    },
                )
                fixtures.put(
                    trial.card,
                    dict(card, allocator_receipt={**receipt, "reason": "altered"}),
                )
                with self.assertRaisesRegex(ValueError, "allocator decision"):
                    trial.poll()
                fixtures.put(trial.card, card)
                result = trial.poll()
                self.assertEqual(set(result["baseline_policies"]), expected)
                while result["status"] == "run":
                    result = trial.poll(trial.fresh_run(result["next"]))
                qualified = variant in ("default", "ranked")
                self.assertEqual(result["status"], "advance" if qualified else "revise")
                self.assertEqual(
                    result["baseline_acceptance"], "met" if qualified else "not_met"
                )
                self.assertEqual(set(result["baseline_feedback"]), expected)
                summary = self.cli("decision-summary", "--card", trial.card)
                self.assertEqual(
                    summary["baseline_feedback"], result["baseline_feedback"]
                )
                card_refs = [pin(trial.card)]
                policy = pin(trial.candidate)["sha256"]
            usage = root / f"configured-{method}.json"
            fixtures.put(
                usage,
                {
                    "schema": "recipe-lab-search-usage-v1",
                    "method": method,
                    "enrollment": enrollment["enrollment"],
                    "calls": [],
                },
            )
            chosen[method] = {
                "policy_sha256": policy,
                "trial_cards": card_refs,
                "usage": pin(usage),
            }
        comparison = self.cli(
            "compare",
            "--baseline",
            self.trial.base,
            "--candidate",
            self.trial.measured,
            "--search-study",
            "configured",
        )
        self.assertEqual(set(comparison["baseline_feedback"]), expected)
        choices = root / "configured-choices.json"
        fixtures.put(
            choices,
            {
                "schema": "recipe-lab-search-selections-v2",
                "protocol_sha256": pin(path)["sha256"],
                "methods": chosen,
                "holdout_repeats": 1,
            },
        )
        if variant == "ranked":
            wrong = fixtures.get(choices)
            wrong["methods"]["tree_guided"]["policy_sha256"] = self.trial.report[
                "base_config_sha256"
            ]
            fixtures.put(choices, wrong)
            self.invalid("search-freeze", *common, "--selections", choices)
            fixtures.put(choices, dict(wrong, methods=chosen))
        if not qualified:
            self.invalid("search-freeze", *common, "--selections", choices)
            chosen["tree_guided"]["policy_sha256"] = self.trial.report[
                "base_config_sha256"
            ]
            fixtures.put(choices, dict(fixtures.get(choices), methods=chosen))
        frozen = self.cli("search-freeze", *common, "--selections", choices)
        self.assertEqual(set(frozen["controls"]), expected)
        self.assertEqual(
            {r["arm"] for r in frozen["holdout_assignments"]}, expected | set(methods)
        )
        self.assertEqual(
            len(frozen["holdout_assignments"]), len(expected) + len(methods)
        )
        report = self.cli(
            "improver-eval", "--study", "configured", "--manifest", self.matrix(frozen)
        )
        self.assertEqual(report["allocator_version"], receipt["allocator_version"])
        self.assertEqual(report["pilot_episodes"], 2)
        self.assertEqual(set(report["versus_controls"]["tree_guided"]), expected)
        self.assertEqual(
            set(report["acceptance"]["tree_guided"]["by_baseline"]), expected
        )
        if variant == "ranked":
            self.assertEqual(frozen["ranking"], enrollment["ranking"])
            scores = report["acceptance"]["random"]["by_baseline"]["original"]
            retry = report["invalid_holdout"]["random"]["wall_seconds"]
            self.assertEqual(scores["improve_all"][0]["candidate"], 120 + retry)
        if variant in ("single", "three"):
            repeated = summary["baseline_feedback"]["production"]
            self.assertEqual(
                (repeated["status"], repeated["reason"]), ("not_met", "same_policy")
            )
            self.assertEqual(
                comparison["baseline_feedback"]["production"]["reason"], "same_policy"
            )
        if variant in ("dual", "three"):
            self.assertEqual(
                report["acceptance"]["tree_guided"]["by_baseline"]["all_strong"][
                    "status"
                ],
                "not_met",
            )
        if variant == "dual":
            for feedback in (
                summary["baseline_feedback"],
                report["acceptance"]["tree_guided"]["by_baseline"],
            ):
                self.assertEqual(
                    [r["metric"] for r in feedback["all_strong"]["improve_all"]],
                    ["seconds", "strong_requests"],
                )

    def test_new_search_defaults_to_initial_parent(self):
        self.exercise_configured_study("default")

    def test_explicit_single_replaces_parent(self):
        self.exercise_configured_study("single")

    def test_two_declared_baselines(self):
        self.exercise_configured_study("dual")

    def test_ranked_fixed_root_and_penalized_holdout(self):
        self.exercise_configured_study("ranked")

    def test_three_declared_baselines(self):
        self.exercise_configured_study("three")

    def test_v2_split_checks_require_declared_methods(self):
        folder = self.trial.root
        methods = ["random", "guided", "tree_guided"]
        plans = {}
        for split, ids in (("dev", ["a" * 64]), ("holdout", ["9" * 64])):
            path = folder / (split + "-v2.json")
            fixtures.put(
                path,
                {
                    "schema": "recipe-lab-search-split-v2",
                    "study": "three",
                    "split": split,
                    "methods": methods,
                    "instruction_sha256": ids,
                },
            )
            plans[split] = pin(path)
        protocol = {
            "schema": "recipe-lab-search-preflight-v2",
            "study": "three",
            "split_plans": plans,
        }
        identities, allocated, blockers = search_protocol.split_checks(
            protocol, folder, methods=methods
        )
        self.assertEqual(blockers, [])
        self.assertEqual(identities["dev"]["tasks"], 1)
        self.assertEqual(allocated["holdout"], {"9" * 64})
        with self.assertRaises(ValueError):
            search_protocol.split_checks(protocol, folder)

    def test_v2_selection_keys_use_class_ids(self):
        trial = self.trial
        ledger = trial.ledger
        candidate = digest(trial.candidate.read_bytes())
        preflight = {
            "comparison": {
                "candidate_trials_per_method": 1,
                "shared_class_representatives": ["window:1:8", "window:1:4"],
                "random_class_order": ["window:1:8"],
                "shared_budget_per_method": {
                    "episodes": 4,
                    "proposal_model_tokens": 16,
                },
            },
            "target_development": {
                "actions": [
                    {"class_id": "window:1:8", "config_sha256": candidate},
                    {"class_id": "window:1:4", "config_sha256": "e" * 64},
                ],
                "tasks_by_instruction": {
                    "guard": {"task": "guard", "measurement": trial.base},
                    "task": {"task": "task", "measurement": trial.base},
                },
            },
        }
        enrollment = fixtures.get(
            trial.run.workspace / "search-enrollments" / "three" / "enrollment.json"
        )
        spec = fixtures.get(self.selections)["methods"]["guided"]
        result = improver_eval.read_method(
            ledger,
            trial.root,
            "guided",
            spec,
            preflight,
            trial.ledger.measure(trial.base),
            set(),
            enrollment,
        )
        self.assertEqual(result["policy_sha256"], candidate)
        self.assertEqual(result["tried"], [candidate])

    def test_reject_unbound_holdout_and_overbudget_or_reused_search(self):
        choices = fixtures.get(self.selections)
        usage = self.trial.root / "guided-tokens.json"
        call = self.trial.root / "guided-call.json"
        receipt = fixtures.get(call)
        receipt["response"]["usage"].update(prompt_tokens=15, total_tokens=17)
        fixtures.put(call, receipt)
        fixtures.put(usage, dict(fixtures.get(usage), calls=[pin(call)]))
        choices["methods"]["guided"]["usage"] = pin(usage)
        fixtures.put(self.selections, choices)
        self.invalid(*self.args)
        receipt["response"]["usage"].update(prompt_tokens=10, total_tokens=12)
        fixtures.put(call, receipt)
        fixtures.put(usage, dict(fixtures.get(usage), calls=[pin(call)]))
        choices["methods"]["guided"]["usage"] = pin(usage)
        previous = choices["methods"]["guided"]["trial_cards"]
        choices["methods"]["guided"]["trial_cards"] = choices["methods"]["random"][
            "trial_cards"
        ]
        fixtures.put(self.selections, choices)
        self.invalid(*self.args)
        choices["methods"]["guided"]["trial_cards"] = previous
        fixtures.put(self.selections, choices)
        manifest = self.matrix(self.cli(*self.args))
        scores = self.trial.root / "scores.json"
        rows = fixtures.get(scores)
        rows[0]["freeze_sha256"] = "0" * 64
        fixtures.put(scores, rows)
        fixtures.put(
            manifest, dict(fixtures.get(manifest), scores_sha256=pin(scores)["sha256"])
        )
        self.invalid("improver-eval", "--study", "three", "--manifest", manifest)

    def test_legacy_v1_freeze_and_score_revalidate_the_original_contract(self):
        parent = self.trial.run.workspace
        preflight = self.cli(
            "search-preflight", *self.args[1 : self.args.index("--selections")]
        )
        self.assertNotIn("tree_sha256", preflight["comparison"])
        frozen = self.cli(*self.args)
        manifest = self.matrix(frozen)
        for index in range(len(fixtures.get(self.trial.root / "scores.json"))):
            path = self.trial.root / f"native-{index}.json"
            receipt = fixtures.get(path)
            for field in ("assessment", "seconds", "usage_receipts"):
                receipt.pop(field)
            fixtures.put(path, receipt)
            self.rewrite(manifest, index)
        args = ["improver-eval", "--study", "three", "--manifest", manifest]
        report = self.cli(*args)
        file = parent / "search-studies/three/evaluation.json"
        old = {k: report[k] for k in improver_eval.LEGACY_FIELDS}
        fixtures.put(file, old)
        self.assertEqual(self.cli(*args), old)
        fixtures.put(file, {**old, "scope": "altered"})
        self.invalid(*args)

    def test_wiring_only_is_never_a_positive_comparison(self):
        manifest = self.matrix(self.cli(*self.args))
        fixtures.put(manifest, {**fixtures.get(manifest), "wiring_only": True})
        result = self.cli("improver-eval", "--study", "three", "--manifest", manifest)
        self.assertTrue(result["wiring_only"])
        self.assertEqual(result["conclusion"], "INCONCLUSIVE")
        from recipe_lab.report import report_delivery

        report = report_delivery.snapshot(
            self.trial.root,
            {
                **result,
                "acceptance": {
                    "random": {"by_baseline": {"baseline": {"status": "met"}}}
                },
            },
        )
        text = Path(report).read_text(encoding="utf-8")
        self.assertIn("INCONCLUSIVE", text)
        self.assertNotIn("was met", text)
        self.assertNotIn("Select a policy", text)

    def test_reject_routed_baseline_as_direct_control(self):
        choices = fixtures.get(self.selections)
        fixtures.put(
            self.selections,
            dict(
                choices,
                direct_strong_sha256=self.trial.report["base_config_sha256"],
            ),
        )
        self.invalid(*self.args)

    def test_reject_reused_dev_episode_and_changed_grade(self):
        freeze = self.cli(*self.args)
        manifest = self.matrix(freeze)
        args = ["improver-eval", "--study", "three", "--manifest", manifest]
        dev_episode = next(
            iter(episode_ids(self.trial.ledger.measure(self.trial.base)))
        )
        self.rewrite(manifest, 0, episode=dev_episode)
        self.invalid(*args)
        self.rewrite(manifest, 0, episode=digest(b"fresh-holdout"))
        self.rewrite(manifest, 0, native_assessment="invalid")
        self.invalid(*args)
        self.rewrite(manifest, 0, native_assessment="valid", native_seconds=1)
        self.invalid(*args)
        self.rewrite(manifest, 0, native_seconds=20)
        self.rewrite(manifest, 0, grade_correct=False)
        self.invalid(*args)

    def test_reject_dev_log_used_for_holdout(self):
        root = self.trial.root
        manifest = self.matrix(self.cli(*self.args))
        scores, outcome, native = (
            root / f for f in ("scores.json", "end-0.json", "native-0.json")
        )
        log = root / "usage-0.jsonl"
        log.write_bytes(
            (root / "fixed/dsh/runs/task/fixed/main/requests.jsonl").read_bytes()
        )
        fixtures.put(
            native, {**fixtures.get(native), "usage_receipts": {"dsh": pin(log)}}
        )
        fixtures.put(outcome, {**fixtures.get(outcome), "native_run": pin(native)})
        rows = fixtures.get(scores)
        rows[0]["outcome"] = pin(outcome)
        fixtures.put(scores, rows)
        fixtures.put(
            manifest, {**fixtures.get(manifest), "scores_sha256": pin(scores)["sha256"]}
        )
        self.invalid("improver-eval", "--study", "three", "--manifest", manifest)

    def test_holdout_overlap_scans_prior_endpoint(self):
        self.check_holdout_overlap("endpoint")

    def test_holdout_overlap_scans_prior_dev_measurements(self):
        self.check_holdout_overlap("measurement")

    def check_holdout_overlap(self, kind):
        row = dict(self.trial.ledger.measure(self.trial.base))
        row.pop("record_id", None)
        task = next(iter(row["cases"]))
        controls = row["cases"][task]["controls"]
        row["cases"] = {
            task: {
                **row["cases"][task],
                "controls": {
                    **controls,
                    "case": {
                        **controls["case"],
                        "instruction_sha256": "9" * 64,
                    },
                },
            }
        }
        self.trial.ledger.append(dict(row, kind=kind))
        self.invalid(*self.args)

    def test_recorded_task_ids_expand_prompt_aliases(self):
        from recipe_lab.eval.improver_eval import recorded_task_ids

        row = dict(self.trial.ledger.measure(self.trial.base))
        task = next(iter(row["cases"]))
        raw = row["cases"][task]["controls"]["case"]["instruction_sha256"]
        rendered = digest(b"rendered prompt")
        seen = recorded_task_ids(self.trial.ledger, {raw: {rendered}})
        self.assertIn(raw, seen)
        self.assertIn(rendered, seen)

    def test_refuse_holdout_used_by_another_study(self):
        previous = (
            self.trial.run.workspace / "search-studies" / "previous" / "freeze.json"
        )
        fixtures.put(previous, {"holdout_instructions": ["9" * 64]})
        self.invalid(*self.args)
        self.assertFalse((previous.parent.parent / "three" / "freeze.json").exists())


def test_divergence_compares_arms_not_only_trial_counts():
    result = improver_eval.arm_divergence(
        {k: {"tried": [v]} for k, v in zip("abc", "xxy", strict=True)}
    )
    assert result[0]["same_sequence"] and result[0]["shared"] == 1
    assert (
        not result[1]["same_sequence"]
        and result[1]["only_left"] == result[1]["only_right"] == 1
    )
