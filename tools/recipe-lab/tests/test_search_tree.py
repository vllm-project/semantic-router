"""The search tree is a deterministic, read-only projection of the evidence bundle."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import test_schedule
import test_window_action
from recipe_lab import loop
from recipe_lab.actions.window_action import apply_window
from recipe_lab.search import (
    allocator,
    control_map,
    parameter_space,
    search_protocol,
    search_tree,
)


class SearchTreeTest(unittest.TestCase):
    def setUp(self):
        self.f = test_schedule.ScheduleTest()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)

    def complete(self):
        step = self.f.poll()
        while step["status"] == "run":
            slot = step["next"]
            seconds = 6 if slot["role"] == "candidate" else 8
            step = self.f.poll(self.f.fresh_run(slot, seconds=seconds))
        return step

    def test_completed_study_attaches_to_the_window_and_rewards_elapsed_advance(self):
        step = self.complete()
        self.assertEqual(step["status"], "advance")
        tree = search_tree.build(
            self.f.ledger,
            self.f.base,
            fast="B",
            cards=[self.f.card],
        )
        trigger = tree["root"]["families"][0]
        self.assertEqual(trigger["family"], "trigger")
        window = next(
            item for item in trigger["classes"] if item["class_id"] == "window:1:8"
        )
        self.assertEqual(window["n"], 1)
        self.assertEqual(window["reward_mean"], 1.0)
        self.assertEqual(window["trials"][0]["decision"], "advance")
        self.assertEqual(tree["root"]["stats"]["n"], 1)
        self.assertEqual(
            tree["evidence"]["cards"][0]["card_sha256"],
            window["trials"][0]["card_sha256"],
        )

    def test_repeated_projection_is_byte_stable_and_keeps_declared_classes(self):
        first = search_tree.build(self.f.ledger, self.f.base, fast="B")
        second = search_tree.build(self.f.ledger, self.f.base, fast="B")
        self.assertEqual(
            json.dumps(first, sort_keys=True, ensure_ascii=False),
            json.dumps(second, sort_keys=True, ensure_ascii=False),
        )
        self.assertEqual(first["evidence"]["cards"], [])
        trigger = first["root"]["families"][0]
        self.assertEqual(
            [item["class_id"] for item in trigger["classes"]],
            ["window:1:2", "window:1:3", "window:1:4"],
        )
        self.assertEqual(trigger["classes"][0]["n"], 0)
        self.assertIsNone(trigger["classes"][0]["changed_requests"])
        self.assertEqual(first["control_map"]["schema"], "recipe-lab-control-map-v1")
        self.assertEqual(
            first["control_map"]["sha256"], first["evidence"]["control_map_sha256"]
        )
        self.assertEqual(first["control_map"]["disabled"], [])

    def test_direct_semantic_targets_are_report_only(self):
        inventory = {
            "families": {
                "trigger": {
                    "late_tool_results": {"parent_compatible": False},
                    "tool_result_window_upper": {"targets": [], "reason": "none"},
                },
                "binding": {"first_tool_model": {"targets": []}},
            },
            "decisions": [],
            "decision_priorities": [],
            "choice_labels": [],
            "projection_boundaries": [],
            "semantic_thresholds": [
                {
                    "signal": "confidence",
                    "shape": "direct_predicate",
                    "before": 0.5,
                    "editable": False,
                    "reason": "a direct predicate has no editor",
                }
            ],
        }
        controls, _ = control_map.load()
        rows = {row["name"]: row for row in controls["families"]}
        _, excluded, families = search_tree._inventory_classes(
            inventory, "a", "b", rows
        )
        self.assertEqual(
            [item["class_id"] for item in excluded],
            ["semantic:confidence:direct_predicate"],
        )
        semantic = next(item for item in families if item["family"] == "semantic")
        self.assertFalse(semantic["editable"])
        self.assertIn("report-only", semantic["reason"])

    def test_zero_behavior_prunes_untried_classes_but_keeps_studied_ones(self):
        def node(class_id, changed, n):
            return {
                "class_id": class_id,
                "family": "priority",
                "changed_requests": changed,
                "n": n,
            }

        classes = [
            node("priority:a:1", 0, 0),
            node("priority:a:2", 0, 1),
            node("priority:a:3", 2, 0),
        ]
        excluded, by_id = [], {item["class_id"]: item for item in classes}
        search_tree._prune_zero_behavior(
            classes, excluded, by_id, evaluated=1, mismatches=0
        )
        self.assertEqual(
            [item["class_id"] for item in classes], ["priority:a:2", "priority:a:3"]
        )
        self.assertEqual([item["class_id"] for item in excluded], ["priority:a:1"])
        self.assertTrue(excluded[0]["pruned"])
        self.assertIn("zero behavior", excluded[0]["reason"])
        self.assertTrue(classes[0]["zero_behavior_on_current_packet"])

    def test_zero_behavior_pruning_needs_replayable_evidence(self):
        def node(class_id):
            return {
                "class_id": class_id,
                "family": "priority",
                "changed_requests": 0,
                "n": 0,
            }

        classes = [node("priority:a:1")]
        excluded, by_id = [], {item["class_id"]: item for item in classes}
        search_tree._prune_zero_behavior(
            classes, excluded, by_id, evaluated=0, mismatches=0
        )
        self.assertEqual(len(classes), 1)
        search_tree._prune_zero_behavior(
            classes, excluded, by_id, evaluated=1, mismatches=1
        )
        self.assertEqual(len(classes), 1)
        self.assertEqual(excluded, [])
        # One of two requests replayed cannot prove the class inert.
        search_tree._prune_zero_behavior(
            classes, excluded, by_id, evaluated=1, mismatches=0, rows=2
        )
        self.assertEqual(len(classes), 1)
        # An undecided or differently routed candidate also survives.
        for key in ("unknown_routes", "unknown_conditions"):
            uncertain = node("priority:a:1")
            uncertain[key] = 1
            items = [uncertain]
            search_tree._prune_zero_behavior(
                items,
                [],
                {uncertain["class_id"]: uncertain},
                evaluated=1,
                mismatches=0,
                rows=1,
            )
            self.assertEqual(items, [uncertain])
            self.assertNotIn("pruned", uncertain)

    def test_unknown_route_evidence_keeps_a_declared_class(self):
        parent = {
            "record_id": "parent",
            "kind": "measurement",
            "split": "dev",
            "config_sha256": "2" * 64,
            "public_model": "public",
            "strong_model": "A",
            "recipe": "r",
            "cases": {},
        }
        ledger = SimpleNamespace(
            measure=lambda ident: parent,
            path=Path(self.f.root) / "ledger.jsonl",
        )
        inventory = {
            "recipe": "r",
            "families": {
                "trigger": {
                    "late_tool_results": {"parent_compatible": False},
                    "tool_result_window_upper": {"targets": [], "reason": "none"},
                },
                "binding": {"first_tool_model": {"targets": []}},
            },
            "decisions": [{"name": "fast", "models": ["A"], "priority": 100}],
            "decision_priorities": [
                {
                    "decision": "fast",
                    "editable": True,
                    "classes": [{"priority": 100}],
                }
            ],
            "choice_labels": [],
            "projection_boundaries": [],
        }
        stub = SimpleNamespace(
            verify=lambda row: None,
            verify_evidence=lambda row: None,
            history_warnings=lambda row: [],
            released_assignments=lambda ledger, paths: set(),
            check_visible=lambda rows, released: None,
            baseline_config=lambda row: {},
        )
        packet_path = Path(self.f.root) / "uncertain-packet.json"
        packet_path.write_text(
            json.dumps({"schema": "recipe-lab-signal-evidence-v1", "requests": []}),
            encoding="utf-8",
        )
        annotated = {
            "packet_sha256": "e" * 64,
            "parent_diagnostics": {"status": "insufficient_evidence"},
            "rows": 1,
            "evaluated_requests": 1,
            "parent_mismatches": 0,
            "unknown_conditions": {},
            "entries": [
                {
                    "family": "decision_priority",
                    "decision": "fast",
                    "class": 100,
                    "changed_requests": 0,
                    "unknown_routes": 1,
                    "unknown_conditions": {"systemone:task": 1},
                    "signature": [],
                    "exposure_seconds": 0.0,
                    "directions": {"toward_fast": 0, "toward_strong": 0, "other": 0},
                }
            ],
        }
        with (
            mock.patch.object(
                search_tree.exposure, "automatic_spaces", return_value=[]
            ),
            mock.patch.object(search_tree, "_loop", return_value=stub),
            mock.patch.object(
                search_tree, "build_space", return_value={"inventory": inventory}
            ),
            mock.patch.object(search_tree.exposure, "annotate", return_value=annotated),
        ):
            tree = search_tree.build(
                ledger, "parent", fast="B", signal_evidence=packet_path
            )
        node = next(
            item
            for family in tree["root"]["families"]
            for item in family["classes"]
            if item["class_id"] == "priority:fast:100"
        )
        self.assertEqual(node["unknown_routes"], 1)
        self.assertEqual(node["unknown_conditions"], {"systemone:task": 1})
        self.assertNotIn("pruned", node)
        self.assertEqual(tree["root"]["excluded_classes"], [])

    def test_native_edit_card_recovers_its_class_from_the_pinned_space(self):
        spaces = [
            (
                {"action": "decision_priority", "decision": "fast"},
                "edit-{sha}-200",
                "priority",
                "priority:fast:200",
            ),
            (
                {"action": "projection_boundary", "mapping": "effort"},
                "edit-{sha}-0.5375",
                "projection",
                "projection:effort:0.5375",
            ),
            (
                {"action": "semantic_cutoff", "signal": "depth"},
                "edit-{sha}-0.525",
                "semantic",
                "semantic:depth:direct_predicate:0.525",
            ),
        ]
        for space, label, family, class_id in spaces:
            with self.subTest(label=label):
                raw = json.dumps(space).encode("utf-8")
                (Path(self.f.root) / "space.json").write_bytes(raw)
                card = {"space": "space.json"}
                action = {"candidate": label.format(sha=search_tree.digest(raw)[:12])}
                self.assertEqual(
                    search_tree._space_target(self.f.card, card, action),
                    (family, class_id),
                )

    def test_same_cutoff_on_two_boundaries_keeps_distinct_study_ids(self):
        boundaries = [
            {"mapping": "effort", "upper_band": "low", "lower_band": "medium"},
            {"mapping": "effort", "upper_band": "medium", "lower_band": "high"},
        ]
        ids = set()
        for target in boundaries:
            raw = json.dumps({**target, "action": "projection_boundary"}).encode()
            (Path(self.f.root) / "space.json").write_bytes(raw)
            family, ident = search_tree._space_target(
                self.f.card,
                {"space": "space.json"},
                {"candidate": f"edit-{search_tree.digest(raw)[:12]}-0.5"},
                boundaries=boundaries,
            )
            self.assertEqual(family, "projection")
            self.assertEqual(
                ident,
                search_protocol._class_id(
                    family, {**target, "after_boundary": 0.5}, boundaries
                ),
            )
            self.assertEqual(
                ident,
                search_tree._exposure_class(
                    {**target, "family": "projection_boundary", "class": 0.5},
                    boundaries,
                ),
            )
            ids.add(ident)
        self.assertEqual(len(ids), 2)
        nodes = [
            {"family": "projection", "class_id": ident, "signature": ["same-row"]}
            for ident in ids
        ]
        search_tree._merge_classes(nodes, {}, [])
        self.assertEqual(len(nodes), 2)

    def test_native_window_and_condition_cards_recover_their_class(self):
        doc = loop.baseline_config(self.f.ledger.measure(self.f.base))
        raw = self.f.space.read_bytes()
        prefix = f"edit-{search_tree.digest(raw)[:12]}-"
        card = {"space": self.f.space.name}
        for action in (
            {"candidate": prefix + "8", "lower": 1},
            {"candidate": prefix + "8"},
        ):
            with self.subTest(action=action):
                self.assertEqual(
                    search_tree._space_target(self.f.card, card, action, doc),
                    ("trigger", "window:1:8"),
                )
        condition = {
            "action": "toggle_conversation_condition",
            "decision": "fast",
            "condition": {"signal": "started", "negated": True},
        }
        (Path(self.f.root) / "condition.json").write_text(
            json.dumps(condition), encoding="utf-8"
        )
        condition_card = {"space": "condition.json"}
        condition_prefix = (
            f"edit-{search_tree.digest(json.dumps(condition).encode())[:12]}-"
        )
        self.assertEqual(
            search_tree._space_target(
                self.f.card,
                condition_card,
                {"candidate": condition_prefix + "False"},
                doc,
            ),
            ("condition", "condition:fast:started:negated"),
        )

    def test_direct_semantic_classes_use_one_id_per_observed_cutoff(self):
        inventory = {
            "recipe": "r",
            "families": {
                "trigger": {
                    "late_tool_results": {"parent_compatible": False},
                    "tool_result_window_upper": {"targets": [], "reason": "none"},
                },
                "binding": {"first_tool_model": {"targets": []}},
            },
            "decisions": [],
            "decision_priorities": [],
            "choice_labels": [],
            "projection_boundaries": [],
            "semantic_thresholds": [
                {
                    "signal": "depth",
                    "shape": "direct_predicate",
                    "before": 0.6,
                    "editable": True,
                    "classes": [0.525, 0.675],
                    "models": ["a"],
                    "decision": "fast",
                }
            ],
        }
        controls, _ = control_map.load()
        rows = {row["name"]: row for row in controls["families"]}
        classes, excluded, _ = search_tree._inventory_classes(inventory, "a", "b", rows)
        direct = [item for item in classes if item["family"] == "semantic"]
        self.assertEqual(
            [item["class_id"] for item in direct],
            [
                "semantic:depth:direct_predicate:0.525",
                "semantic:depth:direct_predicate:0.675",
            ],
        )
        self.assertEqual(
            [item["direction"] for item in direct],
            ["toward_strong", "toward_fast"],
        )
        self.assertEqual(excluded, [])
        self.assertEqual(
            search_tree._locate(
                {
                    "feature": "semantic_depth",
                    "signal": "depth",
                    "after": 0.525,
                }
            ),
            ("semantic", "semantic:depth:direct_predicate:0.525"),
        )

    def test_window_direction_follows_the_edited_bound(self):
        control = {"direction": "window"}
        cases = [
            ((3, 8), "toward_fast"),
            ((8, 3), "toward_strong"),
            ((3, 3), "ambiguous"),
            ((None, 3), "toward_strong"),
            ((3, None), "toward_fast"),
        ]
        for bounds, expected in cases:
            with self.subTest(bounds=bounds):
                self.assertEqual(
                    search_tree._direction(control, [], "a", "b", bounds=bounds),
                    expected,
                )

    def test_ancestry_follows_based_on_and_stops_on_a_cycle(self):
        old = {
            "record_id": "old",
            "split": "dev",
            "config_sha256": "1" * 64,
            "public_model": "public",
            "strong_model": "A",
        }
        middle = {
            **old,
            "record_id": "middle",
            "config_sha256": "2" * 64,
            "based_on": "old",
        }
        parent = {
            **old,
            "record_id": "parent",
            "config_sha256": "3" * 64,
            "based_on": "middle",
        }
        rows = {"old": {**old, "based_on": "parent"}, "middle": middle}
        ledger = SimpleNamespace(measure=lambda ident: rows[ident])
        stub = SimpleNamespace(
            verify_evidence=lambda row: None, history_warnings=lambda row: []
        )
        with mock.patch.object(search_tree, "_loop", return_value=stub):
            ancestry = search_tree._ancestry(ledger, parent, "B")
        self.assertEqual([item["record_id"] for item in ancestry], ["old", "middle"])
        with mock.patch.object(search_tree, "_loop", return_value=stub):
            self.assertEqual(
                search_tree._ancestry(
                    SimpleNamespace(
                        measure=lambda ident: (_ for _ in ()).throw(ValueError())
                    ),
                    parent,
                    "B",
                ),
                [],
            )

    def test_card_rules_out_and_reopen_if_reach_the_reflection(self):
        card = json.loads(self.f.card.read_text(encoding="utf-8"))
        card["rules_out"] = ["widening the window keeps the guard"]
        card["reopen_if"] = "a count signal distinguishes compaction"
        self.f.card.write_text(json.dumps(card), encoding="utf-8")
        self.complete()
        tree = search_tree.build(
            self.f.ledger, self.f.base, fast="B", cards=[self.f.card]
        )
        study = next(
            study
            for family in tree["root"]["families"]
            for item in family["classes"]
            for study in item["trials"]
        )
        self.assertEqual(
            study["reflection"]["rules_out"],
            ["widening the window keeps the guard"],
        )
        self.assertEqual(
            study["reflection"]["reopen_if"],
            "a count signal distinguishes compaction",
        )

    def test_ancestry_records_a_legacy_warning_without_failing(self):
        old = {
            "record_id": "old",
            "split": "dev",
            "config_sha256": "1" * 64,
            "public_model": "public",
            "strong_model": "A",
        }
        parent = {
            **old,
            "record_id": "parent",
            "config_sha256": "2" * 64,
            "based_on": "old",
        }
        ledger = SimpleNamespace(
            measure=lambda ident: {"old": old, "parent": parent}[ident]
        )
        stub = SimpleNamespace(
            verify_evidence=lambda row: None,
            history_warnings=lambda row: (
                ["old: model_endpoint_error invalidates the measurement"]
                if row["record_id"] == "old"
                else []
            ),
        )
        with mock.patch.object(search_tree, "_loop", return_value=stub):
            ancestry = search_tree._ancestry(ledger, parent, "B")
        self.assertEqual(ancestry[0]["verification"], "warning")
        self.assertIn("model_endpoint_error", ancestry[0]["warnings"][0])

    def test_a_legacy_root_warning_does_not_block_the_tree(self):
        real = search_tree._loop()
        stub = mock.Mock(
            wraps=real, history_warnings=mock.Mock(return_value=["legacy root reason"])
        )
        with mock.patch.object(search_tree, "_loop", return_value=stub):
            tree = search_tree.build(self.f.ledger, self.f.base, fast="B")
        self.assertEqual(tree["root"]["verification"], "warning")
        self.assertEqual(tree["root"]["warnings"], ["legacy root reason"])

    def test_same_signature_classes_merge_into_one_equivalence_class(self):
        def make(class_id, representative, order):
            node = search_tree._class(
                {
                    "class_id": class_id,
                    "family": "priority",
                    "representative": representative,
                    "ordered": True,
                    "direction": "toward_fast",
                    "editable": True,
                    "source": "test",
                }
            )
            node["signature"] = ["request-1"]
            node["changed_requests"] = 1
            node["exposure_seconds"] = 0.002
            node["directions"] = {
                "toward_fast": 1,
                "toward_strong": 0,
                "other": 0,
            }
            node["trials"] = [{"order": order, "counted": True, "reward": 1.0}]
            return node

        first = make("priority:early_tool_fast:199", 199, 0)
        second = make("priority:tools:251", 251, 1)
        classes = [first, second]
        by_id = {node["class_id"]: node for node in classes}
        families = [
            {"family": "priority", "classes": [node["class_id"] for node in classes]}
        ]
        search_tree._merge_classes(classes, by_id, families)
        self.assertEqual(len(classes), 1)
        self.assertEqual(classes[0]["class_id"], "priority:early_tool_fast:199")
        self.assertEqual(
            classes[0]["aliases"],
            ["priority:early_tool_fast:199", "priority:tools:251"],
        )
        self.assertEqual(classes[0]["merged_from"], ["priority:tools:251"])
        self.assertEqual([study["order"] for study in classes[0]["trials"]], [0, 1])
        self.assertEqual(classes[0]["exposure_seconds"], 0.002)
        self.assertEqual(families[0]["classes"], ["priority:early_tool_fast:199"])

    def test_decide_cli_emits_a_receipt(self):
        result = self.f.run.cli("decide", "--parent", self.f.base, "--fast", "B")
        self.assertEqual(result["schema"], "recipe-lab-decide-v1")
        self.assertIn(
            result["receipt"]["effective_mode"],
            ("EXPLORE", "EXPLOIT", "MEASURE", "STOP"),
        )
        self.assertIn("selected", result["receipt"])

    def test_condition_predicate_and_exposure_share_one_class_id(self):
        family, class_id = search_tree._locate(
            {
                "feature": "conversation_condition",
                "decision": "fast",
                "signal": "assistant_messages",
                "present": True,
            }
        )
        self.assertEqual(family, "condition")
        self.assertEqual(class_id, "condition:fast:assistant_messages:negated")
        self.assertEqual(
            search_tree._exposure_class(
                {
                    "family": "conversation_condition",
                    "decision": "fast",
                    "signal": "assistant_messages",
                    "class": True,
                }
            ),
            class_id,
        )

    def test_directory_freezes_the_same_window_for_decide_and_propose(self):
        directory = self.f.root / "spaces"
        directory.mkdir()
        member = directory / "window.yaml"
        member.write_bytes(self.f.space.read_bytes())
        args = ["--parent", self.f.base, "--fast", "B", "--edit-space"]
        tree = self.f.run.cli("tree", *args, directory)
        lock = directory / "manifest.lock"
        lock.write_text(json.dumps(tree["evidence"]["edit_spaces"]["manifest"]))
        receipt = self.f.run.cli("decide", *args, lock)["receipt"]
        self.assertTrue(receipt["search_scope"]["pinned"])
        result = self.f.run.cli(
            "propose",
            "--base",
            self.f.base,
            "--space",
            lock,
            "--space-member",
            member.name,
            "--upper",
            8,
            "--out",
            self.f.root / "manifest-candidate.yaml",
        )
        self.assertEqual(
            result["space_sha256"], search_tree.digest(member.read_bytes())
        )
        member.write_bytes(member.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            search_tree.build(self.f.ledger, self.f.base, fast="B", edit_spaces=[lock])

    def test_priority_order_merges_repeats_even_with_partial_replay(self):
        nodes = []
        for index, (name, rank) in enumerate([("early", 319), ("late", 401)]):
            node = search_tree._class(
                {
                    "class_id": f"priority:{name}:{rank}",
                    "family": "priority",
                    "ordered": False,
                    "representative": rank,
                    "direction": "ambiguous",
                    "editable": True,
                    "source": name,
                }
            )
            node.update(partial=True, trials=[{"order": index, "counted": True}])
            nodes.append(node)
        by_id = {item["class_id"]: item for item in nodes}
        search_tree._merge_classes(
            nodes,
            by_id,
            [],
            ranks={"early": 400, "late": 320, "default": 1},
            replay=False,
        )
        self.assertEqual(len(nodes), 1)
        self.assertEqual(nodes[0]["equivalence"], "priority_order")
        self.assertEqual(len(nodes[0]["trials"]), 2)
        self.assertTrue(nodes[0]["partial"])

    def test_shared_window_bounds_keep_distinct_classes(self):
        inventory = {
            "families": {
                "trigger": {
                    "late_tool_results": {"parent_compatible": False},
                    "tool_result_window_upper": {
                        "targets": [
                            {
                                "decision": "fast",
                                "lower_signal": "started",
                                "upper_signal": "late",
                                "current_lower": 1,
                                "current_upper": 8,
                                "editable": True,
                            },
                            {
                                "decision": "slow",
                                "lower_signal": "began",
                                "upper_signal": "delayed",
                                "current_lower": 1,
                                "current_upper": 8,
                                "editable": True,
                            },
                        ],
                        "reason": None,
                    },
                },
                "binding": {"first_tool_model": {"targets": []}},
            },
            "decisions": [],
            "decision_priorities": [],
            "choice_labels": [],
            "projection_boundaries": [],
        }
        controls, _ = control_map.load()
        rows = {row["name"]: row for row in controls["families"]}
        classes, _, _ = search_tree._inventory_classes(inventory, "a", "b", rows)
        ids = [item["class_id"] for item in classes if item["family"] == "trigger"]
        self.assertEqual(
            sorted(ids),
            [
                "window:fast:started:late:1:8",
                "window:slow:began:delayed:1:8",
            ],
        )
        entry = {
            "family": "tool_result_window_upper",
            "decision": "fast",
            "signal": "late",
            "class": 8,
            "lower": 1,
        }
        self.assertEqual(
            search_tree._exposure_class(
                entry, windows=parameter_space.window_sites(inventory)
            ),
            "window:fast:started:late:1:8",
        )
        predicate = {
            "feature": "tool_results",
            "lower": 1,
            "upper": 8,
            "decision": "slow",
            "signal": "delayed",
        }
        self.assertEqual(
            search_tree._locate(predicate, parameter_space.window_sites(inventory)),
            ("trigger", "window:slow:began:delayed:1:8"),
        )

    def test_unknown_window_evidence_keeps_classes_separate(self):
        def make(class_id, representative, unknown):
            node = search_tree._class(
                {
                    "class_id": class_id,
                    "family": "trigger",
                    "representative": representative,
                    "ordered": True,
                    "direction": "toward_fast",
                    "editable": True,
                    "source": "test",
                }
            )
            node["signature"] = ["request-1"]
            node["changed_requests"] = 1
            node["exposure_seconds"] = 0.1
            node["unknown_routes"] = unknown
            return node

        classes = [
            make("window:1:5", 5, 1),
            make("window:1:8", 8, 1),
        ]
        by_id = {node["class_id"]: node for node in classes}
        families = [
            {"family": "trigger", "classes": [node["class_id"] for node in classes]}
        ]
        search_tree._merge_classes(classes, by_id, families)
        self.assertEqual(
            sorted(node["class_id"] for node in classes), ["window:1:5", "window:1:8"]
        )
        self.assertEqual([node["merged_from"] for node in classes], [[], []])

    def test_decide_never_picks_the_current_window_bound(self):
        action = test_window_action.WindowTest()
        action.setUp()
        self.addCleanup(action.doCleanups)
        tree = search_tree.build(
            self.f.ledger, self.f.base, fast="B", edit_spaces=[self.f.space]
        )
        automatic = allocator.select(tree, {"features": {}}, {"mode": "EXPLORE"})
        self.assertNotEqual(automatic["selected"]["class_id"], "window:1:3")
        self.assertIn(
            {"class_id": "window:1:3", "reason": "parent_class"}, automatic["excluded"]
        )
        # Only the frozen manifest restricts exploration to the declared upper.
        lock = self.f.space.with_name("manifest.lock")
        lock.write_text(json.dumps(tree["evidence"]["edit_spaces"]["manifest"]))
        pinned = search_tree.build(
            self.f.ledger, self.f.base, fast="B", edit_spaces=[lock]
        )
        receipt = allocator.select(pinned, {"features": {}}, {"mode": "EXPLORE"})
        self.assertEqual(receipt["selected"]["class_id"], "window:1:8")
        self.assertIn(
            {"class_id": "window:1:3", "reason": "parent_class"},
            receipt["excluded"],
        )
        apply_window(
            action.doc,
            action.space,
            public_model="public",
            config_sha256=action.base_sha,
            upper=8,
        )
        with self.assertRaises(ValueError):
            apply_window(
                action.doc,
                action.space,
                public_model="public",
                config_sha256=action.base_sha,
                upper=3,
            )

    def test_edit_space_declares_untried_window_classes(self):
        tree = search_tree.build(
            self.f.ledger, self.f.base, fast="B", edit_spaces=[self.f.space]
        )
        trigger = tree["root"]["families"][0]
        classes = {item["class_id"]: item for item in trigger["classes"]}
        self.assertIn("window:1:3", classes)
        self.assertIn("window:1:8", classes)
        self.assertTrue(classes["window:1:8"]["untried"])
        self.assertEqual(classes["window:1:8"]["source"], "declared_edit_space")
        self.assertEqual(classes["window:1:8"]["direction"], "toward_fast")

    def test_classes_without_an_observed_signature_stay_separate(self):
        def make(class_id, representative):
            return search_tree._class(
                {
                    "class_id": class_id,
                    "family": "priority",
                    "representative": representative,
                    "ordered": True,
                    "direction": "toward_fast",
                    "editable": True,
                    "source": "test",
                }
            )

        classes = [make("priority:a:1", 1), make("priority:b:2", 2)]
        by_id = {node["class_id"]: node for node in classes}
        families = [
            {"family": "priority", "classes": [node["class_id"] for node in classes]}
        ]
        search_tree._merge_classes(classes, by_id, families)
        self.assertEqual(len(classes), 2)
        self.assertEqual([node["merged_from"] for node in classes], [[], []])
        self.assertEqual(len(families[0]["classes"]), 2)

    def test_studies_are_grouped_under_the_root_recorded_in_their_card(self):
        old = {
            "record_id": "old",
            "kind": "measurement",
            "split": "dev",
            "config_sha256": "1" * 64,
            "public_model": "public",
            "strong_model": "A",
            "recipe": "r",
            "cases": {},
        }
        parent = {
            **old,
            "record_id": "parent",
            "config_sha256": "2" * 64,
            "based_on": "old",
        }
        rows = {"old": old, "parent": parent}
        ledger = SimpleNamespace(
            measure=lambda ident: rows[ident],
            path=Path(self.f.root) / "ledger.jsonl",
        )
        inventory = {
            "recipe": "r",
            "families": {
                "trigger": {
                    "late_tool_results": {"parent_compatible": False},
                    "tool_result_window_upper": {"targets": [], "reason": "none"},
                },
                "binding": {"first_tool_model": {"targets": []}},
            },
            "decisions": [{"name": "fast", "models": ["A"], "priority": 100}],
            "decision_priorities": [
                {
                    "decision": "fast",
                    "editable": True,
                    "classes": [{"priority": 100}, {"priority": 200}],
                }
            ],
            "choice_labels": [],
            "projection_boundaries": [],
        }
        summaries = {
            "old-card.json": {
                "study": "s-old",
                "parent": "old",
                "card_sha256": "a" * 64,
                "decision": "revise",
                "complete": True,
                "guard_task": "g",
                "target_task": "t",
                "candidate_sha256": "b" * 64,
                "prediction": "p",
                "hypotheses": ["h1", "h2"],
                "cost": {"spent_episodes": 1, "invalid_attempts": 0},
                "by_task": {},
                "reason": "",
                "reopen_when": "r",
                "action": {
                    "predicate": {"feature": "tool_results", "lower": 1, "upper": 8}
                },
            },
            "new-card.json": None,
        }
        summaries["new-card.json"] = {
            **summaries["old-card.json"],
            "study": "s-new",
            "parent": "parent",
        }
        raw_space = json.dumps(
            {"action": "decision_priority", "decision": "fast"}
        ).encode("utf-8")
        (Path(self.f.root) / "space.json").write_bytes(raw_space)
        summaries["native-card.json"] = {
            **summaries["new-card.json"],
            "study": "s-native",
            "action": {
                "predicate": None,
                "candidate": f"edit-{search_tree.digest(raw_space)[:12]}-200",
            },
        }
        card_bodies = {"native-card.json": {"space": "space.json"}}
        paths = []
        for name in summaries:
            path = Path(self.f.root) / name
            path.write_text(json.dumps(card_bodies.get(name, {})), encoding="utf-8")
            paths.append(path)
        stub = SimpleNamespace(
            verify=lambda row: None,
            verify_evidence=lambda row: None,
            history_warnings=lambda row: [],
            released_assignments=lambda ledger, paths: set(),
            check_visible=lambda rows, released: None,
            baseline_config=lambda row: {},
        )
        with (
            mock.patch.object(search_tree, "_loop", return_value=stub),
            mock.patch.object(
                search_tree.exposure, "automatic_spaces", return_value=[]
            ),
            mock.patch.object(
                search_tree, "build_space", return_value={"inventory": inventory}
            ),
            mock.patch.object(
                search_tree.decision_summary,
                "summarize",
                side_effect=lambda ledger, path: summaries[path.name],
            ),
        ):
            tree = search_tree.build(ledger, "parent", fast="B", cards=paths)
        ancestry = tree["root"]["ancestry"]
        self.assertEqual([item["record_id"] for item in ancestry], ["old"])
        self.assertEqual([item["study"] for item in ancestry[0]["studies"]], ["s-old"])
        self.assertEqual(ancestry[0]["stats"]["n"], 1)
        self.assertEqual(tree["root"]["stats"]["n"], 2)
        window = next(
            item
            for item in tree["root"]["families"][0]["classes"]
            if item["class_id"] == "window:1:8"
        )
        self.assertEqual([item["study"] for item in window["trials"]], ["s-new"])
        native = next(
            item
            for family in tree["root"]["families"]
            for item in family["classes"]
            if item["class_id"] == "priority:fast:200"
        )
        self.assertEqual([item["study"] for item in native["trials"]], ["s-native"])

        packet_path = Path(self.f.root) / "packet.json"
        packet_path.write_text(
            json.dumps(
                {
                    "schema": "recipe-lab-signal-evidence-v1",
                    "requests": [],
                }
            ),
            encoding="utf-8",
        )
        annotated = {
            "packet_sha256": "d" * 64,
            "parent_diagnostics": {"status": "insufficient_evidence"},
            "rows": 2,
            "evaluated_requests": 2,
            "parent_mismatches": 0,
            "unknown_conditions": {},
            "entries": [
                {
                    "family": "decision_priority",
                    "decision": "fast",
                    "class": 100,
                    "changed_requests": 0,
                    "signature": [],
                    "exposure_seconds": 0.0,
                    "directions": {"toward_fast": 0, "toward_strong": 0, "other": 0},
                },
                {
                    "family": "decision_priority",
                    "decision": "fast",
                    "class": 200,
                    "changed_requests": 2,
                    "signature": ["r1", "r2"],
                    "exposure_seconds": 1.5,
                    "directions": {"toward_fast": 0, "toward_strong": 2, "other": 0},
                },
            ],
        }
        with (
            mock.patch.object(
                search_tree.exposure, "automatic_spaces", return_value=[]
            ),
            mock.patch.object(search_tree, "_loop", return_value=stub),
            mock.patch.object(
                search_tree, "build_space", return_value={"inventory": inventory}
            ),
            mock.patch.object(
                search_tree.decision_summary,
                "summarize",
                side_effect=lambda ledger, path: summaries[path.name],
            ),
            mock.patch.object(search_tree.exposure, "annotate", return_value=annotated),
        ):
            enriched = search_tree.build(
                ledger,
                "parent",
                fast="B",
                cards=paths,
                signal_evidence=packet_path,
            )
        excluded = {
            item["class_id"]: item for item in enriched["root"]["excluded_classes"]
        }
        self.assertFalse(enriched["evidence"]["exposure"]["sufficient"])
        self.assertNotIn("priority:fast:100", excluded)
        kept = next(
            item
            for family in enriched["root"]["families"]
            for item in family["classes"]
            if item["class_id"] == "priority:fast:200"
        )
        self.assertEqual(kept["signature"], ["r1", "r2"])
        self.assertEqual(kept["exposure_seconds"], 1.5)
        self.assertEqual(enriched["evidence"]["signal_evidence_sha256"], "d" * 64)
        self.assertEqual(
            enriched["evidence"]["parent_diagnostics"], annotated["parent_diagnostics"]
        )

    def test_insufficient_evidence_is_rejected(self):
        tree = {
            "evidence": {
                "exposure": {
                    "sufficient": False,
                    "insufficient_reason": "parent measurement contributes no request scope",
                }
            }
        }
        with self.assertRaises(ValueError):
            search_tree.require_sufficient_evidence(tree)
        search_tree.require_sufficient_evidence(
            {"evidence": {"exposure": {"sufficient": True}}}
        )
        search_tree.require_sufficient_evidence({"evidence": {}})

    def test_sufficiency_requires_parent_scope_and_enough_coverage(self):
        def check(**overrides):
            values = {
                "parent_requests": 5,
                "parent_rows": 5,
                "scope_requests": 30,
                "rows": 30,
                "mismatches": 0,
                "evaluated": 30,
            }
            values.update(overrides)
            return search_tree._exposure_sufficiency(**values)

        self.assertFalse(check(parent_requests=0)[0])
        self.assertFalse(check(parent_rows=0, rows=25, evaluated=25)[0])
        self.assertTrue(check(parent_rows=4, rows=29, evaluated=29)[0])
        self.assertFalse(check(rows=6, evaluated=6)[0])
        self.assertFalse(check(mismatches=2, evaluated=28)[0])
        self.assertFalse(check(evaluated=3)[0])
        self.assertTrue(check()[0])

    def test_cli_requires_fast(self):
        with self.assertRaises(SystemExit):
            loop.main(
                [
                    "--workspace",
                    str(self.f.run.workspace),
                    "tree",
                    "--parent",
                    self.f.base,
                ]
            )
