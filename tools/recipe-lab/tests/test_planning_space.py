"""Exercise P2 on guarded two-model parents, historical references, and complex recipes."""

import copy
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from recipe_lab.actions.window_action import apply_window
from recipe_lab.core.loop_evidence import digest
from recipe_lab.planning import planning_space
from recipe_lab.planning.planner import inventory_for
from recipe_lab.planning.planning_space import (
    build_space,
    extract_candidate,
    extract_reference,
    native_edits,
    render_handoff,
)

ARGS = {"public_model": "public", "strong": "a", "fast": "b"}


def parent():
    providers = [
        {
            "name": alias,
            "provider_model_id": ident,
            "capabilities": ["chat", "tools"],
            "context_window_size": 131072,
            "max_output_tokens": 32768,
            "backend_refs": [{"endpoint": "DO-NOT-PRINT", "auth": "SECRET"}],
        }
        for alias, ident in (("a", "GLM-5.3"), ("b", "Qwen/Qwen3.5-35B-A3B"))
    ]
    return {
        "version": "v0.5",
        "providers": {"models": providers},
        "entrypoints": [{"model_names": ["public"], "recipe": "work"}],
        "recipes": [
            {
                "name": "work",
                "strategy": "priority",
                "candidate_requirements": {
                    "context": "known_limits",
                    "capabilities": "declared",
                },
                "signals": {},
                "decisions": [
                    {
                        "name": "default",
                        "priority": 10,
                        "algorithm": {"type": "static"},
                        "modelRefs": [{"model": "a"}],
                        "reliability": {"total_timeout": "0s"},
                        "adaptations": {"adaptation": {"candidate_set": "decision"}},
                    }
                ],
            },
            {"name": "sibling", "decisions": []},
        ],
    }


class PlanningSpaceTest(unittest.TestCase):
    def test_planner_uses_routing_reference_metadata_without_a_specific_case(self):
        doc = parent()
        with patch(
            "recipe_lab.planning.planning_space.load_cases",
            return_value=[{"id": "observation"}],
        ):
            space = build_space(doc, **ARGS)
        self.assertEqual([c["id"] for c in space["candidates"]], ["parent"])
        self.assertEqual(space["historical_references"], [])
        ref = {
            "id": "office-followup",
            "strong_ids": ["writer"],
            "fast_ids": ["editor"],
            "feature": "tool_results",
            "lower": 2,
            "required_overrides": [],
        }
        for card, model_id in zip(
            doc["providers"]["models"], ["writer", "editor"], strict=True
        ):
            card["provider_model_id"] = model_id
        with patch(
            "recipe_lab.planning.planning_space.load_cases",
            return_value=[{"id": "documents", "routing_references": [ref]}],
        ):
            space = build_space(doc, **ARGS)
        self.assertEqual(space["candidates"][1]["id"], "office-followup")
        self.assertEqual(space["candidates"][1]["source"], "documents")

    def test_casebook_is_pair_specific_and_renders_only_target_branch(self):
        doc = parent()
        original = copy.deepcopy(doc)
        plan = build_space(doc, **ARGS)
        self.assertEqual([c["id"] for c in plan["candidates"]], ["parent", "e7b-35b"])
        self.assertEqual(
            plan["candidates"][1]["predicate"],
            {"feature": "tool_results", "lower": 30, "upper": None},
        )
        self.assertNotIn("SECRET", json.dumps(plan))
        self.assertNotIn("DO-NOT-PRINT", json.dumps(plan))
        changed = render_handoff(doc, **ARGS, threshold=30)
        self.assertEqual(doc, original)
        self.assertEqual(changed["recipes"][1], doc["recipes"][1])
        branch, default = changed["recipes"][0]["decisions"]
        self.assertEqual(default, doc["recipes"][0]["decisions"][0])
        self.assertEqual(branch["reliability"], default["reliability"])
        self.assertEqual(branch["adaptations"], default["adaptations"])
        self.assertEqual(branch["modelRefs"], [{"model": "b"}, {"model": "a"}])
        self.assertEqual(extract_candidate(changed, **ARGS)["kind"], "count_handoff")

    def test_unknown_identity_requires_explicit_reference_and_9b_needs_its_guard(self):
        doc = parent()
        cards = doc["providers"]["models"]
        cards[1]["provider_model_id"] = "qwen35-small"
        report = build_space(doc, **ARGS)
        self.assertEqual(len(report["candidates"]), 1)
        self.assertFalse(
            any(r["model_pair_match"] for r in report["historical_references"])
        )
        cards[0]["provider_model_id"] = "deepseek-v4-flash"
        cards[1]["provider_model_id"] = "qwen3.5-9b"
        report = build_space(doc, **ARGS)
        refs = [r for r in report["historical_references"] if r["model_pair_match"]]
        self.assertEqual([(r["lower"], r["renderable"]) for r in refs], [(35, False)])
        self.assertIn("long_context", refs[0]["reason"])

    def test_roles_and_bounds_from_the_declared_rule(self):
        doc = render_handoff(parent(), **ARGS, threshold=25)
        recipe = doc["recipes"][0]
        signal = recipe["signals"]["conversation"][0]
        signal["feature"]["source"] = {"type": "message"}
        signal["predicate"] = {"gte": 25, "lte": 32}
        self.assertEqual(
            extract_candidate(doc, **ARGS)["predicate"],
            {"feature": "all_messages", "lower": 25, "upper": 32},
        )
        signal["feature"]["source"]["role"] = "assistant"
        self.assertEqual(extract_candidate(doc, **ARGS)["kind"], "requires_probe")

    def test_migration_extracts_only_a_dominant_reference_predicate(self):
        doc = render_handoff(parent(), **ARGS, threshold=30)
        r = doc["recipes"][0]
        del r["candidate_requirements"]
        protected = dict(
            r["decisions"][1],
            name="analysis",
            priority=1,
            rules={
                "operator": "OR",
                "conditions": [{"type": "systemone", "name": "analysis"}],
            },
        )
        r["decisions"].append(protected)
        self.assertEqual(extract_candidate(doc, **ARGS)["kind"], "requires_probe")
        self.assertEqual(extract_reference(doc, **ARGS)["predicate"]["lower"], 30)
        protected["priority"] = 999
        self.assertEqual(extract_reference(doc, **ARGS)["kind"], "requires_probe")

    def test_render_rejects_protected_partial_and_shared_parents(self):
        for change in (
            lambda r: r["decisions"][0].update(action={"type": "route"}),
            lambda r: r["decisions"][0].update(plugins=[{"type": "allowlist"}]),
            lambda r: r["candidate_requirements"].pop("context"),
            lambda r: r["decisions"][0].update(adaptations={"unexpected": {}}),
        ):
            doc = parent()
            change(doc["recipes"][0])
            with self.assertRaises(ValueError):
                render_handoff(doc, **ARGS, threshold=30)
        doc = parent()
        doc["entrypoints"].append({**doc["entrypoints"][0], "model_names": ["shared"]})
        with self.assertRaises(ValueError):
            render_handoff(doc, **ARGS, threshold=30)

    def test_complex_decisions_remain_visible_without_reporting_a_fake_replay(self):
        doc = parent()
        recipe = doc["recipes"][0]
        recipe["decisions"].insert(
            0,
            {
                "name": "depth",
                "priority": 300,
                "algorithm": {"type": "static"},
                "rules": {
                    "operator": "OR",
                    "conditions": [{"type": "systemone", "name": "depth"}],
                },
                "modelRefs": [{"model": "a"}],
                "plugins": [
                    {
                        "type": "request_params",
                        "configuration": {
                            "default_max_tokens": 8192,
                            "secret": "SECRET",
                        },
                    }
                ],
            },
        )
        report = build_space(doc, **ARGS)
        self.assertEqual(report["candidates"][0]["kind"], "requires_probe")
        depth = report["inventory"]["decisions"][0]
        self.assertEqual(
            depth["dependencies"], [{"type": "systemone", "name": "depth"}]
        )
        self.assertEqual(depth["generation"], [{"default_max_tokens": 8192}])
        self.assertNotIn("SECRET", json.dumps(report))

    def test_native_edit_shapes_are_found_on_this_parent(self):
        doc = parent()
        recipe = doc["recipes"][0]
        default = recipe["decisions"][0]

        def leaf(name):
            return {"type": "conversation", "name": name}

        def no(name):
            return {"operator": "NOT", "conditions": [leaf(name)]}

        def counted(name, source, threshold):
            return {
                "name": name,
                "feature": {"type": "count", "source": source},
                "predicate": {"gte": threshold},
            }

        recipe["signals"] = {
            "conversation": [
                counted("lo", {"type": "assistant_tool_cycle"}, 1),
                counted("hi", {"type": "assistant_tool_cycle"}, 4),
                counted("offered", {"type": "tool_definition"}, 1),
                counted("past", {"type": "message", "role": "assistant"}, 1),
                {
                    "name": "off",
                    "feature": {
                        "type": "exists",
                        "source": {"type": "tool_choice_none"},
                    },
                },
            ]
        }
        recipe["decisions"] = [
            {
                **default,
                "name": "window",
                "rules": {"operator": "AND", "conditions": [leaf("lo"), no("hi")]},
            },
            {
                **default,
                "name": "open",
                "rules": {
                    "operator": "AND",
                    "on_unknown": "no_match",
                    "conditions": [leaf("offered"), no("off"), no("past")],
                },
            },
            default,
        ]
        families = build_space(doc, **ARGS)["inventory"]["families"]
        [window] = families["trigger"]["tool_result_window_upper"]["targets"]
        self.assertEqual((window["current_lower"], window["current_upper"]), (1, 3))
        [opening] = families["binding"]["first_tool_model"]["targets"]
        self.assertEqual(opening["current_model"], "a")
        self.assertTrue(opening["editable"])
        self.assertFalse(families["trigger"]["late_tool_results"]["parent_compatible"])
        spec = {
            **{
                k: opening[k]
                for k in (
                    "public_model",
                    "recipe",
                    "decision",
                    "tools_signal",
                    "disabled_signal",
                    "assistant_signal",
                    "allowed_models",
                )
            },
            "action": "first_tool_model",
            "schema": "recipe-lab-first-tool-space-v1",
            "base_config_sha256": "a" * 64,
        }
        [(descriptor, changed)] = native_edits(
            doc, json.dumps(spec).encode(), base_sha="a" * 64, **ARGS
        )
        self.assertEqual(descriptor["kind"], "requires_probe")
        self.assertEqual(descriptor["edit"]["after_model"], "b")
        self.assertEqual(
            changed["recipes"][0]["decisions"][1]["modelRefs"], [{"model": "b"}]
        )
        self.assertEqual(recipe["decisions"][1]["modelRefs"], [{"model": "a"}])
        recipe["decisions"][1]["rules"]["conditions"].pop(1)
        self.assertEqual(
            build_space(doc, **ARGS)["inventory"]["families"]["binding"][
                "first_tool_model"
            ]["targets"],
            [],
        )
        with self.assertRaises(ValueError):
            native_edits(doc, json.dumps(spec).encode(), base_sha="a" * 64, **ARGS)

    def test_generation_and_reliability_are_attributed_from_receipts(self):
        space = build_space(parent(), **ARGS)
        families = space["inventory"]["families"]
        for name in ("generation", "reliability"):
            self.assertEqual(families[name]["status"], "attributed_from_receipts")
            self.assertTrue(families[name]["read_by"].startswith("measurements[]"))
        evidence = (
            families["generation"]["evidence"] + families["reliability"]["evidence"]
        )
        self.assertEqual(
            sorted(evidence),
            [
                "completed",
                "effective_max_tokens",
                "explicit_override",
                "reasoning_effort",
                "ttfb_ms",
            ],
        )
        self.assertNotIn(
            {"generation", "reliability"},
            {row["family"] for row in space["unsupported_reasons"]},
        )

    def test_declared_window_domain_scored_only_on_newly_affected_calls(self):
        doc = render_handoff(parent(), **ARGS, threshold=1)
        r = doc["recipes"][0]
        sig = r["signals"]["conversation"][0]
        r["signals"]["conversation"].append(
            {**sig, "name": "end", "predicate": {"gte": 4}}
        )
        rule = {
            "operator": "NOT",
            "conditions": [{"type": "conversation", "name": "end"}],
        }
        r["decisions"][0]["rules"]["conditions"].append(rule)
        space = {
            "schema": "recipe-lab-window-space-v1",
            "action": "tool_result_window_upper",
            "base_config_sha256": "b" * 64,
            "public_model": "public",
            "recipe": "work",
            "decision": "lab_late_fast",
            "lower_signal": sig["name"],
            "upper_signal": "end",
            "allowed_upper": [2, 3, 8],
        }
        raw = json.dumps(space).encode()
        pair = native_edits(doc, raw, base_sha="b" * 64, **ARGS)
        self.assertEqual(len(pair), 2)
        (down, _), (up, child) = pair
        self.assertEqual(
            up["predicate"], {"feature": "tool_results", "lower": 4, "upper": 8}
        )
        self.assertEqual(up["predicate_scope"], "changed_window_only")
        self.assertEqual(down["change_direction"], "narrow")
        self.assertEqual(down["kind"], "requires_probe")
        self.assertEqual(
            child,
            apply_window(
                doc, space, public_model="public", config_sha256="b" * 64, upper=8
            )[0],
        )
        with self.assertRaises(ValueError):
            native_edits(doc, raw, base_sha="a" * 64, **ARGS)
        other = {**r["decisions"][1], "priority": 999, "name": "higher"}
        r["decisions"].append(other)
        (_, _), (overridden, _) = native_edits(doc, raw, base_sha="b" * 64, **ARGS)
        self.assertEqual(overridden["kind"], "requires_probe")


def test_rendered_reference_requires_probe_keeps_a_configuration():
    doc = balance_like()
    reference = {
        "id": "multi",
        "feature": "tool_results",
        "lower": 2,
        "upper": None,
        "strong_ids": ["planning-strong"],
        "fast_ids": ["planning-fast"],
        "required_overrides": [],
    }
    case = {"id": "case", "routing_references": [reference]}
    with patch.object(planning_space, "load_cases", return_value=[case]):
        rendered_configs = {}
        space = planning_space.build_space(doc, rendered=rendered_configs, **ARGS)
        candidate = next(item for item in space["candidates"] if item["id"] == "multi")
        assert candidate["kind"] == "requires_probe"
        assert "multi" in rendered_configs
        args = SimpleNamespace(
            fast="b",
            edit_space=[],
            reference=[],
            reference_entry=[],
            reference_library=None,
            anchor=None,
            anchor_entry=None,
            anchor_models=None,
        )
        inventory, _ = inventory_for(doc, "a" * 64, "public", "a", args)
    materialized = next(
        item for item in inventory["candidates"] if item["id"] == "multi"
    )
    assert materialized["candidate_sha256"] == digest(
        rendered_configs["multi"].encode("utf-8")
    )


def balance_like():
    """A compact official-Balance shape: many lanes, projections and a nested tool scope."""
    providers = [
        {
            "name": alias,
            "provider_model_id": ident,
            "capabilities": ["chat", "tools"],
            "context_window_size": 131072,
            "max_output_tokens": 32768,
        }
        for alias, ident in (("a", "planning-strong"), ("b", "planning-fast"))
    ]

    def lane(name, priority, models, rules, **extra):
        return {
            "name": name,
            "priority": priority,
            "algorithm": {"type": "static", "minimum_candidates": 1},
            "modelRefs": [{"model": model} for model in models],
            "adaptations": {"adaptation": {"candidate_set": "decision"}},
            "plugins": [
                {
                    "type": "request_params",
                    "configuration": {"default_max_tokens": 4096},
                }
            ],
            **({"rules": rules} if rules is not None else {}),
            **extra,
        }

    ref = lambda name: {"type": "conversation", "name": name}  # noqa: E731
    no = lambda name: {"operator": "NOT", "conditions": [ref(name)]}  # noqa: E731
    return {
        "version": "v0.5",
        "providers": {"models": providers},
        "entrypoints": [{"model_names": ["public"], "recipe": "balance"}],
        "recipes": [
            {
                "name": "balance",
                "description": "planning fixture",
                "strategy": "priority",
                "candidate_requirements": {
                    "capabilities": "declared",
                    "context": "known_limits",
                },
                "signals": {
                    "conversation": [
                        {
                            "name": "has_tools",
                            "feature": {
                                "type": "exists",
                                "source": {"type": "tool_definition"},
                            },
                        },
                        {
                            "name": "tool_disabled",
                            "feature": {
                                "type": "exists",
                                "source": {"type": "tool_choice_none"},
                            },
                        },
                        {
                            "name": "tool_loop",
                            "feature": {
                                "type": "exists",
                                "source": {"type": "active_tool_loop"},
                            },
                        },
                        {
                            "name": "has_prior_answer",
                            "feature": {
                                "type": "exists",
                                "source": {"type": "message", "role": "assistant"},
                            },
                        },
                    ],
                    "systemone": [
                        {
                            "name": "task",
                            "question": {
                                "type": "choice",
                                "choices": [
                                    {"key": key}
                                    for key in (
                                        "chat",
                                        "writing",
                                        "code",
                                        "stem",
                                        "facts",
                                        "analysis",
                                        "agentic",
                                        "document",
                                    )
                                ],
                            },
                        },
                        {
                            "name": "difficulty",
                            "question": {"type": "score", "levels": []},
                            "predicate": {"gte": 2},
                        },
                        {
                            "name": "precise_facts",
                            "question": {"type": "noul", "choices": []},
                            "predicate": {"gte": 0.8},
                        },
                        {
                            "name": "correction",
                            "question": {"type": "noul", "choices": []},
                            "predicate": {"gte": 0.6},
                        },
                    ],
                },
                "projections": {
                    "scores": [
                        {
                            "name": "effort_score",
                            "method": "weighted_sum",
                            "inputs": [
                                {
                                    "type": "systemone",
                                    "name": "difficulty",
                                    "weight": 0.3,
                                    "value_source": "raw",
                                }
                            ],
                        }
                    ],
                    "mappings": [
                        {
                            "name": "effort",
                            "source": "effort_score",
                            "method": "threshold_bands",
                            "outputs": [
                                {"name": "effort_off", "lt": 0.4},
                                {"name": "effort_medium", "gte": 0.4, "lt": 0.675},
                                {"name": "effort_high", "gte": 0.675, "lt": 1.15},
                                {"name": "effort_max", "gte": 1.15},
                            ],
                        }
                    ],
                },
                "decisions": [
                    lane(
                        "recovery",
                        800,
                        ["a"],
                        {
                            "operator": "AND",
                            "on_unknown": "no_match",
                            "conditions": [
                                ref("has_prior_answer"),
                                no("tool_loop"),
                                {"type": "systemone", "name": "correction"},
                            ],
                        },
                    ),
                    lane(
                        "agentic",
                        700,
                        ["a"],
                        {
                            "operator": "OR",
                            "on_unknown": "no_match",
                            "conditions": [
                                ref("tool_loop"),
                                {
                                    "operator": "AND",
                                    "conditions": [
                                        ref("has_tools"),
                                        no("tool_disabled"),
                                        {
                                            "operator": "OR",
                                            "conditions": [
                                                {
                                                    "type": "systemone",
                                                    "name": "task",
                                                    "label": "agentic",
                                                },
                                                {
                                                    "type": "systemone",
                                                    "name": "precise_facts",
                                                },
                                            ],
                                        },
                                    ],
                                },
                            ],
                        },
                    ),
                    lane(
                        "facts",
                        600,
                        ["a"],
                        {
                            "operator": "AND",
                            "on_unknown": "no_match",
                            "conditions": [
                                {"type": "systemone", "name": "precise_facts"},
                                {
                                    "operator": "OR",
                                    "conditions": [
                                        {
                                            "type": "systemone",
                                            "name": "task",
                                            "label": label,
                                        }
                                        for label in ("facts", "analysis", "writing")
                                    ],
                                },
                                {"type": "projection", "name": "effort_high"},
                            ],
                        },
                    ),
                    lane("fast", 100, ["b"], None),
                ],
            }
        ],
    }


class GeneralTemplateTest(unittest.TestCase):
    def test_direct_and_guard_targets_are_reported_for_a_multi_lane_template(self):
        doc = balance_like()
        inventory = build_space(doc, **ARGS)["inventory"]
        self.assertTrue(inventory["supported"])
        self.assertEqual(
            [(s["signal"], s["shape"]) for s in inventory["semantic_thresholds"]],
            [("correction", "direct_predicate")],
        )
        [direct] = inventory["semantic_thresholds"]
        self.assertFalse(direct["editable"])
        self.assertIn("observed confidence scores", direct["reason"])
        self.assertTrue(
            inventory["families"]["trigger"]["late_tool_results"]["parent_compatible"]
        )
        window = inventory["families"]["trigger"]["tool_result_window_upper"]
        self.assertEqual(window["targets"], [])
        self.assertIn("assistant_tool_cycle", window["reason"])
        [opening] = inventory["families"]["binding"]["first_tool_model"]["targets"]
        self.assertEqual(opening["decision"], "agentic")
        self.assertEqual(opening["tools_signal"], "has_tools")
        self.assertEqual(opening["disabled_signal"], "tool_disabled")
        self.assertIsNone(opening["assistant_signal"])
        self.assertEqual(opening["scope"], "all requests matching this decision")

    def test_direct_semantic_target_alone_is_not_supported(self):
        doc = parent()
        recipe = doc["recipes"][0]
        recipe["signals"] = {
            "systemone": [
                {
                    "name": "confidence",
                    "question": {"type": "noul"},
                    "predicate": {"gte": 0.5},
                }
            ]
        }
        recipe["decisions"] = [
            {
                "name": "strong",
                "priority": 20,
                "algorithm": {"type": "static"},
                "modelRefs": [{"model": "a"}],
                "rules": {
                    "operator": "AND",
                    "conditions": [{"type": "systemone", "name": "confidence"}],
                },
            },
            {
                "name": "default",
                "priority": 10,
                "algorithm": {"type": "static"},
                "modelRefs": [{"model": "c"}],
            },
        ]
        space = build_space(doc, **ARGS)
        self.assertFalse(space["supported"])
        self.assertEqual(
            space["inventory"]["families"]["semantic"]["status"],
            "no_supported_parent_shape",
        )
        [site] = space["inventory"]["semantic_thresholds"]
        self.assertFalse(site["editable"])
        reason = next(
            row["reason"]
            for row in space["unsupported_reasons"]
            if row["target"] == "semantic_threshold"
        )
        self.assertIn("signal-evidence scores", reason)

    def test_structural_families_enumerate_at_least_two_classes(self):
        doc = balance_like()
        inventory = build_space(doc, **ARGS)["inventory"]
        priority = inventory["decision_priorities"]
        self.assertEqual(
            {target["decision"] for target in priority},
            {"recovery", "agentic", "facts"},
        )
        self.assertTrue(any(len(target["classes"]) >= 2 for target in priority))
        choices = inventory["choice_labels"]
        self.assertEqual(
            {
                (target["decision"], target["signal"], target["current_label"])
                for target in choices
            },
            {
                ("agentic", "task", "agentic"),
                ("facts", "task", "facts"),
                ("facts", "task", "analysis"),
                ("facts", "task", "writing"),
            },
        )
        self.assertTrue(all(len(target["classes"]) == 7 for target in choices))
        bands = inventory["projection_boundaries"]
        self.assertEqual(
            [
                (target["upper_band"], target["lower_band"], target["current"])
                for target in bands
            ],
            [
                ("effort_off", "effort_medium", 0.4),
                ("effort_medium", "effort_high", 0.675),
                ("effort_high", "effort_max", 1.15),
            ],
        )
        self.assertTrue(all(target["classes"] for target in bands))

    def test_handoff_appends_above_the_catch_all_without_dropping_existing_rules(self):
        doc = balance_like()
        original = copy.deepcopy(doc)
        changed = render_handoff(doc, **ARGS, threshold=6)
        self.assertEqual(doc, original)
        recipe = changed["recipes"][0]
        lanes = recipe["decisions"]
        self.assertEqual(
            [lane["name"] for lane in lanes],
            ["recovery", "agentic", "facts", "lab_late_fast", "fast"],
        )
        self.assertEqual(lanes[:3], original["recipes"][0]["decisions"][:3])
        self.assertEqual(lanes[-1], original["recipes"][0]["decisions"][-1])
        branch = lanes[3]
        self.assertEqual(branch["priority"], 101)
        self.assertEqual(branch["modelRefs"], [{"model": "b"}, {"model": "a"}])
        self.assertEqual(
            branch["plugins"], original["recipes"][0]["decisions"][-1]["plugins"]
        )
        self.assertEqual(
            recipe["signals"]["conversation"][:-1],
            original["recipes"][0]["signals"]["conversation"],
        )
        self.assertEqual(
            recipe["signals"]["conversation"][-1]["name"], "lab_late_tool_results"
        )

    def test_handoff_refuses_signal_or_priority_conflicts(self):
        doc = balance_like()
        recipe = doc["recipes"][0]
        recipe["signals"]["conversation"].append(
            {
                "name": "lab_late_tool_results",
                "feature": {"type": "exists", "source": {"type": "tool_loop"}},
            }
        )
        space = build_space(doc, **ARGS)
        self.assertFalse(
            space["inventory"]["families"]["trigger"]["late_tool_results"][
                "parent_compatible"
            ]
        )
        with self.assertRaises(ValueError):
            render_handoff(doc, **ARGS, threshold=6)

    def test_unsupported_parent_is_reported_at_the_top_level(self):
        doc = parent()
        del doc["recipes"][0]["candidate_requirements"]
        space = build_space(doc, **ARGS)
        self.assertFalse(space["supported"])
        self.assertEqual(
            {reason["target"] for reason in space["unsupported_reasons"]},
            {
                "late_tool_results",
                "tool_result_window_upper",
                "first_tool_model",
                "decision_priority",
                "semantic_threshold",
                "choice_label",
                "projection_boundary",
            },
        )
        self.assertFalse(space["inventory"]["supported"])

    def test_nested_count_window_is_reported_but_not_editable(self):
        doc = parent()
        recipe = doc["recipes"][0]
        recipe["signals"] = {
            "conversation": [
                {
                    "name": "lo",
                    "feature": {
                        "type": "count",
                        "source": {"type": "assistant_tool_cycle"},
                    },
                    "predicate": {"gte": 1},
                },
                {
                    "name": "hi",
                    "feature": {
                        "type": "count",
                        "source": {"type": "assistant_tool_cycle"},
                    },
                    "predicate": {"gte": 4},
                },
                {
                    "name": "loop",
                    "feature": {
                        "type": "exists",
                        "source": {"type": "active_tool_loop"},
                    },
                },
            ]
        }
        recipe["decisions"][0]["rules"] = {
            "operator": "OR",
            "conditions": [
                {
                    "operator": "AND",
                    "conditions": [
                        {"type": "conversation", "name": "lo"},
                        {
                            "operator": "NOT",
                            "conditions": [{"type": "conversation", "name": "hi"}],
                        },
                    ],
                },
                {"type": "conversation", "name": "loop"},
            ],
        }
        [target] = build_space(doc, **ARGS)["inventory"]["families"]["trigger"][
            "tool_result_window_upper"
        ]["targets"]
        self.assertEqual((target["current_lower"], target["current_upper"]), (1, 3))
        self.assertFalse(target["editable"])
        self.assertIn("nested", target["reason"])
