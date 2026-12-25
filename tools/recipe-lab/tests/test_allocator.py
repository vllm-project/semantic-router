"""Exercise the PUCT allocator, mode gating, pruning and the cap."""

import json
import unittest

from recipe_lab.search import allocator, mode_control


def cls(
    family,
    class_id,
    representative,
    *,
    ordered,
    n=0,
    reward=None,
    exposure=None,
    untried=True,
    trials=(),
    direction="toward_fast",
    parent=False,
):
    return {
        "class_id": class_id,
        "family": family,
        "representative": representative,
        "ordered": ordered,
        "direction": direction,
        "n": n,
        "reward_mean": reward,
        "exposure_seconds": exposure,
        "magnitude": exposure,
        "untried": untried,
        "changed_requests": 1 if exposure is not None else None,
        "signature": ["request-1"] if exposure is not None else None,
        "trials": list(trials),
        "parent": parent,
    }


def tree(classes):
    families = []
    for name, ordered in (("trigger", True), ("condition", False)):
        items = [item for item in classes if item["family"] == name]
        families.append({"family": name, "ordered": ordered, "classes": items})
    return {
        "root": {"record_id": "rec-parent", "families": families},
        "evidence": {"signal_evidence_sha256": None},
    }


def state():
    return {"features": {}}


def mode(name):
    return {"mode": name}


def replay_node(name, fast, strong=0, *, policy=0, renamed=0, **kwargs):
    """An edit with fully observed changes in a two-lane recipe."""
    node = cls("condition", name, "present", ordered=False, **kwargs)
    count = fast + strong + policy
    node.update(
        changed_requests=count + renamed,
        directions={
            "toward_fast": fast,
            "toward_strong": strong,
            "other": policy + renamed,
        },
        delivery={
            "model_changes": fast + strong,
            "same_model_policy_changes": policy,
            "decision_only": renamed,
            "prefix_prior": {"changed_deliveries": count},
        },
    )
    return node


def replay_tree(nodes):
    result = tree(nodes)
    result["evidence"].update(
        signal_evidence_sha256="packet",
        exposure={"sufficient": True, "rows": 100, "evaluated_requests": 100},
        correctness_headroom={"no_correctness_headroom": True},
    )
    return result


def intervention(name, group, added, *, new=1, peak=1, tokens=100, price=None):
    node = replay_node(name, 0, added)
    node["exploration_coverage"] = {
        "first_group": group,
        "new_first_tasks": new,
        "new_tasks": 0,
        "new_failed_tasks": 0,
        "new_requests": added,
        "overlap_requests": 0,
    }
    node["intervention"] = {
        "cost": {
            "added_strong_calls": added,
            "max_added_strong_per_task": peak,
            "added_strong_input_tokens": tokens,
            "fixed_usage_price_delta": price,
        }
    }
    return node


class DeliveryEvidenceTest(unittest.TestCase):
    def test_reversion_breaks_coverage_ties_before_cost_without_pruning(self):
        cheap = dict(intervention("cheap", "group", 1), config_sha256="a")
        novel = dict(intervention("novel", "group", 3), config_sha256="b")
        view = replay_tree([cheap, novel])
        changes = {
            "a": {"scope": "model", "changed": 1, "ratio": 1},
            "b": {"scope": "model", "changed": 3, "ratio": 0},
        }

        def ranked():
            return allocator.select(view, state(), mode("EXPLORE"), reversions=changes)[
                "candidates"
            ]

        previous = allocator.select(view, state(), mode("EXPLORE"))
        self.assertEqual(previous["selected"]["class_id"], "cheap")
        result = ranked()
        self.assertEqual([c["class_id"] for c in result], ["novel", "cheap"])
        self.assertEqual(result[1]["reversion"], changes["a"])
        self.assertEqual(result[1]["score"], previous["selected"]["score"])
        self.assertFalse(result[1]["exploration_tie"]["group_representative"])
        # A different priority does not need restoration evidence to compete.
        for field in ("new_first_tasks", "new_tasks", "new_failed_tasks"):
            cheap["exploration_coverage"][field] += 1
            self.assertEqual(ranked()[0]["class_id"], "cheap")
            cheap["exploration_coverage"][field] -= 1
        cheap["delivery"]["prefix_prior"].update(
            paired_deliveries=1, net_prefix_seconds=1
        )
        self.assertEqual(ranked()[0]["class_id"], "cheap")
        self.assertNotIn("reversion", ranked()[0])

    def test_missing_reversion_is_neither_novel_nor_a_penalty(self):
        a = dict(intervention("a", "x", 1), config_sha256="a")
        b = dict(intervention("b", "y", 2), config_sha256="b")
        view = replay_tree([a, b])

        def select(changes=None):
            return allocator.select(view, state(), mode("EXPLORE"), reversions=changes)

        old = select()
        self.assertEqual(old, select({}))
        known = {"scope": "model", "changed": 1, "ratio": 1}
        for unknown in (
            {},
            {"b": {"scope": "model", "changed": 0, "ratio": 0}},
            {"b": {"scope": "model", "changed": 1}},
            {"b": {"scope": "model", "changed": 1, "ratio": False}},
        ):
            result = select({"a": known, **unknown})
            self.assertEqual(result["selected"], old["selected"])
            self.assertNotIn("reversion", result["candidates"][1])
        self.assertEqual(
            select({"b": dict(known, ratio=0)})["selected"], old["selected"]
        )

    def test_first_groups_spread_exploration_without_removing_refinements(self):
        broad = intervention("long", "a", 9, new=2)
        short = intervention("short", "a", 3, new=2)
        distinct = intervention("other", "b", 4)
        old = intervention("suffix", "c", 1, new=0)
        nodes = [broad, short, distinct, old]
        view = replay_tree(nodes)
        before = json.dumps(view)
        result = allocator.select(view, state(), mode("EXPLORE"))
        self.assertEqual(json.dumps(view), before)
        ranked = result["candidates"]
        self.assertEqual(
            [item["class_id"] for item in ranked],
            ["short", "other", "suffix", "long"],
        )
        self.assertFalse(ranked[-1]["exploration_tie"]["group_representative"])
        self.assertEqual(
            allocator.select(replay_tree(nodes[::-1]), state(), mode("EXPLORE"))[
                "candidates"
            ],
            ranked,
        )
        # An actual measured time advantage outranks the entire tie.
        broad["delivery"]["prefix_prior"].update(
            paired_deliveries=9, net_prefix_seconds=1
        )
        self.assertEqual(
            allocator.select(view, state(), mode("EXPLORE"))["selected"]["class_id"],
            "long",
        )

    def test_cost_tie_uses_common_units_only_and_reports_fallback(self):
        a = intervention("concentrated", "same", 5, peak=5, tokens=None)
        b = intervention("distributed", "same", 5, peak=2)

        def first():
            return allocator.select(replay_tree([a, b]), state(), mode("EXPLORE"))[
                "candidates"
            ][0]

        self.assertEqual(first()["class_id"], "distributed")
        self.assertNotIn(
            "added_strong_input_tokens", first()["exploration_tie"]["cost_order"]
        )
        for node, amount in ((a, 1), (b, 2)):
            node["intervention"]["cost"]["fixed_usage_price_delta"] = {
                "currency": "USD",
                "added": amount,
            }
        self.assertEqual(first()["class_id"], "concentrated")
        b["intervention"]["cost"]["fixed_usage_price_delta"]["currency"] = "EUR"
        self.assertEqual(first()["class_id"], "distributed")
        del a["intervention"]
        self.assertNotIn("cost_order", first()["exploration_tie"])

    def test_raw_changed_volume_is_not_an_exploration_bonus(self):
        a = intervention("suffix", "a", 8)
        b = intervention("few", "b", 2)
        # An older receipt may lack intervention statistics.
        for item in (a, b):
            del item["intervention"]
            del item["exploration_coverage"]["first_group"]
        result = allocator.select(replay_tree([a, b]), state(), mode("EXPLORE"))
        self.assertEqual(result["selected"]["class_id"], "few")

    def test_portfolio_streak_and_completed_repeat_do_not_exhaust_other_edits(self):
        def event(key, kind="EXPLORE", status="drop", score=-1):
            return {
                "study": key,
                "candidate_sha256": key,
                "mode": kind,
                "decision": status,
                "reward": score,
                "cases": ["task"],
                "class_id": key,
            }

        def decide(events, **features):
            node = intervention("fresh", "group", 1)
            return mode_control.diagnose(
                {"features": {k: {"value": v} for k, v in features.items()}},
                events,
                tree=replay_tree([node]),
                adaptive=True,
            )

        losses = [event("a"), event("b")]
        revised = [event(str(i), status="revise", score=0) for i in range(3)]
        confirmed = [*losses, event("b", "MEASURE")]
        for history in (revised, confirmed):
            assert decide(history)["untried_coverage"]["class_id"] == "fresh"
            assert decide(history, F7=1)["mode"] == "STOP"
            assert decide(history, F4=1)["mode"] == "MEASURE"
        recovered = decide([*confirmed, event("c", status="advance", score=0)])
        assert not recovered["overrides"]

    def test_independent_intervention_beyond_first_is_the_executed_edit(self):
        suffix = intervention("suffix", "old", 1, new=0)
        fresh = intervention("other", "new", 3)
        suffix["exploration_coverage"]["new_tasks"] = 1
        view = replay_tree([suffix, fresh])
        assert (
            allocator.select(view, state(), mode("EXPLORE"))["selected"]["class_id"]
            == "suffix"
        )
        losses = [
            {"study": str(i), "mode": "EXPLORE", "decision": "revise", "reward": 0}
            for i in range(3)
        ]
        plan = mode_control.diagnose(state(), losses, tree=view, adaptive=True)
        assert plan["untried_coverage"]["class_id"] == "other"
        receipt = allocator.select(view, state(), plan)
        assert (
            receipt["selected"]["class_id"]
            == receipt["candidates"][0]["class_id"]
            == "other"
        )
        fresh["stage_exclusion"] = "previously_measured_behavior"
        assert (
            mode_control.diagnose(state(), losses, tree=view, adaptive=True)["mode"]
            == "STOP"
        )

    def test_repeat_guard_requires_a_verified_independent_candidate(self):
        history = [
            {
                "mode": "EXPLORE",
                "decision": "drop",
                "baseline_acceptance": "not_met",
                "reward": -1,
                "candidate_sha256": key * 64,
            }
            for key in ("a", "b")
        ]
        candidate = replay_node("third", 3)
        candidate["config_sha256"] = "c" * 64
        tree_view = replay_tree([candidate])

        def diagnose(**features):
            inputs = {"features": {k: {"value": v} for k, v in features.items()}}
            return mode_control.diagnose(inputs, history, tree=tree_view)["mode"]

        self.assertEqual(diagnose(), "MEASURE")
        gain = {
            "new_tasks": 0,
            "new_failed_tasks": 0,
            "new_requests": 1,
            "overlap_requests": 2,
        }
        candidate["exploration_coverage"] = gain
        self.assertEqual(diagnose(), "MEASURE")
        gain["new_first_tasks"] = 1
        self.assertEqual(diagnose(), "EXPLORE")
        gain.update(new_first_tasks=0, overlap_requests=0)
        self.assertEqual(diagnose(), "MEASURE")
        del gain["new_first_tasks"]
        gain["new_tasks"] = 1
        self.assertEqual(diagnose(), "EXPLORE")
        self.assertEqual(diagnose(F7=1), "STOP")
        self.assertEqual(diagnose(F4=1), "MEASURE")
        candidate["stage_exclusion"] = "outside_active_stage_or_previously_accepted"
        self.assertEqual(diagnose(), "MEASURE")
        del candidate["stage_exclusion"]
        candidate["partial"] = True
        self.assertEqual(diagnose(), "MEASURE")
        candidate["partial"] = False
        history[0]["candidate_sha256"] = history[1]["candidate_sha256"]
        self.assertEqual(diagnose(), "MEASURE")

    def test_marginal_task_coverage_breaks_only_unpaired_exploration_ties(self):
        narrow, broad, failed = [
            replay_node(name, n)
            for name, n in (
                ("many-calls", 50),
                ("several-tasks", 4),
                ("failed-task", 4),
            )
        ]
        for item, tasks, failures in ((narrow, 1, 1), (broad, 3, 0), (failed, 3, 1)):
            item["exploration_coverage"] = {
                "new_tasks": tasks,
                "new_failed_tasks": failures,
                "new_requests": item["changed_requests"],
                "overlap_requests": 0,
            }
        source = replay_tree([narrow, broad, failed])
        ranked = allocator.select(source, state(), mode("EXPLORE"))["candidates"]
        self.assertEqual(
            [x["class_id"] for x in ranked],
            ["failed-task", "several-tasks", "many-calls"],
        )
        self.assertEqual(
            ranked[0]["exploration_tie"]["marginal_coverage"]["new_tasks"], 3
        )
        # A real paired delta still beats any amount of unmeasured exposure.
        narrow["delivery"]["prefix_prior"].update(
            paired_deliveries=50, net_prefix_seconds=1
        )
        result = allocator.select(source, state(), mode("EXPLORE"))
        self.assertEqual(result["selected"]["class_id"], "many-calls")

    def test_quality_guidance_keeps_eligibility_and_avoids_collateral_changes(self):
        controls = replay_node("other", 8)
        repairs = []
        for name, passed, share, added in (
            ("broad", 2, 1, 24),
            ("late", 0, 0.2, 2),
            ("early", 0, 0.8, 5),
            ("costly", 0, 0.8, 8),
        ):
            node = replay_node(name, 0, added)
            node["quality_opportunity"] = {
                "passed_tasks": passed,
                "remaining_share": share,
                "gap_tasks": 1,
            }
            node["intervention"] = {"cost": {"added_strong_calls": added}}
            repairs.append(node)
        source = replay_tree([controls, *repairs])
        result = allocator.select(source, state(), mode("EXPLORE"))
        self.assertEqual(result["selected"]["class_id"], "early")
        self.assertEqual(len(result["candidates"]), 5)
        self.assertIsNone(allocator.select(source, state(), mode("STOP"))["selected"])
        repairs[2]["stage_exclusion"] = "previously_measured_behavior"
        self.assertEqual(
            allocator.select(source, state(), mode("EXPLORE"))["selected"]["class_id"],
            "costly",
        )

    def test_observed_direction_controls_bias_without_reversing_coordinates(self):
        nodes = [
            replay_node("label", 7, direction="toward_strong"),
            replay_node("remove", 7),
            replay_node("reverse", 0, 7, renamed=1),
        ]
        source = replay_tree(nodes)
        before = json.dumps(source)
        result = allocator.select(source, state(), mode("EXPLORE"))
        label, remove, reverse = result["candidates"]
        self.assertEqual(label["score"], remove["score"])
        self.assertGreater(remove["score"], reverse["score"])
        self.assertEqual(label["delivery_direction"], "toward_fast")
        self.assertEqual(reverse["delivery_direction"], "toward_strong")
        self.assertEqual(json.dumps(source), before)

    def test_non_directional_changes_and_unknown_replay_are_distinct(self):
        nodes = [
            replay_node("mixed", 1, 2),
            replay_node("rename", 0, renamed=4),
            replay_node("policy", 0, policy=3),
            replay_node("partial", 0, 2, direction="toward_strong"),
            replay_node("missing", 1),
        ]
        nodes[3]["partial"] = True
        nodes[4]["unknown_routes"] = 1
        result = allocator.select(replay_tree(nodes), state(), mode("EXPLORE"))
        self.assertIsNone(result["direction_bias"])
        self.assertEqual(
            {n["class_id"]: n["delivery_direction"] for n in result["candidates"]},
            {
                "mixed": "mixed",
                "rename": "decision_only",
                "policy": "policy_only",
                "partial": "unknown",
                "missing": "unknown",
            },
        )

    def test_missing_coverage_cannot_certify_a_direction(self):
        for missing in ({"evaluated_requests": 90}, {"scope": {"requests": 101}}):
            source = replay_tree([replay_node("small", 0, 3)])
            source["evidence"]["exposure"].update(missing)
            result = allocator.select(source, state(), mode("EXPLORE"))
            self.assertEqual(result["candidates"][0]["delivery_direction"], "unknown")
            self.assertIsNone(result["direction_bias"])

    def test_explore_spreads_equal_unmeasured_interventions(self):
        nodes = [replay_node(str(n), n) for n in (1, 2, 18, 29, 50)]
        nodes.append(replay_node("another-small", 1))
        source = replay_tree(nodes)
        first = allocator.select(source, state(), mode("EXPLORE"))
        self.assertEqual(first["selected"]["class_id"], "18")
        self.assertEqual(first["candidates"][0]["timing_evidence"], "unpaired")
        nodes[2]["n"] = 1
        second = allocator.select(source, state(), mode("EXPLORE"))
        self.assertEqual(second["selected"]["class_id"], "50")
        source["root"]["families"][1]["classes"].reverse()
        self.assertEqual(
            second["candidates"],
            allocator.select(source, state(), mode("EXPLORE"))["candidates"],
        )

    def test_unpaired_scope_uses_distinct_counts_and_reports_its_basis(self):
        nodes = [replay_node(str(n), n) for n in (1, 2, 15, 39)]
        nodes.extend(replay_node(f"extra-{k}", 1) for k in range(4))
        ranked = allocator.select(replay_tree(nodes), state(), mode("EXPLORE"))
        self.assertEqual(ranked["selected"]["class_id"], "2")
        self.assertEqual(
            ranked["candidates"][0]["exploration_tie"],
            {"median_changed_deliveries": 2},
        )
        # A partial timing pair is not a small, fully observed intervention.
        nodes[2]["delivery"]["prefix_prior"]["paired_deliveries"] = 1
        updated = allocator.select(replay_tree(nodes), state(), mode("EXPLORE"))
        partial = next(x for x in updated["candidates"] if x["class_id"] == "15")
        self.assertEqual(partial["timing_evidence"], "partial")
        self.assertNotIn("exploration_tie", partial)
        self.assertEqual(updated["candidates"][-1]["class_id"], "15")

    def test_exploit_retains_local_order_for_complete_neighbors(self):
        scored = [
            {
                **replay_node(str(n), n),
                "score": 0.1,
                "timing_evidence": "unpaired",
                "partial": False,
            }
            for n in (35, 1, 17)
        ]
        for item in scored:
            item["config_sha256"] = item["class_id"]
        allocator._rank_candidates(
            scored,
            [],
            explore=False,
            reversions={
                str(n): {"scope": "model", "changed": n, "ratio": 1 / n}
                for n in (35, 1, 17)
            },
        )
        self.assertEqual([n["class_id"] for n in scored], ["1", "17", "35"])
        self.assertTrue(all("exploration_tie" not in n for n in scored))
        self.assertTrue(all("reversion" not in n for n in scored))

    def test_ties_do_not_reward_missing_evidence_or_override_paired_timings(self):
        nodes = [replay_node(str(n), n) for n in (1, 2, 3, 4, 50)]
        nodes[2]["partial"] = True
        nodes[0]["delivery"]["prefix_prior"].update(
            paired_deliveries=1, net_prefix_seconds=0.8
        )
        result = allocator.select(replay_tree(nodes), state(), mode("EXPLORE"))
        winner = result["candidates"][0]
        self.assertEqual(winner["class_id"], "1")
        self.assertEqual(winner["timing_evidence"], "paired")
        self.assertEqual(result["candidates"][-1]["class_id"], "3")


class AllocatorTest(unittest.TestCase):
    def setUp(self):
        self.classes = [
            cls(
                "trigger",
                "window:1:3",
                3,
                ordered=True,
                n=1,
                reward=1.0,
                exposure=0.05,
                untried=False,
            ),
            cls("trigger", "window:1:8", 8, ordered=True, exposure=0.1),
            cls("trigger", "window:1:12", 12, ordered=True, exposure=0.2),
            cls(
                "condition",
                "condition:fast:assistant_messages:negated",
                "present",
                ordered=False,
                exposure=0.03,
            ),
        ]

    def test_current_value_is_a_reference_not_a_candidate(self):
        classes = [
            cls("trigger", "window:1:3", 3, ordered=True, parent=True),
            cls("trigger", "window:1:8", 8, ordered=True, exposure=0.1),
        ]
        receipt = allocator.select(tree(classes), state(), mode("EXPLORE"))
        self.assertEqual(
            [item["class_id"] for item in receipt["candidates"]], ["window:1:8"]
        )
        self.assertIn(
            {"class_id": "window:1:3", "reason": "parent_class"},
            receipt["excluded"],
        )

    def test_exploit_only_offers_adjacent_classes(self):
        receipt = allocator.select(tree(self.classes), state(), mode("EXPLOIT"))
        self.assertEqual(receipt["effective_mode"], "EXPLOIT")
        self.assertEqual(receipt["selected"]["class_id"], "window:1:8")
        self.assertEqual(
            [item["class_id"] for item in receipt["candidates"]], ["window:1:8"]
        )
        self.assertIn(
            {"class_id": "window:1:12", "reason": "not_adjacent"},
            receipt["excluded"],
        )

    def test_explore_excludes_adjacent_and_keeps_untried_unordered(self):
        receipt = allocator.select(tree(self.classes), state(), mode("EXPLORE"))
        ids = {item["class_id"] for item in receipt["candidates"]}
        self.assertNotIn("window:1:8", ids)
        self.assertIn("window:1:12", ids)
        self.assertIn("condition:fast:assistant_messages:negated", ids)

    def test_explore_refines_an_adjacent_class_when_nothing_untried_remains(self):
        classes = [
            cls(
                "trigger",
                "window:1:3",
                3,
                ordered=True,
                n=1,
                reward=0.0,
                exposure=0.05,
                untried=False,
                trials=[
                    {"decision": "revise", "counted": True, "reward": 0.0, "order": 1}
                ],
            ),
            cls("trigger", "window:1:8", 8, ordered=True, exposure=0.1),
        ]
        receipt = allocator.select(tree(classes), state(), mode("EXPLORE"))
        self.assertEqual(receipt["effective_mode"], "EXPLOIT")
        self.assertEqual(receipt["selected"]["class_id"], "window:1:8")

    def test_finished_classes_are_not_allocated_again(self):
        classes = [
            cls(
                "trigger",
                "window:1:6",
                6,
                ordered=True,
                n=1,
                reward=0.0,
                exposure=0.05,
                untried=False,
                trials=[
                    {"decision": "revise", "counted": True, "reward": 0.0, "order": 1}
                ],
            ),
            cls(
                "trigger",
                "window:1:8",
                8,
                ordered=True,
                n=1,
                reward=0.0,
                exposure=0.1,
                untried=False,
                trials=[
                    {"decision": "revise", "counted": True, "reward": 0.0, "order": 2}
                ],
            ),
        ]
        receipt = allocator.select(tree(classes), state(), mode("EXPLORE"))
        self.assertIsNone(receipt["selected"])
        self.assertEqual(
            {item["reason"] for item in receipt["excluded"]}, {"already_studied"}
        )
        self.assertEqual(receipt["search_scope"]["status"], "unconfirmed_edit_space")
        frozen = tree(classes)
        frozen["evidence"]["edit_spaces"] = {"pinned": True}
        receipt = allocator.select(frozen, state(), mode("EXPLORE"))
        self.assertEqual(
            receipt["search_scope"]["status"], "exhausted_on_declared_space"
        )
        classes[0]["partial"] = True
        receipt = allocator.select(frozen, state(), mode("EXPLORE"))
        self.assertEqual(receipt["search_scope"]["status"], "missing_replay_evidence")

    def test_insufficient_evidence_blocks_allocation(self):
        inert = cls("trigger", "window:1:12", 12, ordered=True, exposure=0.0)
        inert["changed_requests"] = 0
        classes = [cls("trigger", "window:1:8", 8, ordered=True, exposure=0.1), inert]
        incomplete = tree(classes)
        incomplete["evidence"] = {
            "signal_evidence_sha256": "a" * 64,
            "exposure": {
                "sufficient": False,
                "insufficient_reason": "parent measurement contributes no request scope",
            },
        }
        receipt = allocator.select(incomplete, state(), mode("EXPLORE"))
        self.assertIsNone(receipt["selected"])
        self.assertEqual(receipt["blocked"], "insufficient_evidence")
        self.assertIn(
            {"class_id": "window:1:12", "reason": "insufficient_evidence"},
            receipt["excluded"],
        )

    def test_window_state_is_reported_as_unknown_and_never_inert(self):
        item = cls("trigger", "window:1:8", 8, ordered=True, exposure=None)
        item.update(reason="native_session_policy", unknown_routes=2, partial=True)
        evidence = tree([item])
        evidence["evidence"].update(
            signal_evidence_sha256="a" * 64,
            exposure={"sufficient": False, "insufficient_reason": item["reason"]},
        )
        receipt = allocator.select(evidence, state(), mode("EXPLORE"))
        self.assertIsNone(receipt["selected"])
        self.assertEqual(receipt["evidence_reason"], item["reason"])
        self.assertIn(
            {"class_id": "window:1:8", "reason": item["reason"]}, receipt["excluded"]
        )

    def test_unrecorded_exposure_is_not_a_candidate(self):
        unrecorded = [
            cls("trigger", "window:1:8", 8, ordered=True, exposure=None),
            cls(
                "condition",
                "condition:fast:assistant_messages:negated",
                "present",
                ordered=False,
                exposure=None,
            ),
        ]
        evidence = tree(unrecorded)
        evidence["evidence"]["signal_evidence_sha256"] = "a" * 64
        receipt = allocator.select(evidence, state(), mode("EXPLORE"))
        self.assertIsNone(receipt["selected"])
        self.assertIn(
            {"class_id": "window:1:8", "reason": "behavior_not_recorded"},
            receipt["excluded"],
        )
        self.assertIn(
            {
                "class_id": "condition:fast:assistant_messages:negated",
                "reason": "condition_signal_not_recorded",
            },
            receipt["excluded"],
        )

    def test_mechanism_pruning_downweights_instead_of_hiding(self):
        classes = [
            cls(
                "trigger",
                "window:1:3",
                3,
                ordered=True,
                n=1,
                reward=-1.0,
                exposure=0.05,
                untried=False,
                trials=[
                    {
                        "decision": "drop",
                        "guard_regressed": True,
                        "mechanism": "post_compaction_count_drop",
                        "counted": True,
                        "reward": -1.0,
                        "order": 1,
                    }
                ],
            ),
            cls("trigger", "window:1:8", 8, ordered=True, exposure=0.1),
            cls("trigger", "window:1:12", 12, ordered=True, exposure=0.2),
        ]
        receipt = allocator.select(tree(classes), state(), mode("EXPLOIT"))
        self.assertEqual(
            [item["class_id"] for item in receipt["candidates"]], ["window:1:8"]
        )
        self.assertEqual(
            {item["class_id"] for item in receipt["pruning"]},
            {"window:1:8", "window:1:12"},
        )
        candidate = receipt["candidates"][0]
        self.assertAlmostEqual(candidate["P_evidence"], 0.2)
        self.assertAlmostEqual(
            candidate["P_eff"], round(0.5 * candidate["P_evidence"] + 0.5, 6)
        )

    def test_a_proven_aggressive_class_lifts_the_pruning(self):
        classes = [
            cls(
                "trigger",
                "window:1:8",
                8,
                ordered=True,
                n=1,
                reward=-1.0,
                exposure=0.1,
                untried=False,
                trials=[
                    {
                        "decision": "drop",
                        "guard_regressed": True,
                        "mechanism": "trajectory_lengthened",
                        "counted": True,
                        "reward": -1.0,
                        "order": 1,
                    }
                ],
            ),
            cls(
                "trigger",
                "window:1:12",
                12,
                ordered=True,
                n=1,
                reward=1.0,
                exposure=0.2,
                untried=False,
            ),
        ]
        receipt = allocator.select(tree(classes), state(), mode("EXPLORE"))
        self.assertEqual(receipt["pruning"], [])

    def test_non_numeric_classes_are_never_adjacent(self):
        classes = [
            cls(
                "trigger", "window:1:8", 8, ordered=True, n=1, reward=-1.0, exposure=0.1
            ),
            cls("trigger", "handoff:late_tool_results", "declared", ordered=True),
            cls("trigger", "window:1:12", 12, ordered=True, exposure=0.2),
        ]
        exploit = allocator.select(tree(classes), state(), mode("EXPLOIT"))
        self.assertEqual(
            [item["class_id"] for item in exploit["candidates"]], ["window:1:12"]
        )
        explore = allocator.select(tree(classes), state(), mode("EXPLORE"))
        ids = {item["class_id"] for item in explore["candidates"]}
        self.assertIn("handoff:late_tool_results", ids)
        self.assertNotIn("window:1:12", ids)

    def test_zero_behavior_classes_are_not_allocated(self):
        classes = [
            cls("trigger", "window:1:8", 8, ordered=True, exposure=0.0),
            cls("trigger", "window:1:12", 12, ordered=True, exposure=0.0),
        ]
        for node in classes:
            node["changed_requests"] = 0
        data = tree(classes)
        data["evidence"].update(
            signal_evidence_sha256="a" * 64,
            exposure={
                "rows": 2,
                "evaluated_requests": 2,
                "parent_mismatches": 0,
                "unknown_conditions": {},
            },
        )
        receipt = allocator.select(data, state(), mode("EXPLORE"))
        self.assertEqual(receipt["candidates"], [])
        self.assertEqual(
            {item["reason"] for item in receipt["excluded"]},
            {"zero_behavior_on_packet"},
        )

    def test_zero_behavior_candidates_survive_incomplete_replay(self):
        classes = [
            cls("trigger", "window:1:8", 8, ordered=True, exposure=0.0),
            cls("trigger", "window:1:12", 12, ordered=True, exposure=0.0),
        ]
        for node in classes:
            node["changed_requests"] = 0
        data = tree(classes)
        data["evidence"].update(
            signal_evidence_sha256="a" * 64,
            exposure={
                "rows": 2,
                "evaluated_requests": 0,
                "parent_mismatches": 1,
                "unknown_conditions": {},
            },
        )
        receipt = allocator.select(data, state(), mode("EXPLORE"))
        self.assertEqual(
            {item["class_id"] for item in receipt["candidates"]},
            {"window:1:8", "window:1:12"},
        )
        self.assertNotIn(
            "zero_behavior_on_packet",
            {item["reason"] for item in receipt["excluded"]},
        )

    def test_cap_falls_back_to_explore_when_exploit_has_no_alternative(self):
        classes = [
            cls(
                "trigger",
                "window:1:3",
                3,
                ordered=True,
                n=1,
                reward=0.0,
                exposure=0.05,
                untried=False,
                trials=[
                    {"decision": "revise", "counted": True, "reward": 0.0, "order": 1}
                ],
            ),
            cls(
                "trigger",
                "window:1:8",
                8,
                ordered=True,
                exposure=0.1,
                untried=False,
                trials=[
                    {"decision": "drop", "counted": True, "reward": -1.0, "order": 2}
                ],
            ),
        ]
        receipt = allocator.select(tree(classes), state(), mode("EXPLOIT"))
        self.assertEqual(receipt["mode"], "EXPLOIT")
        self.assertEqual(receipt["effective_mode"], "EXPLORE")
        self.assertIn("trigger", receipt["cap"])

    def test_stop_and_measure_do_not_allocate(self):
        for name in ("STOP", "MEASURE"):
            with self.subTest(name=name):
                receipt = allocator.select(tree(self.classes), state(), mode(name))
                self.assertIsNone(receipt["selected"])
                self.assertEqual(receipt["candidates"], [])

    def test_no_correctness_headroom_downweights_toward_strong(self):
        classes = [
            cls(
                "condition",
                "condition:strong:difficulty:deep:negated",
                "present",
                ordered=False,
                exposure=0.4,
                direction="toward_strong",
            ),
            cls(
                "condition",
                "condition:strong:failure:negated",
                "present",
                ordered=False,
                exposure=0.1,
                direction="toward_fast",
            ),
        ]
        plain = allocator.select(tree(classes), state(), mode("EXPLORE"))
        self.assertEqual(
            plain["selected"]["class_id"], "condition:strong:difficulty:deep:negated"
        )
        self.assertIsNone(plain["direction_bias"])
        saturated = tree(classes)
        saturated["evidence"]["correctness_headroom"] = {
            "no_correctness_headroom": True
        }
        receipt = allocator.select(saturated, state(), mode("EXPLORE"))
        self.assertEqual(
            receipt["selected"]["class_id"], "condition:strong:failure:negated"
        )
        self.assertEqual(
            receipt["direction_bias"],
            {
                "no_correctness_headroom": True,
                "excluded": [],
                "factor": allocator.DIRECTION_FACTOR,
                "fallback": False,
            },
        )
        self.assertEqual(receipt["excluded"], [])
        self.assertEqual(len(receipt["candidates"]), 2)
        # Historic call duration alone cannot justify exploring the strong direction.
        classes[0]["exposure_seconds"] = 1.0
        receipt = allocator.select(saturated, state(), mode("EXPLORE"))
        self.assertEqual(receipt["selected"]["class_id"], classes[1]["class_id"])

    def test_only_strong_candidates_remain_a_downweighted_fallback(self):
        classes = [
            cls(
                "condition",
                "condition:strong:difficulty:deep:negated",
                "present",
                ordered=False,
                exposure=0.4,
                direction="toward_strong",
            )
        ]
        saturated = tree(classes)
        saturated["evidence"]["correctness_headroom"] = {
            "no_correctness_headroom": True
        }
        receipt = allocator.select(saturated, state(), mode("EXPLORE"))
        self.assertEqual(
            receipt["selected"]["class_id"],
            "condition:strong:difficulty:deep:negated",
        )
        self.assertEqual(
            (
                receipt["direction_bias"]["fallback"],
                receipt["direction_bias"]["factor"],
            ),
            (True, allocator.DIRECTION_FACTOR),
        )
        self.assertEqual(receipt["excluded"], [])

    def test_receipt_is_deterministic(self):
        first = allocator.select(tree(self.classes), state(), mode("EXPLORE"))
        second = allocator.select(tree(self.classes), state(), mode("EXPLORE"))
        self.assertEqual(
            json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True)
        )
        self.assertEqual(first["prior_trust"], "insufficient_samples")


def test_coverage_pressure_depends_on_remaining_deficit():
    candidates = []
    for name, gaps, passed, added in (
        ("small", 1, 0, 1),
        ("middle", 4, 1, 16),
        ("blanket", 6, 4, 90),
    ):
        node = replay_node(name, 0, added)
        node["quality_opportunity"] = {
            "gap_tasks": gaps,
            "passed_tasks": passed,
            "remaining_share": 0.8,
        }
        node["intervention"] = {"cost": {"added_strong_calls": added}}
        candidates.append(node)
    tree = replay_tree(candidates)
    goal = {"shortfall": 6, "passed": 4, "requests": 100}
    tree.setdefault("evidence", {})["quality_goal"] = goal
    large = allocator.select(tree, state(), mode("EXPLORE"))
    assert large["selected"]["class_id"] == "middle"
    assert len(large["candidates"]) == 3
    goal["shortfall"] = 1
    assert (
        allocator.select(tree, state(), mode("EXPLORE"))["selected"]["class_id"]
        == "small"
    )
    assert allocator.select(tree, state(), mode("STOP"))["selected"] is None


def test_quality_anchor_and_savings_share_normal_eligibility():
    options = []
    for name, added, removed, coverage, collateral in (
        ("local", 1, 0, 1, 0),
        ("broad", 80, 0, 6, 4),
        ("lean", 1, 9, 0, 0),
        ("risky", 0, 20, 0, 17),
    ):
        node = replay_node(name, removed, added)
        node["intervention"] = {
            "cost": {
                "removed_strong_calls": removed,
                "added_strong_calls": added,
                "passed_task_changes": collateral,
            }
        }
        if coverage:
            node["quality_opportunity"] = {
                "gap_tasks": coverage,
                "passed_tasks": collateral,
                "remaining_share": 0.9,
            }
        options.append(node)
    source = replay_tree(options)
    goal = {"passed": 4, "requests": 100, "shortfall": 6}
    source["evidence"]["quality_goal"] = goal

    def choice(direction):
        goal["direction"] = direction
        return allocator.select(source, state(), mode("EXPLORE"))["selected"][
            "class_id"
        ]

    assert choice("balanced") == "local"
    assert choice("quality_anchor") == "broad"
    assert choice("reduce_cost") == "lean"
    options[2]["stage_exclusion"] = "previously_measured_behavior"
    assert choice("reduce_cost") == "risky"


if __name__ == "__main__":
    unittest.main()
