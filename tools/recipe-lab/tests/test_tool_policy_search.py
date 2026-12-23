"""Tool policies use complete dispatch histories, never parent hold gates."""

import io
import json
import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml
from recipe_lab import loop
from recipe_lab.actions import native_action, tool_policy, tool_search
from recipe_lab.core.loop_evidence import digest
from recipe_lab.search import (
    allocator,
    coverage,
    exposure,
    mode_control,
    parameter_space,
    search_state,
    search_tree,
    stages,
    tool_policy_search,
)
from recipe_lab.search import tool_policy_replay as replay


def document():
    signals = [
        {
            "name": "again",
            "feature": {"type": "count", "source": {"type": "repeated_tool_result"}},
            "predicate": {"gte": 1},
        },
        {
            "name": "deadline",
            "feature": {"type": "exists", "source": {"type": "tool_timeout"}},
        },
    ]
    leaves = [{"type": "conversation", "name": s["name"]} for s in signals]
    rules = [
        {
            "name": "assist:lane",
            "priority": 9,
            "rules": {"operator": "OR", "conditions": leaves},
            "tool_turn_hold": {"steps": 1, "exit": "progress"},
            "modelRefs": [{"model": "large"}],
        },
        {
            "name": "other",
            "priority": 1,
            "rules": {"operator": "AND", "conditions": []},
            "modelRefs": [{"model": "small"}],
        },
    ]
    return {
        "version": "v0.5",
        "entrypoints": [{"name": "entry", "model_names": ["chat"], "recipe": "r"}],
        "providers": {"models": [{"name": "small"}, {"name": "large"}]},
        "recipes": [
            {"name": "r", "signals": {"conversation": signals}, "decisions": rules}
        ],
    }


def packet(count=24):
    return {
        "schema": exposure.PACKET_SCHEMA,
        "requests": [
            {
                "request_id": f"req-{n}",
                "decision": "other",
                "selected_model": "small",
                "duration_ms": 1,
            }
            for n in range(count)
        ],
    }


class PolicyTest(unittest.TestCase):
    def setUp(self):
        self.doc = document()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = self.root / "config.yaml"
        self.config.write_text(
            yaml.safe_dump(self.doc, sort_keys=False), encoding="utf-8"
        )
        self.base = digest(self.config.read_bytes())
        self.packet = self.root / "signals.json"
        self.prefixes = self.root / "requests.jsonl"
        self.candidates = replay.inventory(
            self.doc, "chat", "large", "small", self.base
        )

    def apply(self, proposal, value=None):
        return native_action.apply(
            self.doc,
            json.dumps(proposal["space"]).encode(),
            proposal["value"] if value is None else value,
            public_model="chat",
            config_sha256=self.base,
        )

    def test_generation_limits_change_policy_not_model_and_keep_independent_signatures(
        self,
    ):
        from recipe_lab.planning.planning_space import native_edits

        lane = self.doc["recipes"][0]["decisions"][1]
        params = {"reasoning_budget_tokens": 100, "max_tokens_limit": 200}
        lane["plugins"] = [{"type": "request_params", "configuration": params}]
        self.config.write_text(
            yaml.safe_dump(self.doc, sort_keys=False), encoding="utf-8"
        )
        self.base = digest(self.config.read_bytes())
        self.candidates = replay.inventory(
            self.doc, "chat", "large", "small", self.base
        )
        options = {
            k: c
            for k, c in self.candidates.items()
            if c["family"] == "generation_limit"
        }
        self.assertEqual(len(options), 4)
        self.assertEqual(
            len(
                {parameter_space.parameter_key(c["class_id"]) for c in options.values()}
            ),
            2,
        )
        p = self.fixture()
        scope = {row["request_id"]: "task" for row in p["requests"]}
        # No historical observation, no claim of exposure.
        preview = search_tree.tool_preview(
            self.config, self.packet, public="chat", strong="large", fast="small"
        )
        self.assertTrue(
            {c["class_id"] for c in options.values()} <= set(preview["unchanged"])
        )
        p["requests"][0]["generation"] = {
            "output_limit": 200,
            "completion_tokens": 200,
            "reasoning_budget_tokens": 100,
            "reasoning_tokens": 100,
            "reasoning_budget_reached": True,
            "truncated": True,
        }
        p["requests"][1]["generation"] = {
            "output_limit": 30,
            "reasoning_budget_tokens": 20,
            "reasoning_tokens": 20,
            "reasoning_budget_reached": True,
            "truncated": True,
        }
        p["requests"][2]["generation"] = {
            "output_limit": 200,
            "completion_tokens": 30,
            "reasoning_budget_tokens": 100,
            "reasoning_tokens": 20,
        }
        proof = p["tool_policy_replay"]
        proof.pop("sha256")
        proof["requests_sha256"] = replay.fingerprint(p["requests"])
        proof["sha256"] = replay.fingerprint(proof)
        self.packet.write_text(json.dumps(p), encoding="utf-8")
        preview = search_tree.tool_preview(
            self.config, self.packet, public="chat", strong="large", fast="small"
        )
        edits = [
            item for item in preview["candidates"] if item["config_sha256"] in options
        ]
        self.assertEqual(len({item["route_digest"] for item in edits}), 4)
        self.assertTrue(
            {item["class_id"] for item in edits} <= set(preview["behaviors"])
        )
        for sha, item in options.items():
            proposal = item["proposal"]
            raw = json.dumps(proposal["space"]).encode()
            child, edit = self.apply(proposal)
            self.assertEqual(native_action.config_hash(child), sha)
            self.assertEqual(
                parameter_space.edit_class(item["family"], edit), item["class_id"]
            )
            new = child["recipes"][0]["decisions"][1]["plugins"][0]["configuration"]
            self.assertLess(new["reasoning_budget_tokens"], new["max_tokens_limit"])
            self.assertEqual(sum(new[k] != params[k] for k in params), 1)
            planned = native_edits(
                self.doc,
                raw,
                public_model="chat",
                base_sha=self.base,
                strong="large",
                fast="small",
            )
            self.assertIn(sha, {native_action.config_hash(doc) for _, doc in planned})
            changed = exposure.changed_requests(
                self.doc,
                "generation_limit",
                raw,
                proposal["value"],
                self.packet,
                public="chat",
                strong="large",
                fast="small",
                base_sha=self.base,
                scope=scope,
            )
            self.assertEqual(changed["changed_requests"], 1)
            self.assertTrue(changed["changed_rows"][0]["policy_changed"])
            self.assertEqual(changed["by_task"]["task"]["added"], 0)
            self.assertEqual(changed["by_task"]["task"]["removed"], 0)
            with self.assertRaises(ValueError):
                self.apply(proposal, value=0)
        self.assertEqual(
            params, {"reasoning_budget_tokens": 100, "max_tokens_limit": 200}
        )

    def test_fields_are_bound_and_independent(self):
        keys = {}
        for sha, item in self.candidates.items():
            child, edit = self.apply(item["proposal"])
            self.assertEqual(native_action.config_hash(child), sha)
            if item["family"] == "joint":
                steps, exit_edit = edit["components"]
                self.assertEqual(
                    (steps["field"], exit_edit["field"]), ("steps", "exit")
                )
                self.assertEqual(
                    child["recipes"][0]["decisions"][0]["tool_turn_hold"],
                    {"steps": 2, "exit": exit_edit["after"]},
                )
                continue
            keys[edit["field"]] = parameter_space.parameter_key(item["class_id"])
            if edit["field"] == "steps" and edit["after"] == 0:
                self.assertNotIn("tool_turn_hold", child["recipes"][0]["decisions"][0])
                for value in (True, 0.0, -1, 33):
                    with self.assertRaises(ValueError):
                        self.apply(item["proposal"], value)
            if edit["field"] == "trigger":
                leaves = child["recipes"][0]["decisions"][0]["rules"]["conditions"]
                self.assertEqual(len(leaves), 1)
                self.assertNotEqual(leaves[0]["name"], edit["signal"])
        self.assertNotEqual(keys["steps"], keys["gte"])
        self.assertNotEqual(keys["steps"], keys["retry_steps"])
        self.assertEqual(len(set(keys.values())), 5)
        self.assertEqual(self.doc, document())
        stale = deepcopy(next(iter(self.candidates.values()))["proposal"])
        stale["space"]["base_config_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            self.apply(stale)

    def test_shared_threshold_is_not_a_local_edit_and_nested_guards_are_rejected(self):
        decisions = self.doc["recipes"][0]["decisions"]
        other = deepcopy(decisions[0])
        other.update(
            name="second", priority=5, rules={"type": "conversation", "name": "again"}
        )
        decisions.append(other)
        spaces = list(
            tool_policy.proposals(self.doc, "chat", "large", "small", self.base)
        )
        self.assertFalse(any(s["space"].get("field") == "gte" for s in spaces))
        remove = next(
            s
            for s in spaces
            if s["space"].get("decision") == "second" and s["value"] == "off"
        )
        child, _ = self.apply(remove)
        self.assertEqual(child["recipes"][0]["decisions"], decisions[:2])
        decisions[0]["rules"] = {
            "operator": "AND",
            "conditions": [decisions[0]["rules"]],
        }
        with self.assertRaises(ValueError):
            list(tool_policy.proposals(self.doc, "chat", "large", "small", self.base))

    def test_prefixed_dispatches_must_be_complete_and_match(self):
        rows = packet(2)["requests"]
        lines = [
            {
                "request_id": r["request_id"],
                "session": "opaque",
                "sequence": i + 1,
                "request": {
                    "model": "chat",
                    "messages": [{"role": "user", "content": "local-only"}],
                },
            }
            for i, r in enumerate(rows)
        ]
        for records in (
            lines[:1],
            lines[::-1],
            lines[:1] * 2,
            [{**lines[0], "split": "test"}],
        ):
            self.prefixes.write_text(
                "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                replay._send(io.BytesIO(), self.prefixes, rows, "chat", False)
        route = {"model": "small", "decision": "other", "action": "evaluate"}
        with self.assertRaisesRegex(ValueError, "window mismatch"):
            replay._verify_parent(route, rows[0], {"action": "hold"})
        with self.assertRaisesRegex(ValueError, "delivery mismatch"):
            replay._verify_parent({**route, "model": "large"}, rows[0], None)

    def test_resumed_repeat_and_handback_have_independent_edits(self):
        example = Path(__file__).parents[1] / "examples/tool-takeover.yaml"
        doc = yaml.safe_load(example.read_bytes())
        candidates = replay.inventory(
            doc, "vllm-sr/auto", "premium", "worker", native_action.config_hash(doc)
        )
        edits = set()
        for item in candidates.values():
            proposal = item["proposal"]
            space = proposal["space"]
            if (
                space.get("decision") == "repeat"
                and space["action"] != "generation_limit"
            ):
                edits.add((space["field"], space["signal"], proposal["value"]))
        self.assertTrue(
            {
                ("gte", "resumed", 1),
                ("gte", "resumed", 3),
                ("trigger", "resumed", "off"),
                ("steps", "", 0),
                ("steps", "", 2),
                ("exit", "", "progress"),
            }
            <= edits
        )

    def test_tool_budget_inheritance_and_schema_edits(self):
        doc = yaml.safe_load(
            (Path(__file__).parents[1] / "examples/tool-takeover.yaml").read_bytes()
        )
        recipe = doc["recipes"][0]
        strong = {
            d["name"]: d
            for d in tool_policy.validate(recipe, "premium", "worker")
            if d["modelRefs"][0]["model"] == "premium"
        }
        self.assertEqual(set(strong), {"hard", "correct", "repeat", "sweep"})
        self.assertNotIn("tool_turn_hold", strong["correct"])
        self.assertNotIn("plugins", recipe["decisions"][-1])
        for lane in strong.values():
            self.assertNotIn("plugins", lane)
            lane["plugins"] = [
                {
                    "type": "request_params",
                    "configuration": {
                        "reasoning_budget_tokens": 4096,
                        "max_tokens_limit": 8192,
                        "default_max_tokens": 8192,
                    },
                }
            ]
        options = {"standby": ["tool_result_cycle"], "structures": ["branch"]}

        def proposals():
            return list(
                replay.inventory(
                    doc,
                    "vllm-sr/auto",
                    "premium",
                    "worker",
                    native_action.config_hash(doc),
                    search=options,
                ).values()
            )

        candidates = proposals()
        spaces = [c["proposal"]["space"] for c in candidates]
        caps = {s.get("decision") for s in spaces if s["action"] == "generation_limit"}
        self.assertEqual(caps, set(strong))
        edits = {(s.get("signal"), s.get("field")) for s in spaces}
        self.assertIn(("invalid", "gte"), edits)
        self.assertIn(("tests", "gte"), edits)
        self.assertIn(("", "retry_steps"), edits)
        branches = [
            c for c in candidates if c["proposal"]["space"].get("field") == "branch"
        ]
        self.assertEqual(len(branches), 1)
        new = branches[0]["recipe"]["decisions"][-2]
        self.assertEqual(new["plugins"], strong["correct"]["plugins"])
        self.assertIsNot(new["plugins"], strong["correct"]["plugins"])
        # PyYAML retains alias identity for shared budgets.
        strong["sweep"]["plugins"] = strong["correct"]["plugins"]
        edited = next(
            c
            for c in proposals()
            if c["proposal"]["space"]["action"] == "generation_limit"
            and c["proposal"]["space"]["decision"] == "sweep"
        )
        child = {d["name"]: d for d in edited["recipe"]["decisions"]}
        self.assertEqual(child["correct"]["plugins"], strong["correct"]["plugins"])
        self.assertNotEqual(child["sweep"]["plugins"], child["correct"]["plugins"])
        strong["hard"]["plugins"][0]["configuration"]["reasoning_budget_tokens"] = 1024
        self.assertFalse(
            any(c["proposal"]["space"].get("field") == "branch" for c in proposals())
        )
        self.assertFalse(
            tool_policy.search_profile(recipe, "premium", "worker", options)[
                "shared_branch_budget"
            ]
        )

    def test_standby_invalid_tool_call_reuses_native_source(self):
        options = {"standby": ["invalid_tool_call"], "structures": ["branch"]}
        inventory = replay.inventory(
            self.doc, "chat", "large", "small", self.base, search=options
        )
        item = next(
            c
            for c in inventory.values()
            if c["proposal"]["space"].get("field") == "branch"
        )
        new = item["recipe"]["signals"]["conversation"][-1]
        self.assertEqual(new["feature"]["source"]["type"], "invalid_tool_call")
        self.assertEqual(new["predicate"], {"gte": 1})
        self.assertNotIn("tool_turn_hold", item["recipe"]["decisions"][-2])
        self.assertEqual(self.doc, document())

    def test_sweep_threshold_moves_both_bounds_and_keeps_hold_independent(self):
        example = Path(__file__).parents[1] / "examples/tool-takeover.yaml"
        doc = yaml.safe_load(example.read_bytes())
        recipe = doc["recipes"][0]

        def sweep_edits():
            candidates = replay.inventory(
                doc, "vllm-sr/auto", "premium", "worker", native_action.config_hash(doc)
            )
            return {
                (p["space"]["field"], p["value"]): item["recipe"]
                for item in candidates.values()
                if (p := item["proposal"])["space"].get("decision") == "sweep"
            }

        def signal(r):
            return next(s for s in r["signals"]["conversation"] if s["name"] == "sweep")

        def lane(r):
            return next(d for d in r["decisions"] if d["name"] == "sweep")

        edits = sweep_edits()
        for threshold in (2, 4):
            child = edits["gte", threshold]
            self.assertEqual(
                signal(child)["predicate"], {"gte": threshold, "lte": threshold}
            )
            self.assertEqual(lane(child), lane(recipe))
        self.assertNotIn("tool_turn_hold", lane(edits["steps", 0]))
        self.assertEqual(lane(edits["steps", 2])["tool_turn_hold"]["steps"], 2)
        self.assertEqual(signal(edits["steps", 2]), signal(recipe))
        signal(recipe)["predicate"] = {"gte": 5}
        self.assertEqual(signal(sweep_edits()["gte", 6])["predicate"], {"gte": 6})
        signal(recipe)["predicate"] = {"gte": 2, "lte": 8}
        self.assertFalse(any(field == "gte" for field, _ in sweep_edits()))

    def test_sweep_added_from_standby_is_tunable_without_parent_changes(self):
        for source in (
            "tool_argument_sweep",
            "tool_feedback_plateau",
            "tool_result_cycle",
            "tool_revisit_run",
            "tool_operation_cycle",
        ):
            with self.subTest(source=source):
                self._check_standby_thresholds(source)

    def _check_standby_thresholds(self, source):
        proposal = next(
            p
            for p in tool_policy.proposals(
                self.doc,
                "chat",
                "large",
                "small",
                self.base,
                search={"standby": [source]},
            )
            if p["space"].get("field") == "activate"
        )
        child, _ = self.apply(proposal)
        name = "lab_" + source
        thresholds = [
            p["value"]
            for p in tool_policy.proposals(
                child, "chat", "large", "small", native_action.config_hash(child)
            )
            if p["space"].get("field") == "gte" and p["space"]["signal"] == name
        ]
        self.assertEqual(thresholds, [2, 4])
        self.assertEqual(self.doc, document())

    def test_retry_reserve_is_independent_and_bounded(self):
        candidate = next(
            item
            for item in self.candidates.values()
            if item["proposal"]["space"].get("field") == "retry_steps"
        )
        child, _ = self.apply(candidate["proposal"])
        hold = child["recipes"][0]["decisions"][0]["tool_turn_hold"]
        self.assertEqual(hold, {"steps": 1, "exit": "progress", "retry_steps": 1})
        hold["steps"] = 31
        choices = replay.inventory(
            child, "chat", "large", "small", native_action.config_hash(child)
        )
        reduced = False
        for item in choices.values():
            for decision in item["recipe"]["decisions"]:
                window = decision.get("tool_turn_hold", {})
                self.assertLessEqual(
                    window.get("steps", 0) + window.get("retry_steps", 0), 32
                )
                reduced |= window.get("steps") == 31 and "retry_steps" not in window
        self.assertTrue(reduced)

    def test_fixed_class_branch_is_never_a_tool_edit(self):
        example = Path(__file__).parents[1] / "examples/tool-takeover.yaml"
        doc = yaml.safe_load(example.read_bytes())
        recipe = doc["recipes"][0]
        branch = recipe["decisions"][0]
        # A fixed rule remains fixed even if it names the strong backend.
        branch["modelRefs"][0]["model"] = "premium"
        before = deepcopy(doc)

        def inventory():
            return replay.inventory(
                doc, "vllm-sr/auto", "premium", "worker", native_action.config_hash(doc)
            )

        candidates = inventory()
        self.assertTrue(candidates)
        for item in candidates.values():
            self.assertEqual(item["recipe"]["decisions"][:3], recipe["decisions"][:3])
            self.assertEqual(
                item["recipe"]["signals"]["agent"], recipe["signals"]["agent"]
            )
        self.assertEqual(doc, before)
        for change in (
            {"priority": 2},
            {"plugins": [{"type": "unknown"}]},
            {"tool_turn_hold": {"steps": 2}},
            {"rules": {"type": "agent", "name": "unknown"}},
        ):
            recipe["decisions"][0] = {**branch, **change}
            with self.assertRaises(ValueError):
                inventory()
        recipe["decisions"][0] = branch
        doc["global"]["router"]["learning"] = {"enabled": True}
        with self.assertRaisesRegex(ValueError, "global routing"):
            inventory()

    @unittest.skipUnless(
        os.environ.get("RECIPE_LAB_TOOL_REPLAY_BIN"), "requires native replay binary"
    )
    def test_side_calls_replay_class_and_allowed_extensions(self):
        example = Path(__file__).parents[1] / "examples/tool-takeover.yaml"
        doc = yaml.safe_load(example.read_bytes())
        doc["global"]["router"]["allow_request_extension_fields"] = ["client_data"]
        self.config.write_text(yaml.safe_dump(doc), encoding="utf-8")
        calls = [
            ("work", "worker", "b", 1, None),
            ("compact", "worker", "a", 1, "compaction"),
            ("compact", "worker", "a", 2, "compaction"),
            ("recover", "premium", "c", 1, "recovery"),
            ("recover", "premium", "c", 2, "recovery"),
            ("finish", "premium", "d", 1, "finalization"),
            ("finish", "premium", "d", 2, "finalization"),
            ("work", "worker", "b", 2, None),
        ]
        p = packet(len(calls))
        entries = []
        for i, row in enumerate(p["requests"]):
            decision, model, session, sequence, purpose = calls[i]
            trace = {
                "version": 1,
                "active": False,
                "committed": True,
                "action": "evaluate",
                "step": 0,
                "limit": 0,
                "turn": 1,
                "sequence": sequence,
                "session": session * 64,
            }
            row.update(
                decision=decision,
                selected_model=model,
                tool_window=trace,
            )
            body = {
                "model": "vllm-sr/auto",
                "messages": [{"role": "user", "content": "same text"}],
                "client_data": {"opaque": "private payload"},
            }
            if purpose and sequence == 1:
                trace["request_class_header"] = purpose
            elif purpose:
                body["metadata"] = {"request_purpose": purpose}
            entries.append({"request_id": row["request_id"], "request": body})

        def run():
            self.packet.write_text(json.dumps(p), encoding="utf-8")
            self.prefixes.write_text(
                "".join(json.dumps(r) + "\n" for r in entries), encoding="utf-8"
            )
            return replay.replay(
                self.config,
                self.packet,
                self.prefixes,
                os.environ["RECIPE_LAB_TOOL_REPLAY_BIN"],
                "vllm-sr/auto",
                "premium",
                "worker",
            )

        proof = run()
        self.assertNotIn("private payload", json.dumps(proof))
        for route in proof["tool_policy_replay"]["routes"].values():
            self.assertEqual(route["strong_calls"], 4)
            self.assertEqual(route["returns"], 0)
        entries[1]["request_class_header"] = "main"
        with self.assertRaisesRegex(ValueError, "class header mismatch"):
            run()
        del entries[1]["request_class_header"]
        # An unwindowed parent numbers the public session continuously, even
        # when a candidate introduces separate main and side hold counters.
        for decision in doc["recipes"][0]["decisions"]:
            decision.pop("tool_turn_hold", None)
        self.config.write_text(yaml.safe_dump(doc), encoding="utf-8")
        for i, row in enumerate(p["requests"]):
            hint = row.pop("tool_window").get("request_class_header")
            entries[i].update(session="one", sequence=i + 1)
            if hint:
                entries[i]["request_class_header"] = hint
        run()
        entries[0]["request"]["unlisted"] = True
        with self.assertRaisesRegex(ValueError, "native tool replay"):
            run()

    def test_same_batch_hold_can_omit_zero_step(self):
        row = packet(1)["requests"][0]
        route = {"model": "small", "decision": "other", "action": "evaluate"}
        held = {"model": "large", "decision": "assist:lane", "action": "hold"}
        self.packet.write_text(
            json.dumps({"routes": [route, held], "repeated": False}), encoding="utf-8"
        )
        recipe = self.doc["recipes"][0]
        states = replay._read(
            self.packet,
            [(row, 1, None)],
            {"parent": recipe, "child": recipe},
            "large",
            "small",
        )
        self.assertEqual(states[1]["held_steps"], {"0": 1})

    def test_narrow_failure_event_without_changing_lane_or_other_consumers(self):
        for operator in ("AND", "OR", None):
            with self.subTest(operator=operator):
                self.doc = document()
                recipe = self.doc["recipes"][0]
                event = recipe["signals"]["conversation"][1]
                event["feature"]["source"]["type"] = "tool_failure_event"
                lane = recipe["decisions"][0]
                if operator:
                    lane["rules"]["operator"] = operator
                else:
                    lane["rules"] = lane["rules"]["conditions"][1]
                parent = deepcopy(self.doc)
                search = {"standby": ["tool_failure_candidate"], "max_extra": 1}
                candidates = replay.inventory(
                    self.doc, "chat", "large", "small", self.base, search=search
                )
                (edit,) = [
                    x["proposal"]
                    for x in candidates.values()
                    if x["proposal"]["space"].get("field") == "replace"
                ]
                child, _ = self.apply(edit)
                self.assertEqual(self.doc, parent)
                draft = child["recipes"][0]
                expected = deepcopy(lane)
                rules = expected["rules"]
                rules.get("conditions", [rules])[-1][
                    "name"
                ] = "lab_tool_failure_candidate"
                self.assertEqual(draft["decisions"][0], expected)
                self.assertEqual(draft["signals"]["conversation"][1], event)
                self.assertEqual(len(draft["signals"]["conversation"]), 3)
                with self.assertRaises(ValueError):
                    self.apply(edit, "tool_timeout")

    def test_standby_only_materializes_the_selected_source(self):
        search = {
            "standby": ["tool_failure_event", "recent_tool_error"],
            "max_extra": 1,
        }
        expanded = replay.inventory(
            self.doc, "chat", "large", "small", self.base, search=search
        )
        self.assertTrue(self.candidates.keys() <= expanded.keys())
        (extra,) = expanded.keys() - self.candidates.keys()
        child, edit = self.apply(expanded[extra]["proposal"])
        self.assertEqual(edit["field"], "activate")
        self.assertEqual(native_action.config_hash(child), extra)
        signals = child["recipes"][0]["signals"]["conversation"]
        self.assertEqual(len(signals), 3)
        self.assertEqual(signals[-1]["feature"]["source"]["type"], "tool_failure_event")
        self.assertEqual(self.doc, document())
        # A promoted parent can reuse the same catalog without duplicating the signal.
        items = replay.inventory(child, "chat", "large", "small", extra, search=search)
        self.assertFalse(
            any(
                c["proposal"]["space"].get("field") == "activate"
                and c["proposal"]["space"]["signal"] == "tool_failure_event"
                for c in items.values()
            )
        )
        for bad in (
            {"standby": ["unknown"]},
            {"standby": ["tool_timeout"] * 2},
            {**search, "max_extra": True},
            {**search, "max_extra": tool_search.MAX_EXTRA + 1},
            {**search, "task": "t"},
        ):
            with self.assertRaises(ValueError):
                replay.inventory(
                    self.doc, "chat", "large", "small", self.base, search=bad
                )
        proposal = deepcopy(expanded[extra]["proposal"])
        proposal["space"]["signal"] = "recent_tool_error"
        with self.assertRaisesRegex(ValueError, "invalid or stale"):
            self.apply(proposal)

    def test_bounded_structural_edits_remain_searchable_after_promotion(self):
        search = {
            "structures": ["operator", "pair", "branch"],
            "standby": [
                "tool_failure_event",
                "recent_tool_error",
                "failed_test_result",
            ],
            "max_extra": 4,
        }
        options = replay.inventory(
            self.doc, "chat", "large", "small", self.base, search=search
        )
        extra = [v["proposal"] for k, v in options.items() if k not in self.candidates]
        self.assertEqual(
            [p["space"]["field"] for p in extra],
            ["operator", "pair", "branch", "activate"],
        )
        for proposal in extra:
            child, edit = self.apply(proposal)
            recipe = child["recipes"][0]
            original = self.doc["recipes"][0]["decisions"]
            decisions = recipe["decisions"]
            self.assertEqual(decisions[-1], original[-1])
            next_edits = replay.inventory(
                child,
                "chat",
                "large",
                "small",
                native_action.config_hash(child),
                search=search,
            )
            if edit["field"] == "operator":
                self.assertEqual(decisions[0]["rules"]["operator"], "AND")
                self.assertTrue(
                    any(c["proposal"]["value"] == "OR" for c in next_edits.values())
                )
                for c in next_edits.values():
                    if c["proposal"]["space"].get("field") == "activate":
                        self.assertEqual(
                            c["recipe"]["decisions"][0]["rules"]["operator"], "AND"
                        )
            if edit["field"] in ("branch", "pair"):
                self.assertEqual(decisions[0], original[0])
                lane = decisions[1]
                self.assertEqual(lane["priority"], 2)
                self.assertEqual(lane["rules"]["operator"], "AND")
                self.assertEqual(
                    len(lane["rules"]["conditions"]),
                    2 if edit["field"] == "pair" else 1,
                )
                self.assertEqual(lane["modelRefs"], [{"model": "large"}])
                self.assertNotIn("tool_turn_hold", lane)
        self.assertEqual(self.doc, document())
        self.doc["recipes"][0]["decisions"][0]["priority"] = 2
        no_slot = list(
            tool_policy.proposals(
                self.doc, "chat", "large", "small", self.base, search=search
            )
        )
        self.assertFalse(
            any(p["space"].get("field") in ("branch", "pair") for p in no_slot)
        )

    def fixture(self, search=None):
        # The singles are inert except for two aliases with identical delivery.
        # Both joint candidates have the same count but different destinations.
        p = packet()
        rows = p["requests"]
        if search:
            self.candidates = replay.inventory(
                self.doc, "chat", "large", "small", self.base, search=search
            )

        def state(i=None):
            mask = "".join("1" if j == i else "0" for j in range(len(rows)))
            return {"strong_mask": mask, "strong_calls": mask.count("1")}

        routes = {self.base: state()}
        for sha, c in self.candidates.items():
            s = c["proposal"]["space"]
            if c["family"] == "joint":
                routes[sha] = state(1 if s["steps"][1]["value"] == "repair" else 2)
            elif s["action"] == "generation_limit":
                routes[sha] = state()
            elif s["field"] == "gte" or s["signal"] == "again":
                routes[sha] = state(0)
            else:
                routes[sha] = state()
        proof = {
            "schema": replay.SCHEMA,
            "split": "dev",
            "parent": self.base,
            "public": "chat",
            "strong": "large",
            "fast": "small",
            "routes": routes,
            "prefixes_sha256": "f" * 64,
            "helper_sha256": "e" * 64,
            "requests_sha256": replay.fingerprint(rows),
            **({"tool_search": tool_search.normalize(search)} if search else {}),
        }
        p.update(
            router_config_sha256=self.base,
            tool_policy_replay={**proof, "sha256": replay.fingerprint(proof)},
        )
        self.packet.write_text(json.dumps(p), encoding="utf-8")
        return p

    def test_probe_priority_also_bounds_the_enrolled_stage(self):
        candidates = []
        for n, (reason, count) in enumerate(
            (
                ("canceled", 8),
                ("held_stream", 3),
                ("reasoning_without_answer", 1),
                ("answer_started", 12),
                ("unknown", 2),
            )
        ):
            candidates.append(
                {
                    "class_id": str(n),
                    "config_sha256": str(n) * 64,
                    "family": "generation_limit",
                    "partial": True,
                    "editable": True,
                    "changed_requests": 0,
                    "window_summary": {"uncertain_generation": {reason: count}},
                }
            )
        tool_policy_search._bound_generation_probes(candidates, {})
        indexed = stages._indices({"root": {"families": [{"classes": candidates}]}})
        self.assertEqual(indexed, {"2": "2" * 64})

    def test_uncertain_budget_probes_are_bounded_and_never_scored_as_changes(self):
        def preview(limit, progress, measured=False):
            options = {
                "decisions": ["other"],
                "max_tokens_limit": [128, 192, 256],
                "max_uncertain_candidates": limit,
            }
            p = self.fixture({"generation": options})
            # No route edits. Only a genuine probe or measured edit can be picked.
            proof = p["tool_policy_replay"]
            proof.pop("sha256")
            for sha in proof["routes"]:
                proof["routes"][sha] = proof["routes"][self.base]
            rows = p["requests"]
            g = {"caller": {"output_limit": 256}, "output_limit": 256}
            rows[0].update(generation=g, client_canceled=True, duration_ms=9000)
            if progress:
                rows[0]["generation_progress"] = progress
            if measured:
                rows[1].update(generation={**g, "completion_tokens": 160})
            proof["requests_sha256"] = replay.fingerprint(rows)
            proof["sha256"] = replay.fingerprint(proof)
            self.packet.write_text(json.dumps(p), encoding="utf-8")
            return search_tree.tool_preview(
                self.config, self.packet, public="chat", strong="large", fast="small"
            )

        self.assertIsNone(preview(1, "answer_started")["exploration_preview"])
        self.assertIsNone(preview(0, "held_stream")["exploration_preview"])
        self.assertIsNotNone(preview(1, None)["exploration_preview"])
        result = preview(1, "reasoning_without_answer")
        selected = result["exploration_preview"]
        self.assertEqual(selected["proposal"]["value"], 128)
        probes = [c for c in result["candidates"] if "generation_probe" in c]
        self.assertEqual([c["generation_probe"] for c in probes], ["eligible", "limit"])
        self.assertTrue(all(not c["changed_requests"] for c in probes))
        self.assertTrue(all(c["class_id"] not in result["unchanged"] for c in probes))
        proposal = selected["proposal"]
        changed = exposure.changed_requests(
            self.doc,
            "generation_limit",
            json.dumps(proposal["space"]).encode(),
            proposal["value"],
            self.packet,
            public="chat",
            strong="large",
            fast="small",
            base_sha=self.base,
            scope={f"req-{n}": "task" for n in range(24)},
        )
        self.assertEqual(changed["changed_rows"], [])
        self.assertEqual(changed["by_task"]["task"]["uncertain_generation"], 1)
        self.assertEqual(changed["by_task"]["task"]["exposure_seconds"], 0)
        mixed = preview(0, "held_stream", measured=True)
        self.assertEqual(mixed["exploration_preview"]["proposal"]["value"], 128)
        item = next(
            c for c in mixed["candidates"] if c["class_id"] == selected["class_id"]
        )
        self.assertEqual(item["changed_requests"], 1)
        self.assertEqual(item["uncertain_generation"], {"held_stream": 1})

    def test_preview_and_loop_agree_and_materialize_exactly(self):
        p = self.fixture()
        preview = search_tree.tool_preview(
            self.config, self.packet, public="chat", strong="large", fast="small"
        )
        self.assertEqual(len(preview["behaviors"]), 3)
        self.assertEqual(sorted(map(len, preview["behaviors"].values())), [1, 1, 2])
        self.assertTrue(preview["unchanged"])
        parent = {
            "record_id": "base",
            "split": "dev",
            "recipe": "r",
            "public_model": "chat",
            "strong_model": "large",
            "config_sha256": self.base,
            "cases": {},
        }
        ledger = SimpleNamespace(
            measure=lambda ident: parent, path=self.root / "ledger.jsonl"
        )
        scope = {r["request_id"]: "task" for r in p["requests"]}
        with (
            patch.object(loop, "verify_evidence"),
            patch.object(loop, "verify"),
            patch.object(loop, "history_warnings", return_value=[]),
            patch.object(loop, "baseline_config", return_value=self.doc),
            patch.object(loop, "released_assignments", return_value=set()),
            patch.object(loop, "check_visible"),
            patch.object(exposure, "request_scope", return_value=scope),
        ):
            tree = search_tree.build(
                ledger, "base", fast="small", signal_evidence=self.packet
            )
            search_tree.require_sufficient_evidence(tree)
            parent["cases"] = {"task": {"correct": False, "seconds": 3}}
            report = coverage.summarize(
                tree, parent, self.packet, stages._indices(tree)
            )
            self.assertEqual(report["eligible_edits"], 4)
            self.assertEqual(report["behavior_classes"], 3)
            self.assertEqual(report["changed_requests"], 3)
            self.assertEqual(report["exposure_seconds"], 0.003)
            self.assertEqual(report["affected_failures"], 1)
            self.assertEqual(report["by_task"]["task"]["parent_trigger"], "unknown")
            self.assertEqual(report["tool_search"]["extra_requests"], 0)
            self.assertEqual(
                report["zero_behavior_edits"], sorted(preview["unchanged"])
            )
            self.assertFalse(report["partial"])
            parent["cases"] = {}
            pinned = self.root / "allowed.json"
            option = next(
                c["proposal"]["space"]
                for c in self.candidates.values()
                if c["proposal"]["space"].get("field") == "gte"
            )
            pinned.write_text(json.dumps(option), encoding="utf-8")
            limited = search_tree.build(
                ledger,
                "base",
                fast="small",
                signal_evidence=self.packet,
                edit_spaces=[pinned],
            )
            classes = [
                node
                for family in limited["root"]["families"]
                for node in family["classes"]
            ]
            self.assertEqual([node["proposal"]["space"] for node in classes], [option])
            pinned.write_text(json.dumps({**option, "before": 999}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "outside the parent"):
                search_tree.build(
                    ledger,
                    "base",
                    fast="small",
                    signal_evidence=self.packet,
                    edit_spaces=[pinned],
                )
            state = search_state.build(tree)
            mode = mode_control.diagnose(state, mode_control.previous_from_tree(tree))
            receipt = allocator.select(tree, state, mode)
            self.assertEqual(len(receipt["candidates"]), 3)
            self.assertEqual(preview["exploration_preview"], receipt["selected"])
            self.assertTrue(
                all(x["timing_evidence"] == "unpaired" for x in receipt["candidates"])
            )
            decision = self.root / "receipt.json"
            decision.write_text(
                json.dumps({"schema": "recipe-lab-decide-v1", "receipt": receipt}),
                encoding="utf-8",
            )
            args = SimpleNamespace(
                base="base",
                decision_receipt=decision,
                out=self.root / "child.yaml",
                upper=None,
                first_tool_model=None,
                decision_priority=None,
                choice_label=None,
                projection_band=None,
                semantic_cutoff=None,
                condition=None,
                remove_rule_branch=None,
            )
            loop.propose(ledger, args)
            self.assertEqual(
                digest(args.out.read_bytes()), receipt["selected"]["config_sha256"]
            )
            scope["missing"] = "task"
            with self.assertRaisesRegex(ValueError, "development scope"):
                search_tree.build(
                    ledger, "base", fast="small", signal_evidence=self.packet
                )

    def test_tool_diagnostics_separate_new_coverage_from_aliases_and_missing_data(self):
        search = {
            "standby": ["recent_tool_error", "tool_failure_event"],
            "max_extra": 1,
        }
        packet = self.fixture(search)
        rows = packet["requests"]
        for i, row in enumerate(rows):
            row["signal_values"] = {
                "conversation:again": int(i == 0),
                "conversation:deadline": 0,
            }
        del rows[-1]["signal_values"]["conversation:deadline"]
        proof = packet["tool_policy_replay"]
        proof["requests_sha256"] = replay.fingerprint(rows)
        extra = next(
            k
            for k, c in self.candidates.items()
            if "tool_search" in c["proposal"]["space"]
        )
        mask = "1" + "0" * 2 + "1" + "0" * (len(rows) - 4)
        proof["routes"][extra] = {"strong_mask": mask, "strong_calls": 2}
        proof.pop("sha256")
        proof["sha256"] = replay.fingerprint(proof)
        self.packet.write_text(json.dumps(packet), encoding="utf-8")
        scope = {
            r["request_id"]: ("seen" if i < 3 else "new" if i == 3 else "missing")
            for i, r in enumerate(rows)
        }
        parent = {
            "record_id": "base",
            "split": "dev",
            "recipe": "r",
            "public_model": "chat",
            "strong_model": "large",
            "config_sha256": self.base,
            "cases": {
                task: {"correct": task == "seen", "seconds": 1}
                for task in set(scope.values())
            },
        }
        ledger = SimpleNamespace(
            measure=lambda ident: parent, path=self.root / "ledger.jsonl"
        )
        with (
            patch.object(loop, "verify_evidence"),
            patch.object(loop, "verify"),
            patch.object(loop, "history_warnings", return_value=[]),
            patch.object(loop, "baseline_config", return_value=self.doc),
            patch.object(loop, "released_assignments", return_value=set()),
            patch.object(loop, "check_visible"),
            patch.object(exposure, "request_scope", return_value=scope),
        ):
            tree = search_tree.build(
                ledger, "base", fast="small", signal_evidence=self.packet
            )
            indices = stages._indices(tree)
            report = coverage.summarize(tree, parent, self.packet, indices)
            self.assertEqual(report["tool_search"]["newly_reached_failures"], ["new"])
            self.assertEqual(report["tool_search"]["extra_requests"], 1)
            self.assertTrue(report["tool_search"]["limit_reached"])
            self.assertEqual(report["by_task"]["seen"]["parent_trigger"], "matched")
            self.assertEqual(report["by_task"]["new"]["parent_trigger"], "no_match")
            self.assertEqual(report["by_task"]["missing"]["parent_trigger"], "unknown")
            impact = next(v for v in report["classes"] if v["extra_edits"])
            self.assertEqual(
                (
                    impact["passed_tasks"],
                    impact["failed_tasks"],
                    impact["strong_call_delta"],
                ),
                (1, 1, 2),
            )
            # A narrower active stage cannot claim coverage from an excluded edit.
            indices.pop(self.candidates[extra]["class_id"])
            limited = coverage.summarize(tree, parent, self.packet, indices)
            self.assertEqual(limited["tool_search"]["newly_reached_tasks"], [])
            self.assertIn("new", limited["uncovered_failures"])

    def test_every_native_edit_can_be_planned_and_signed_against_its_own_vector(self):
        from recipe_lab.evidence.signature import _declared_value
        from recipe_lab.planning.planning_space import native_edits

        packet = self.fixture(
            {
                "standby": ["tool_failure_event", "recent_tool_error"],
                "structures": ["operator", "pair", "branch"],
            }
        )
        scope = {r["request_id"]: str(i % 2) for i, r in enumerate(packet["requests"])}

        def changed(proposal, scope):
            space = proposal["space"]
            value = _declared_value(space, str(proposal["value"]))
            return exposure.changed_requests(
                self.doc,
                space["action"],
                json.dumps(space).encode(),
                value,
                self.packet,
                public="chat",
                strong="large",
                fast="small",
                base_sha=self.base,
                scope=scope,
            )

        for key, c in self.candidates.items():
            proposal = c["proposal"]
            edits = native_edits(
                self.doc,
                json.dumps(proposal["space"]).encode(),
                public_model="chat",
                base_sha=self.base,
                strong="large",
                fast="small",
            )
            self.assertIn(key, {native_action.config_hash(doc) for _, doc in edits})
            result = changed(proposal, scope)
            self.assertEqual(result["native_replay"]["candidate_sha256"], key)
            self.assertEqual(result["observed"], len(scope))
            self.assertEqual(result["unknown"], 0)
            self.assertEqual(
                result["changed_requests"],
                packet["tool_policy_replay"]["routes"][key]["strong_calls"],
            )
            self.assertEqual(
                sum(row["changed"] for row in result["by_task"].values()),
                result["changed_requests"],
            )
        with self.assertRaisesRegex(ValueError, "development scope"):
            changed(proposal, dict(scope, missing="unseen"))
        packet["tool_policy_replay"]["routes"][key]["strong_mask"] = "0"
        self.packet.write_text(json.dumps(packet), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "stale"):
            changed(proposal, scope)
        packet.pop("tool_policy_replay")
        self.packet.write_text(json.dumps(packet), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "native tool-policy replay required"):
            changed(proposal, scope)

    def test_recovery_extension_of_simple_tool_triggers_remains_editable(self):
        from recipe_lab.actions.tool_recovery import recovery_recipe

        lane = self.doc["recipes"][0]["decisions"][0]
        del lane["tool_turn_hold"]
        extended = recovery_recipe(
            self.doc, strong_decision=lane["name"], repeat_limit=2, hold_steps=1
        )
        tool_policy.validate(extended["recipes"][0], "large", "small")

    def test_stale_changes_to_packet_or_routes_are_rejected(self):
        for field in ("requests", "routes"):
            p = self.fixture()
            if field == "requests":
                p["requests"][0]["request_id"] = "different"
            else:
                p["tool_policy_replay"]["routes"].pop(self.base)
            self.packet.write_text(json.dumps(p), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "stale"):
                search_tree.tool_preview(
                    self.config,
                    self.packet,
                    public="chat",
                    strong="large",
                    fast="small",
                )

    def test_reenable_one_trigger_and_leave_siblings_untouched(self):
        disabled = next(
            c["proposal"]
            for c in self.candidates.values()
            if c["proposal"]["space"].get("signal") == "deadline"
        )
        child, _ = self.apply(disabled)
        base = native_action.config_hash(child)
        enabled = next(
            p
            for p in tool_policy.proposals(child, "chat", "large", "small", base)
            if p["value"] == "on"
        )
        restored, _ = native_action.apply(
            child,
            json.dumps(enabled["space"]).encode(),
            "on",
            public_model="chat",
            config_sha256=base,
        )
        self.assertEqual(restored, self.doc)

    def test_recompute_equivalence_when_new_evidence_separates_aliases(self):
        p = self.fixture()
        proof = p["tool_policy_replay"]
        p["requests"].append({**p["requests"][0], "request_id": "new-prefix"})
        proof["requests_sha256"] = replay.fingerprint(p["requests"])
        for sha, route in proof["routes"].items():
            candidate = self.candidates.get(sha, {})
            space = candidate.get("proposal", {}).get("space", {})
            hit = (
                space.get("signal") == "again" and space.get("action") == "tool_policy"
            )
            route["strong_mask"] += "1" if hit else "0"
            route["strong_calls"] += int(hit)
        proof.pop("sha256")
        proof["sha256"] = replay.fingerprint(proof)
        self.packet.write_text(json.dumps(p), encoding="utf-8")
        report = search_tree.tool_preview(
            self.config, self.packet, public="chat", strong="large", fast="small"
        )
        self.assertEqual(len(report["behaviors"]), 4)

    @unittest.skipUnless(
        os.environ.get("RECIPE_LAB_TOOL_REPLAY_BIN"), "requires native replay binary"
    )
    def test_native_generation_search_binds_caller_to_the_correct_request(self):
        self.doc["recipes"][0]["decisions"][0].pop("tool_turn_hold")
        self.config.write_text(
            yaml.safe_dump(self.doc, sort_keys=False), encoding="utf-8"
        )
        p = packet(2)
        prefixes = []
        for i, row in enumerate(p["requests"]):
            row["generation"] = {"completion_tokens": 200}
            request = {
                "model": "chat",
                "messages": [{"role": "user", "content": "private payload"}],
            }
            if i:
                request["max_tokens"] = 256
                row["generation"]["output_limit"] = 256
            prefixes.append(
                json.dumps(
                    {
                        "request_id": row["request_id"],
                        "sequence": i + 1,
                        "session": "one",
                        "request": request,
                    }
                )
            )
        self.packet.write_text(json.dumps(p), encoding="utf-8")
        self.prefixes.write_text("\n".join(prefixes), encoding="utf-8")
        result = replay.replay(
            self.config,
            self.packet,
            self.prefixes,
            os.environ["RECIPE_LAB_TOOL_REPLAY_BIN"],
            "chat",
            "large",
            "small",
            search={
                "generation": {
                    "decisions": ["other"],
                    "max_tokens_limit": [128],
                    "default_max_tokens": [128],
                }
            },
        )
        self.assertNotIn("private payload", json.dumps(result))
        self.packet.write_text(json.dumps(result), encoding="utf-8")
        preview = search_tree.tool_preview(
            self.config, self.packet, public="chat", strong="large", fast="small"
        )
        changes = {}
        for item in preview["candidates"]:
            proposal = item["proposal"]
            space = proposal["space"]
            if space["action"] != "generation_limit":
                continue
            changed = exposure.changed_requests(
                self.doc,
                space["action"],
                json.dumps(space).encode(),
                proposal["value"],
                self.packet,
                public="chat",
                strong="large",
                fast="small",
                base_sha=digest(self.config.read_bytes()),
                scope={"req-0": "a", "req-1": "b"},
            )
            changes[space["field"]] = [r["request_id"] for r in changed["changed_rows"]]
        self.assertEqual(
            changes, {"default_max_tokens": ["req-0"], "max_tokens_limit": ["req-1"]}
        )
        result["requests"][0]["generation"]["caller"]["output_limit"] = 256
        self.packet.write_text(json.dumps(result), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "stale"):
            search_tree.tool_preview(
                self.config, self.packet, public="chat", strong="large", fast="small"
            )

    @unittest.skipUnless(
        os.environ.get("RECIPE_LAB_TOOL_REPLAY_BIN"), "requires native replay binary"
    )
    def test_native_helper_without_parent_hold(self):
        self.doc["recipes"][0]["decisions"][0].pop("tool_turn_hold")
        self.doc["recipes"][0]["decisions"][1]["plugins"] = [
            {
                "type": "request_params",
                "configuration": {
                    "reasoning_budget_tokens": 128,
                    "max_tokens_limit": 512,
                },
            }
        ]
        self.config.write_text(yaml.safe_dump(self.doc), encoding="utf-8")
        p = packet(2)
        self.packet.write_text(json.dumps(p), encoding="utf-8")
        with self.prefixes.open("w", encoding="utf-8") as out:
            for i, r in enumerate(p["requests"]):
                obj = {
                    "request_id": r["request_id"],
                    "sequence": i + 1,
                    "session": "anonymous",
                    "request": {
                        "model": "chat",
                        "messages": [{"role": "user", "content": "private payload"}],
                    },
                }
                out.write(json.dumps(obj) + "\n")
        result = replay.replay(
            self.config,
            self.packet,
            self.prefixes,
            os.environ["RECIPE_LAB_TOOL_REPLAY_BIN"],
            "chat",
            "large",
            "small",
        )
        self.assertNotIn("private payload", json.dumps(result))
        vectors = result["tool_policy_replay"]["routes"].values()
        self.assertEqual(sum(v.get("policy_mask") == "11" for v in vectors), 4)
        self.assertTrue(
            all(
                r["strong_calls"] == 0
                for r in result["tool_policy_replay"]["routes"].values()
            )
        )
