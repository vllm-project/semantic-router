"""Verify the closed loop from native session receipts to one proposal."""

import json
from pathlib import Path

import pytest
import yaml
from recipe_lab.evidence import signal_evidence
from recipe_lab.search import delivery_replay as dr
from recipe_lab.search import delivery_search, rule_replay, search_tree
from tests.test_maintained_recipes import bound
from tests.test_recipe_draft import FAST, PUBLIC, STRONG


def inputs(tmp, doc, scenarios):
    config = tmp / "parent.yaml"
    config.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    packet = tmp / "packet.json"
    prefixes = tmp / "prefixes.jsonl"
    rows = []
    with prefixes.open("w") as stream:
        for i, (decision, model, messages) in enumerate(scenarios):
            key = f"r{i:04}"
            rows.append(
                {
                    "request_id": key,
                    "decision": decision,
                    "selected_model": model,
                    "duration_ms": 5,
                }
            )
            stream.write(
                json.dumps(
                    {
                        "request_id": key,
                        "session": "abc",
                        "sequence": i + 1,
                        "split": "dev",
                        "request": {
                            "model": PUBLIC,
                            "messages": messages,
                            "max_tokens": 321,
                        },
                    }
                )
                + "\n"
            )
    packet.write_text(
        json.dumps(
            {
                "schema": signal_evidence.SCHEMA,
                "requests": rows,
                "prefixes_sha256": dr.digest(prefixes.read_bytes()),
                "split": "dev",
                "router_config_sha256": dr.digest(config.read_bytes()),
            }
        )
    )
    return config, packet, prefixes


def test_boundary_probes_follow_observed_negative_choices_only():
    from recipe_lab.actions import maintained

    key = "systemone:topic:detail"
    observed = [
        {"signals": {"decision": ["topic:other"]}, "signal_values": {key: i / 100}}
        for i in range(1, 33)
    ]
    extra = [
        {"signals": {"decision": ["topic:detail"]}, "signal_values": {key: 0.85}},
        {"signals": {"decision": ["unrelated:a"]}, "signal_values": {key: 0.41}},
        {"ladder_move": "hold", **observed[0], "signal_values": {key: 0.37}},
        {"signal_values": {key: None}},
    ]
    cuts = list(maintained._boundaries(observed, key, None, 2))
    assert len(cuts) == 2 and 0 < cuts[1] < cuts[0] < 0.32
    assert cuts == list(
        maintained._boundaries(extra + observed[::-1] + observed, key, None, 2)
    )
    assert not list(maintained._boundaries(extra, key, None, 2))
    assert not list(maintained._boundaries(observed[:1], key, None, 2))
    assert all(cut < 0.2 for cut in maintained._boundaries(observed, key, 0.2, 2))


def test_boundary_probes_diversify_shared_scores_before_repeating_consumers():
    from recipe_lab.actions import maintained

    def site(key, rank, size, lane):
        return key, rank, size, {"space": {"target": [lane]}}

    shared = [
        site("first", 0, 4, "nested"),
        site("first", 1, 2, "short"),
        site("first", 0, 2, "short"),
        site("other", 0, 5, "independent"),
    ]
    order = list(maintained._probe_order(shared, [{"decision": "nested"}]))
    assert [p["space"]["target"][0] for p in order] == [
        "short",
        "independent",
        "nested",
        "short",
    ]


def test_boundary_menu_is_bounded_reproducible_and_old_proofs_keep_their_menu():
    from recipe_lab.actions import native_action

    doc, _, _ = bound()
    rows = [
        {
            "decision": "implement",
            "signals": {"decision": ["complexity:medium"]},
            "signal_values": {"systemone:complexity:hard": i / 100},
        }
        for i in range(1, 33)
    ]
    sha = native_action.config_hash(doc)

    def menu(options):
        return dr.inventory(doc, PUBLIC, STRONG, FAST, sha, search=options, rows=rows)

    options = {"max_candidates": 16}
    old = menu({**options, "boundary_probes": 0})
    current = menu(options)
    assert len(old) == len(current) == 16
    assert list(old) == list(menu(dr.recorded_options({"search_options": options})))
    assert list(old) != list(current)
    assert list(current) == list(
        menu(
            dr.recorded_options(
                {
                    "search_options": {
                        **options,
                        "boundary_probes": dr.DEFAULT_BOUNDARY_PROBES,
                    }
                }
            )
        )
    )
    new = [v["proposal"] for k, v in current.items() if k not in old]
    assert new and all(p["space"]["action"] == "rule_probability" for p in new)
    for value in (True, -1, 1.25, dr.MAX_BOUNDARY_PROBES + 1):
        with pytest.raises(ValueError, match="boundary probe"):
            menu({**options, "boundary_probes": value})


def test_native_replay_binds_parent_and_projects_one_tree(tmp_path, monkeypatch):
    doc, t, b = bound()
    steps = [("plan-hard", STRONG, [{"role": "user", "content": "private"}])] * 24
    config, path, prefixes = inputs(tmp_path, doc, steps)
    from recipe_lab.authoring import recipe_variations

    opts = {"max_candidates": 7, "source": recipe_variations.source(t, b, "cpu")}

    def probe(doc, public, binary, cases, expected):
        assert (
            len(cases) == 1
            and cases[0]["requests"][0]["body_fields"]["max_tokens"] == 321
        )
        routes = {d["name"]: d for d in doc["recipes"][0]["decisions"]}
        d = routes["plan-hard"]
        return {
            key: {"decision": d["name"], "selected_model": d["modelRefs"][0]["model"]}
            for key in expected
        }

    monkeypatch.setattr(dr, "_probe", probe)
    result = dr.replay(
        config, path, prefixes, Path(__file__), PUBLIC, STRONG, FAST, search=opts
    )
    assert (
        result["delivery_replay"]["search_options"]["boundary_probes"]
        == dr.DEFAULT_BOUNDARY_PROBES
    )
    assert "boundary_probes" not in opts
    assert "private" not in json.dumps(result)
    packet = tmp_path / "proof.json"
    packet.write_text(json.dumps(result))
    report = search_tree.delivery_preview(
        config, packet, public=PUBLIC, strong=STRONG, fast=FAST
    )
    assert report["rows"] == 24 and len(report["candidates"]) == 7
    assert report["sufficient"]
    result["delivery_replay"]["routes"].pop(result["router_config_sha256"])
    packet.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="stale"):
        search_tree.delivery_preview(
            config, packet, public=PUBLIC, strong=STRONG, fast=FAST
        )


def test_observed_session_feedback_and_unknown_are_distinct():
    for kind in ("turn_relation", "user_feedback"):
        leaf = {"type": kind, "name": "again"}
        assert rule_replay.leaf_state({}, {"signals": {kind: ["again"]}}, leaf)
        assert rule_replay.leaf_state({}, {"signals": {kind: []}}, leaf) is False
        assert rule_replay.leaf_state({}, {"signals": {}}, leaf) is None
        assert (
            rule_replay.leaf_state(
                {},
                {
                    "signals": {kind: ["again"]},
                    "signal_errors": {kind + ":again": "timeout"},
                },
                leaf,
            )
            is None
        )


def test_mismatch_prefix_gaps_and_scope(tmp_path):
    doc, _, _ = bound()
    _, packet, prefixes = inputs(
        tmp_path, doc, [("plan", STRONG, [{"role": "user", "content": "x"}])]
    )
    rows = json.loads(packet.read_text())["requests"]
    item = json.loads(prefixes.read_text())
    for error in ({"sequence": 2}, {"split": "holdout"}, {"request_id": "other"}):
        prefixes.write_text(json.dumps({**item, **error}))
        with pytest.raises(ValueError):
            dr._sessions(prefixes, rows, PUBLIC)
    with pytest.raises(ValueError, match="disagrees"):
        dr._vector(
            doc,
            PUBLIC,
            rows,
            {"r0000": {"decision": "plan", "selected_model": FAST}},
            STRONG,
        )
    with pytest.raises(ValueError, match="signal evaluation"):
        dr._vector(
            doc,
            PUBLIC,
            rows,
            {
                "r0000": {
                    **rows[0],
                    "route_diagnostics": {"signal_errors": {"role": "timeout"}},
                }
            },
            STRONG,
        )


@pytest.mark.parametrize("cancelled", [True, False])
def test_generation_offer_requires_verified_exposure(tmp_path, monkeypatch, cancelled):
    doc, _, _ = bound()
    config, packet, prefixes = inputs(
        tmp_path,
        doc,
        [("plan-hard", STRONG, [{"role": "user", "content": "sample"}])] * 24,
    )
    signals = json.loads(packet.read_bytes())
    for row in signals["requests"]:
        row["generation"] = {"caller": {"output_limit": 321}, "output_limit": 321}
        if cancelled:
            row["client_canceled"] = True
        else:
            row["generation"]["completion_tokens"] = 180
    packet.write_text(json.dumps(signals))

    def probe(doc, public, binary, cases, expected):
        return {
            key: {"decision": "plan-hard", "selected_model": STRONG} for key in expected
        }

    monkeypatch.setattr(dr, "_probe", probe)
    search = {"generation": {"decisions": ["plan-hard"], "max_tokens_limit": [128]}}
    replay = dr.replay(
        config, packet, prefixes, Path(__file__), PUBLIC, STRONG, FAST, search=search
    )
    packet.write_text(json.dumps(replay))
    preview = search_tree.delivery_preview(
        config, packet, public=PUBLIC, strong=STRONG, fast=FAST
    )
    edit = next(
        item
        for item in preview["candidates"]
        if item["proposal"]["space"].get("field") == "max_tokens_limit"
    )
    if cancelled:
        assert edit["stage_exclusion"] == "unverified_generation_exposure"
        assert (preview["exploration_preview"] or {}).get("class_id") != edit[
            "class_id"
        ]
    else:
        assert edit["changed_requests"] == 24
        assert "stage_exclusion" not in edit
        assert preview["exploration_preview"]["class_id"] == edit["class_id"]


def test_adjacent_cuts_at_the_same_midpoint_keep_different_ids(monkeypatch):
    from tests.test_interactions import masked_fixture

    doc, pairs, _, _, args = masked_fixture()
    doc["recipes"][0]["projections"]["mappings"][0]["outputs"] = [
        {"name": "easy", "lt": 0.3},
        {"name": "mid", "gte": 0.3, "lt": 0.7},
        {"name": "hard", "gte": 0.7},
    ]
    proposals = [
        {
            "space": {
                **pairs["B"][1]["space"],
                "upper_band": left,
                "lower_band": right,
                "before": old,
                "allowed_values": [0.5],
            },
            "value": 0.5,
        }
        for left, right, old in [("easy", "mid", 0.3), ("mid", "hard", 0.7)]
    ]
    monkeypatch.setattr(dr, "proposals", lambda *a, **kw: iter(proposals))
    children = dr.inventory(doc, "public", "B", "A", args["base_sha"])
    assert {row["class_id"] for row in children.values()} == {
        "projection:bands:easy:mid:0.5",
        "projection:bands:mid:hard:0.5",
    }


def test_same_model_effort_is_a_delivery_change():
    doc, _, _ = bound()
    row = {"decision": "plan", "selected_model": STRONG, "request_id": "r"}
    before, policy = dr._vector(doc, PUBLIC, [row], {"r": row}, STRONG)
    after, _ = dr._vector(
        doc, PUBLIC, [row], {"r": {**row, "reasoning_effort": "high"}}, STRONG, policy
    )
    diagnostic, _ = dr._vector(
        doc,
        PUBLIC,
        [row],
        {"r": {**row, "ladder_move": "hold", "selection_method": "static"}},
        STRONG,
        policy,
    )
    assert diagnostic["behavior"] == before["behavior"]
    assert diagnostic["policy_mask"] == "0"
    assert before["strong_mask"] == after["strong_mask"] == "1"
    assert before["behavior"] != after["behavior"] and after["policy_mask"] == "1"
    assert next(
        delivery_search._deliveries(
            [row], after, {"family": "reasoning_effort"}, STRONG, FAST
        )
    )[-1]


def test_native_replay_isolates_a_container_management_listener():
    doc, _, _ = bound()
    source = doc["global"].setdefault("services", {})
    source["management_api"] = {"bind_address": "0.0.0.0", "port": 8080}
    local = dr._local_config(doc, PUBLIC, 12421, 3)
    services = local["global"]["services"]
    assert services["management_api"] == {"bind_address": "127.0.0.1"}
    assert services["router_replay"]["store_backend"] == "memory"
    assert source["management_api"]["bind_address"] == "0.0.0.0"


def test_interleaved_session_headers_maintain_scope(tmp_path):
    doc, _, _ = bound()
    _, packet, prefixes = inputs(
        tmp_path, doc, [("plan", STRONG, [{"role": "user", "content": "x"}])] * 4
    )
    rows = json.loads(packet.read_text())["requests"]
    items = list(map(json.loads, prefixes.read_text().splitlines()))
    for item, conversation in zip(items, [None, "one", "two", "one"], strict=True):
        item["conversation"] = conversation
    prefixes.write_text("\n".join(map(json.dumps, items)))
    (case,), _, _ = dr._sessions(prefixes, rows, PUBLIC)
    assert [r["conversation"] for r in case["requests"]] == [
        None,
        dr.digest(b"one"),
        dr.digest(b"two"),
        dr.digest(b"one"),
    ]


def test_replay_preserves_client_on_wire_and_checks_observed_identity(
    tmp_path, monkeypatch
):
    import urllib.request
    from contextlib import nullcontext
    from types import SimpleNamespace

    from recipe_lab.run import runner

    doc, _, _ = bound()
    _, packet, prefixes = inputs(
        tmp_path, doc, [("plan", STRONG, [{"role": "user", "content": "x"}])]
    )
    rows = json.loads(packet.read_text())["requests"]
    item = {**json.loads(prefixes.read_text()), "user_agent": "example-cli/2.1"}
    prefixes.write_text(json.dumps(item))
    (case,), _, _ = dr._sessions(prefixes, rows, PUBLIC)
    request = case["requests"][0]
    sent = []

    def transmit(req, timeout):
        sent.append(req)
        return nullcontext(SimpleNamespace(status=200, read=lambda _: b""))

    monkeypatch.setattr(urllib.request, "urlopen", transmit)
    runner._post_messages("http://127.0.0.1", PUBLIC, timeout=1, **request)
    assert sent[0].get_header("User-agent") == "example-cli/2.1"
    assert "user_agent" not in json.loads(sent[0].data)

    record = {**rows[0], "agent": {"harness": "example", "request_class": "main"}}
    rows[0]["client_sha256"] = signal_evidence.client_fingerprint(record)
    dr._vector(doc, PUBLIC, rows, {"r0000": record}, STRONG)
    for agent in (None, {"harness": "example", "request_class": "auxiliary"}):
        with pytest.raises(ValueError, match="client or request class"):
            dr._vector(doc, PUBLIC, rows, {"r0000": {**record, "agent": agent}}, STRONG)


@pytest.mark.parametrize(
    "agent", ["", "  ", "app/1\r\nX-Other: bad", "x" * 513, {"raw": "map"}]
)
def test_replay_rejects_invalid_client_identifier(agent):
    from recipe_lab.evidence.replay_export import replay_user_agent

    with pytest.raises(ValueError, match="invalid replay User-Agent"):
        replay_user_agent(agent)


def test_session_probes_weight_independent_sessions_and_preserve_old_proofs():
    from recipe_lab.actions import maintained

    key = "systemone:kind:change"
    lane = {"name": "promote", "modelRefs": [{"model": "expert"}], "priority": 12}
    rows = [
        {
            "session_sha256": str(i),
            "decision": "base",
            "selected_model": "small",
            "signals": {"decision": ["kind:keep"]},
            "signal_values": {key: i / 10},
        }
        for i in range(1, 10)
    ]

    def cuts(packet):
        return list(maintained._session_cuts(packet, lane, key, None, 2))

    assert cuts(rows) == [(9, 0.65), (9, 0.35)]
    extra = [
        dict(rows[-1], session_sha256="other", **fields)
        for fields in (
            {"ladder_move": "hold"},
            {"decision_priority": 13},
            {"selected_model": "expert"},
            {"signals": {"decision": ["kind:change"]}},
        )
    ]
    assert cuts(rows[::-1] + rows[:1] * 100 + extra) == cuts(rows)
    assert not cuts([{**r, "session_sha256": "one"} for r in rows])
    assert (
        dr.recorded_options({"search_options": {"boundary_probes": 1}})[
            "session_probes"
        ]
        == 0
    )
    for value in (True, -1, 1.5, 9):
        with pytest.raises(ValueError, match="session probe"):
            next(
                dr.proposals(
                    {}, PUBLIC, STRONG, FAST, "base", {"session_probes": value}, []
                )
            )


@pytest.mark.parametrize("change", ["body", "session", "order"])
def test_reject_unmeasured_prefixes_before_router(tmp_path, monkeypatch, change):
    doc, _, _ = bound()
    config, packet, prefixes = inputs(
        tmp_path,
        doc,
        [("plan-hard", STRONG, [{"role": "user", "content": "measured"}])] * 24,
    )
    rows = list(map(json.loads, prefixes.read_bytes().splitlines()))
    if change == "body":
        rows[0]["request"]["messages"][0]["content"] = "other"
    elif change == "session":
        for row in rows:
            row.update(session=row["request_id"], sequence=1)
    else:
        rows.reverse()
    prefixes.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(dr, "_probe", lambda *a: pytest.fail("unbound probe"))
    with pytest.raises(ValueError, match="body, session or order"):
        dr.replay(config, packet, prefixes, Path(__file__), PUBLIC, STRONG, FAST)
