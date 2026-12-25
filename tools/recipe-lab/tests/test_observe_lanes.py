"""observe-lanes (C2 template path) unit tests.

The template is the checkout's software-engineering recipe; probe_records is
faked by the CLI tests, so the suite needs no stack.
"""

from __future__ import annotations

import pytest
import yaml
from recipe_lab.authoring.recipe_template import template_info
from recipe_lab.run import observe_lanes as ol


@pytest.fixture(scope="module")
def template():
    return template_info(recipe="software-engineering")


def test_observation_bindings_fill_every_group_with_distinct_placeholders(template):
    bindings, count = ol.observation_bindings(template)
    assert set(bindings) == set(template["groups"])
    assert count == max(info["positions"] for info in template["groups"].values())
    assert bindings["fast"] == [
        f"{ol.PLACEHOLDER_PREFIX}-1",
        f"{ol.PLACEHOLDER_PREFIX}-2",
    ]
    assert bindings["vision"] == [f"{ol.PLACEHOLDER_PREFIX}-1"]


def test_placeholders_meet_every_group_and_declare_no_decision_model(template):
    config = ol.observation_providers_config(
        placeholder_count=2, backend_endpoint="127.0.0.1:8000"
    )
    models = config["providers"]["models"]
    assert [m["name"] for m in models] == [
        f"{ol.PLACEHOLDER_PREFIX}-1",
        f"{ol.PLACEHOLDER_PREFIX}-2",
    ]
    assert "model_catalog" not in config["global"]
    for info in template["groups"].values():
        needs = info["requirement"]
        for model in models:
            assert set(needs["capabilities"]) <= set(model["capabilities"])
            assert model["context_window_size"] >= (needs["min_context_window"] or 0)


def test_lane_requirements_come_from_the_template(template):
    assert ol.lane_requirements(template, "pictures")["capabilities"] == ("vision",)
    assert ol.lane_requirements(template, "plan")["min_context_window"] == 131072
    assert ol.lane_requirements(template, "absent") == {
        "capabilities": (),
        "min_context_window": None,
    }


def test_observation_config_serves_the_recipe_with_replay_and_no_cache(
    template, tmp_path
):
    result = ol.build_observation_config(
        template=template,
        out_dir=tmp_path,
        backend_endpoint="127.0.0.1:8000",
        listener_port=18899,
    )
    config = yaml.safe_load(
        (tmp_path / "observe-config.yaml").read_text(encoding="utf-8")
    )
    assert config["listeners"][0]["port"] == 18899
    (recipe,) = config["recipes"]
    assert recipe["name"] == "software-engineering"
    assert {d["name"] for d in recipe["decisions"]} == set(template["lanes"])
    (entrypoint,) = [e for e in config["entrypoints"] if e["recipe"] == recipe["name"]]
    assert ol.OBSERVE_MODEL_NAME in entrypoint["model_names"]
    assert config["global"]["services"]["router_replay"] == {
        "store_backend": "memory",
        "async_writes": False,
    }
    assert {"type": "router_replay", "configuration": {"enabled": True}} in config[
        "global"
    ]["plugins"]
    assert "system" in config["global"]["model_catalog"]
    for model in config["providers"]["models"]:
        assert model["name"].startswith(ol.PLACEHOLDER_PREFIX)
        assert model["backend_refs"][0]["endpoint"] == "127.0.0.1:8000"
    plugins = [p for d in recipe["decisions"] for p in d.get("plugins") or []]
    assert not any(p.get("type") == "response_cache" for p in plugins)
    assert result["placeholder_bindings"] == ol.observation_bindings(template)[0]
    assert (
        yaml.safe_load((tmp_path / "bindings-observe.yaml").read_text())
        == result["placeholder_bindings"]
    )


def test_lane_rows_join_by_request_id_and_count_missing():
    cases = [{"case_id": f"case-{i}"} for i in range(4)]
    records = [
        {"request_id": f"{ol.REQUEST_ID_PREFIX}case-{i}", "decision": lane}
        for i, lane in enumerate(["code", "fast", "standard"])
    ]
    rows, stats = ol.lane_rows_from_records(records, cases)
    assert [(row["case_id"], row["lane"]) for row in rows] == [
        ("case-0", "code"),
        ("case-1", "fast"),
        ("case-2", "standard"),
    ]
    assert stats["missing"] == 1  # case-3 produced no record
    # The lane is the record's decision name verbatim - no `other` folding.
    assert all(row["lane"] != "other" for row in rows)


def test_write_lanes_is_byte_stable(tmp_path):
    rows = [
        {"case_id": "b", "lane": "fast", "confidence": None},
        {"case_id": "a", "lane": "code", "confidence": 0.5},
    ]
    text1 = ol.write_lanes(rows, tmp_path / "lanes-1.jsonl")
    text2 = ol.write_lanes(list(reversed(rows)), tmp_path / "lanes-2.jsonl")
    assert text1.read_bytes() == text2.read_bytes()
    assert (
        text1.read_text(encoding="utf-8").splitlines()[0].startswith('{"case_id": "a"')
    )
