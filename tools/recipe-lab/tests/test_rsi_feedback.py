import json

from recipe_lab.rsi.feedback import (
    AnswerKeyGrader,
    FeedbackIntake,
    PairwiseJudgeGrader,
    RouterLLM,
)
from recipe_lab.rsi.feedback.graders import _opaque
from recipe_lab.rsi.live.outcomes import join_outcomes


def test_intake_validates_deduplicates_and_joins_to_replay(tmp_path):
    fi = FeedbackIntake(tmp_path / "o.jsonl")
    assert fi.submit("r1", "m", "good_fit", source="user")
    assert not fi.submit(
        "r1", "m", "underpowered", source="user"
    )  # a duplicate never overwrites
    assert fi.submit("r1", "m", "underpowered", source="verifier")
    try:
        fi.submit("r1", "m", "meh", source="user")
        raise AssertionError("bad verdict accepted")
    except ValueError:
        pass
    again = FeedbackIntake(tmp_path / "o.jsonl")
    assert not again.submit("r1", "m", "good_fit", source="user")  # survives restart
    rec = [{"id": "r1", "selected_model": "m"}]
    out = join_outcomes(lambda: rec, tmp_path / "o.jsonl")()
    assert [o["verdict"] for o in out[0]["outcomes"]] == ["good_fit", "underpowered"]


def test_answer_key_grader():
    g = AnswerKeyGrader(lambda r: r.get("answer"), lambda t: (t.strip()[:1] or None))
    assert g.grade({"answer": "B"}, "B. because") == "good_fit"
    assert g.grade({"answer": "B"}, "C") == "underpowered"
    assert g.grade({}, "C") is None


def test_router_llm_records_which_model_served_and_its_replay_id():
    seen = {}

    def transport(body):
        seen.update(body)
        return {"choices": [{"message": {"content": "FIRST"}}]}, {
            "x-vsr-replay-id": "rid",
            "x-vsr-selected-model": "big",
        }

    llm = RouterLLM(transport=transport)
    assert llm.chat([{"role": "user", "content": "hi"}]) == "FIRST"
    assert (
        seen["model"] == "vllm-sr/rsi-internal"
        and llm.last_replay_id == "rid"
        and llm.last_model == "big"
    )


def test_pairwise_judge_grades_the_winner_and_ignores_slot_bias(tmp_path):
    key = "k"
    ex = {
        "id": "e1",
        "lineage": {"replay_id": "rep1"},
        "primary": {"model": "strong"},
        "shadows": [{"model": "cheap"}],
    }
    arm_p, arm_s = _opaque(key, "arm", "e1", "0", "true"), _opaque(
        key, "arm", "e1", "0", "false"
    )
    mk = lambda i, a, b: {
        "id": i,
        "pair": "p",
        "input": "q",
        "first": {"arm": a, "text": a},
        "second": {"arm": b, "text": b},
    }
    tasks = [mk("t0", arm_p, arm_s), mk("t1", arm_s, arm_p)]

    def fetch(url):
        return {"examples": [ex]} if "judge-tasks" not in url else {"tasks": tasks}

    class Judge:  # always prefers the primary's text, in whichever slot it appears
        def chat(self, messages, **kw):
            body = messages[-1]["content"]
            first = body.split("FIRST answer:\n")[1].split("\n\nSECOND")[0]
            return "FIRST" if first == arm_p else "SECOND"

    fi = FeedbackIntake(tmp_path / "o.jsonl")
    done = PairwiseJudgeGrader(
        "http://x", Judge(), fi, blinding_key=key, fetch=fetch
    ).run()
    assert done["recorded"] == 2
    with open(tmp_path / "o.jsonl") as fh:
        lines = [json.loads(l) for l in fh]
    assert {(l["target_ref"], l["verdict"]) for l in lines} == {
        ("strong", "good_fit"),
        ("cheap", "underpowered"),
    }

    class Slot:  # always says FIRST: follows the slot, so carries no information
        def chat(self, messages, **kw):
            return "FIRST"

    fi2 = FeedbackIntake(tmp_path / "o2.jsonl")
    d2 = PairwiseJudgeGrader(
        "http://x", Slot(), fi2, blinding_key=key, fetch=fetch
    ).run()
    assert d2["recorded"] == 0 and d2["disagree"] == 1


def test_internal_entrypoint_is_rendered_and_separate_from_evolved_recipe():
    from recipe_lab.rsi.live.renderer import INTERNAL_ALIAS, render_router_config

    doc = {"recipes": [{"name": "x", "decisions": []}]}
    cfg = render_router_config({}, doc, internal_models=["a", "b"])
    names = {r["name"] for r in cfg["recipes"]}
    assert names == {"rsi", "rsi-internal"}
    assert any(
        INTERNAL_ALIAS in e["model_names"] and e["recipe"] == "rsi-internal"
        for e in cfg["entrypoints"]
    )
    again = render_router_config(cfg, doc, internal_models=["a", "b"])
    assert len(again["recipes"]) == 2 and len(again["entrypoints"]) == 2


def test_internal_calls_are_labeled_by_what_their_work_achieved(tmp_path):
    from recipe_lab.rsi.extend import PluginWriter
    from recipe_lab.rsi.extend.admission import AdmissionReport

    class Llm:
        last_replay_id, last_model = "w1", "small"

        def chat(self, m, **kw):
            return "```python\ndef propose(r):\n    return []\n```"

    fi = FeedbackIntake(tmp_path / "o.jsonl")
    PluginWriter(
        Llm(), lambda s: AdmissionReport(False, "no", 3, 0), rounds=1, intake=fi
    ).write("b")
    with open(tmp_path / "o.jsonl") as fh:
        lines = [json.loads(l) for l in fh]
    assert lines == [
        {
            "replay_id": "w1",
            "target_ref": "small",
            "verdict": "underpowered",
            "source": "plugin_admission",
        }
    ]


def test_internal_recipe_moves_to_cheapest_model_that_labels_show_is_good_enough():
    from recipe_lab.rsi.live.renderer import rank_internal

    rec = lambda m, ok: {
        "selected_model": m,
        "outcomes": [
            {
                "target": "model",
                "target_ref": m,
                "verdict": "good_fit" if ok else "underpowered",
            }
        ],
    }
    models = ["s", "m", "l"]
    assert rank_internal(models, []) == ["l", "m", "s"]  # cold start: strongest first
    bad = [
        rec("s", i % 5 == 0) for i in range(20)
    ]  # small is mostly wrong: not trusted
    assert rank_internal(models, bad) == ["l", "m", "s"]
    good = bad + [rec("m", i % 10 != 0) for i in range(20)]
    assert rank_internal(models, good) == ["m", "l", "s"]
