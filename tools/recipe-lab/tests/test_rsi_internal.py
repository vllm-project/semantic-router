from __future__ import annotations

from recipe_lab.rsi.live.internal import InternalLoop, _passed
from recipe_lab.rsi.live.renderer import INTERNAL_ALIAS, internal_recipe, rank_internal
from recipe_lab.rsi.models import Verdict, VerdictResult


class FakeStore:
    def __init__(self):
        self._active = []
        self.saved = []

    def active(self):
        return list(self._active)

    def save(self, name, src, report):
        self._active.append((name, src))
        self.saved.append((name, report))

    def record(self, name, proposed, passed):
        pass


class FakeLLM:
    def __init__(self):
        self.calls = 0
        self.last_replay_id = "rid1"
        self.last_model = "cheap"

    def chat(self, messages, **kw):
        self.calls += 1
        return "4"


class FakeIntake:
    def __init__(self):
        self.rows = []

    def submit(self, rid, model, verdict, *, source, metadata=None):
        self.rows.append((rid, model, verdict, source))
        return True


def test_internal_recipe_shadows_other_models():
    r = internal_recipe(["strong", "mid", "cheap"], explore=0.25)
    assert r["name"] == "rsi-internal"
    shadow = r["decisions"][0]["plugins"][0]["configuration"]["shadow"]
    assert shadow["models"] == ["mid", "cheap"] and shadow["sample_rate"] == 0.25


def test_rank_internal_promotes_cheap_when_proven():
    def labeled(n, model, verdict="good_fit"):
        return [
            {
                "selected_model": model,
                "outcomes": [
                    {"target": "model", "target_ref": model, "verdict": verdict}
                ],
            }
            for _ in range(n)
        ]

    order = rank_internal(["cheap", "strong"], labeled(15, "cheap"))
    assert order[0] == "cheap"
    # cold start without evidence: strongest first (reversed cost order)
    assert rank_internal(["cheap", "strong"], [])[0] == "strong"


def test_passed_ignores_inconclusive():
    vs = [
        Verdict(
            id="a", candidate_id="c", tier="replay", result=VerdictResult.INCONCLUSIVE
        ),
        Verdict(id="b", candidate_id="c", tier="shadow", result=VerdictResult.PASS),
    ]
    assert _passed(vs)
    vs.append(Verdict(id="c", candidate_id="c", tier="live", result=VerdictResult.FAIL))
    assert not _passed(vs)


def test_probe_labels_through_router_llm(tmp_path):
    class Orch:
        versions = type("V", (), {"get_active": staticmethod(lambda: None)})()
        telemetry = {"backend": None}
        intent = type("I", (), {"long_loop": type("L", (), {"proposers": []})()})()
        registry = type("R", (), {"update": staticmethod(lambda *a, **k: None)})()
        actuator = type("A", (), {"apply": staticmethod(lambda *a, **k: None)})()

    class S:
        agent_plugins = 0
        internal_llm = True
        outcomes_path = str(tmp_path / "o.jsonl")
        router_url = "http://x"

    intake = FakeIntake()
    llm = FakeLLM()
    loop = InternalLoop(
        Orch(), S(), FakeStore(), bench=lambda *a: None, llm=llm, intake=intake
    )
    out = loop.probe(n=1)
    assert out[0]["correct"] and intake.rows[0][:3] == ("rid1", "cheap", "good_fit")
    assert llm.calls == 1


def test_alias_constant():
    assert INTERNAL_ALIAS == "vllm-sr/rsi-internal"
