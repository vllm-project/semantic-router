import random

from recipe_lab.rsi.extend import (
    PluginProposer,
    PluginStore,
    PluginWriter,
    SandboxError,
    admit,
    run_plugin,
)
from recipe_lab.rsi.models import CaseResult, ResolvedGoal

GOOD = """
import copy
def propose(request):
    d = copy.deepcopy(request["document"])
    x = d["recipes"][0]["x"]
    d["recipes"][0]["x"] = x + 0.5 * (0.5 - x)
    return [{"document": d, "summary": "toward 0.5"}]
"""
BAD = GOOD.replace("x + 0.5 * (0.5 - x)", "x + 0.3")
CRASH = "def propose(request):\n    raise ValueError('boom')\n"
SPY = "def propose(request):\n    open('/etc/passwd').read()\n    return []\n"
NET = "import socket\ndef propose(request):\n    socket.create_connection(('127.0.0.1', 9), 1)\n    return []\n"
LOOP = "def propose(request):\n    while True:\n        pass\n"


class Backend:
    def run(self, doc, split, *, epoch=0):
        x = doc["recipes"][0]["x"]
        q = max(0.0, 1.0 - abs(x - 0.5))
        return [CaseResult(case_id=str(i), correct=q, cost=1.0) for i in range(4)]


def goal():
    from recipe_lab.rsi.models import AutonomyMode

    return ResolvedGoal(
        intent_name="t",
        profile="quality_first",
        autonomy=next(iter(AutonomyMode)),
        constraints={},
        objectives={},
        inventory_digest="",
    )


def scen(n=5):
    r = random.Random(1)
    return [
        {"recipes": [{"name": "r", "x": r.random() * 0.4 + (0.6 if i % 2 else 0)}]}
        for i in range(n)
    ]


def test_sandbox_blocks_files_network_and_runaway():
    for src in (SPY, NET):
        try:
            run_plugin(src, {}, timeout=5)
            raise AssertionError("not blocked")
        except SandboxError as e:
            assert "blocked" in str(e) or "failed" in str(e)
    try:
        run_plugin(LOOP, {}, timeout=1.5)
        raise AssertionError("no timeout")
    except SandboxError as e:
        assert "timeout" in str(e) or "failed" in str(e)
    assert run_plugin(
        "def propose(r):\n    return [{'n': len(r['a'])}]", {"a": [1, 2]}
    ) == [{"n": 2}]


def test_admission_accepts_helpful_rejects_harmful_and_broken():
    be, g = Backend(), goal()
    assert admit(GOOD, be, g, scen(), timeout=5).admitted
    rep = admit(BAD, be, g, scen(), timeout=5)
    assert not rep.admitted
    assert not admit(CRASH, be, g, scen(), timeout=5).admitted


def test_plugin_proposer_emits_only_improving_candidates():
    from recipe_lab.rsi.models import Version

    v = Version(
        id="v0",
        parent_id=None,
        candidate_id=None,
        verdict_ids=[],
        config_digest="",
        resolved_goal_digest="",
        document={"recipes": [{"name": "r", "x": 0.1}]},
    )
    good = PluginProposer("g", GOOD, Backend()).propose([], v, goal(), None, None)
    bad = PluginProposer("b", BAD.replace("+ 0.3", "- 0.3"), Backend()).propose(
        [], v, goal(), None, None
    )
    assert len(good) == 1 and good[0].proposer == "g" and not bad


def test_writer_revises_until_admitted_and_store_demotes_useless(tmp_path):
    drafts = iter([f"```python\n{CRASH}```", f"```python\n{GOOD}```"])

    class Llm:
        def chat(self, messages, **kw):
            return next(drafts)

    be, g = Backend(), goal()
    src, hist = PluginWriter(Llm(), lambda s: admit(s, be, g, scen(), timeout=5)).write(
        "make it better"
    )
    assert src and [h["admitted"] for h in hist] == [False, True]
    st = PluginStore(tmp_path)
    st.save("p", src, hist[-1]["report"])
    assert [n for n, _ in st.active()] == ["p"] and st.is_known("p", src)
    st.record("p", 3, 0)
    st.record("p", 4, 0)
    assert st.active() == []
