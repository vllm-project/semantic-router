"""d3 item-wise proposer: policy view, composition, memory, validity."""

from __future__ import annotations

import re

import pytest

np = pytest.importorskip("numpy")

from recipe_lab.rsi.configspace import default_space
from recipe_lab.rsi.d3 import (
    CountingBackend,
    D3ItemProposer,
    Memory,
    RandomClient,
    RandomSpaceProposer,
    ScriptedClient,
    apply_policy,
    policy_from_doc,
)
from recipe_lab.rsi.d3.policy import DEFAULT, DomPol, Policy
from recipe_lab.rsi.evolve.objective import summarize
from recipe_lab.rsi.models import (
    AutonomyMode,
    IntentSpec,
    ResolvedGoal,
    Verdict,
    VerdictResult,
    Version,
)
from recipe_lab.rsi.realdata.backend import (
    RouterBenchBackend,
    RouterBenchEvidence,
    RouterBenchInventory,
    v0_document,
)
from recipe_lab.rsi.realdata.labels import DOMAINS, domain_of_item, keyword_domain
from recipe_lab.rsi.realdata.matrix import derive_world
from recipe_lab.rsi.validate import real_schema_errors
from tests.test_rsi_realdata import MODELS, make_universe

INTENT = IntentSpec.from_mapping({"spec": {}})
LABELS = list(DOMAINS)


def _goal(floor=0.7):
    g = ResolvedGoal(
        intent_name="t",
        profile="quality_then_cost",
        autonomy=AutonomyMode.AUTO,
        constraints={},
        objectives={},
        inventory_digest="x",
        min_quality=floor,
    )
    g.compute_digest()
    return g


def _version(doc):
    return Version(
        id="v",
        parent_id=None,
        candidate_id=None,
        verdict_ids=[],
        config_digest="d",
        resolved_goal_digest="g",
        document=doc,
    )


def _scripted(state, qs):
    """Pick the cheapest option within 5 points of the best quality."""
    out = {}
    for name, q in qs.items():
        if q["type"] == "noul":
            out[name] = {"type": "noul", "noul": 0.9}
            continue
        opts = []
        for c in q["choices"]:
            m = re.search(r"quality (\d+)%, cost \$([0-9.e+-]+)/1k", c["description"])
            opts.append((c["key"], int(m.group(1)) if m else 0, float(m.group(2)) if m else 0))
        if opts and opts[0][1]:
            best = max(o[1] for o in opts)
            key = min((o for o in opts if o[1] >= best - 5), key=lambda o: o[2])[0]
        else:
            key = q["choices"][1]["key"]
        pr = {c["key"]: 0.02 for c in q["choices"]}
        pr[key] = 1 - 0.02 * (len(pr) - 1)
        out[name] = {"type": "choice", "choice": key, "probabilities": pr}
    return out


@pytest.fixture()
def world():
    b = RouterBenchBackend(make_universe(), seed=1, n_calib=400, n_dev=600, n_live=400)
    doc = v0_document(b)
    holder = {"doc": doc}
    ev = RouterBenchEvidence(b, lambda: holder["doc"])
    return b, doc, ev


def test_policy_roundtrip_is_schema_valid():
    base = {"recipes": [{"name": "r", "decisions": [{"name": "default", "priority": 0,
            "modelRefs": [{"model": "a"}], "algorithm": {"type": "static"}}]}]}
    pol = Policy(
        {
            "math": DomPol("a", "b", 0.85),
            "computer science": DomPol("b"),
            DEFAULT: DomPol("a"),
        }
    )
    doc = apply_policy(base, pol, DOMAINS)
    assert real_schema_errors(doc) == []
    back = policy_from_doc(doc)
    assert back.doms == pol.doms
    # untouched decisions survive and a second apply is idempotent
    assert apply_policy(doc, back, DOMAINS) == doc


def test_apply_policy_declares_domain_signals_once():
    base = {"recipes": [{"decisions": []}]}
    pol = Policy({"law": DomPol("a")})
    doc = apply_policy(apply_policy(base, pol, DOMAINS), pol, DOMAINS)
    sigs = doc["recipes"][0]["signals"]["domains"]
    assert [s["name"] for s in sigs] == ["law"]


def test_domain_mapping_parses_mmlupro_category_and_keywords():
    p = "Answer the following economics question. The last line..."
    assert domain_of_item("mmlupro", p) == "economics"
    assert domain_of_item("livecodebench", "") == "computer science"
    assert domain_of_item("aime", "") == "math"
    assert keyword_domain("The court held the contract void; the plaintiff appealed.") == "law"
    assert keyword_domain("hello there") == "other"


def test_derive_world_uses_data_not_names():
    uni = make_universe()
    w = derive_world(uni)
    assert w.strongest in MODELS and w.second != w.strongest
    assert set(w.price_cut) == {w.strongest, w.second}
    assert 0.0 < w.min_quality < 1.0


def test_d3_proposer_composes_valid_improving_candidates(world):
    b, doc, ev = world
    cb = CountingBackend(b)
    client = ScriptedClient(_scripted)
    prop = D3ItemProposer(
        cb,
        default_space(),
        ev,
        client,
        domain_labels=LABELS,
        budget=32,
        min_share=0.05,
    )
    inv = RouterBenchInventory(b).snapshot(INTENT)
    goal = _goal(0.7)
    cands = prop.propose([], _version(doc), goal, inv, INTENT)
    assert cands, prop.errors
    base = summarize(b.run(doc, "calib"))
    for c in cands:
        assert real_schema_errors(c.document) == []
        assert c.proposer == "d3_items"
        s = summarize(b.run(c.document, "calib"))
        # cheaper at no worse than a small quality loss, or better quality
        assert s["cost"] < base["cost"] or s["quality"] > base["quality"]
    assert client.calls >= 2  # stage 1 and stage 2 requests
    assert 0 < cb.count <= 32 + 4  # budget respected (plus base/full/confident)
    assert prop.rounds[-1]["answered"] > 0


def test_d3_failure_is_not_fatal(world):
    from recipe_lab.rsi.d3 import D3Error

    b, doc, ev = world

    def boom(state, qs):
        raise D3Error("down")

    prop = D3ItemProposer(b, default_space(), ev, ScriptedClient(boom), domain_labels=LABELS)
    inv = RouterBenchInventory(b).snapshot(INTENT)
    assert prop.propose([], _version(doc), _goal(), inv, INTENT) == []
    assert prop.errors


def test_random_client_and_random_space_are_budgeted(world):
    b, doc, ev = world
    cb = CountingBackend(b)
    rs = RandomSpaceProposer(cb, default_space(), ev, domain_labels=LABELS, budget=16)
    inv = RouterBenchInventory(b).snapshot(INTENT)
    rs.propose([], _version(doc), _goal(), inv, INTENT)
    assert cb.count <= 17
    ans = RandomClient(1).ask("s", {"q": {"type": "choice", "instructions": "i",
                                         "choices": [{"key": "a", "description": "x"},
                                                     {"key": "b", "description": "y"}]}})
    assert abs(sum(ans["q"]["probabilities"].values()) - 1) < 1e-9


def test_memory_records_lessons_and_labels_by_verdict(tmp_path):
    mem = Memory(tmp_path / "m.jsonl", dataset="x", run_id="r1")
    shares = {"math": 0.6, "law": 0.4}
    for ok in [True] * 5 + [False] * 1:
        mem.add("pick", {"gap": 0, "cost": 0}, ok, 0.1, shares, "ab")
    text = " ".join(mem.lessons(shares).get("pick", []))
    assert "kept 5 of 6" in text

    class C:
        id = "c1"

    mem.hold("c1", [{"kind": "pick", "feat": {"gap": 1, "cost": 1}, "shares": shares, "d_obj": 0.2}])
    v = Verdict(id="v", candidate_id="c1", tier="replay", result=VerdictResult.FAIL)
    mem.observe([C()], [v], None)
    assert mem.entries[-1]["accepted"] is False and mem.entries[-1]["src"] == "verdict"
    # warm start reads other datasets only
    warm = Memory(None, read_dir=tmp_path, dataset="y")
    assert warm.warm == len(mem.entries)
    same = Memory(None, read_dir=tmp_path, dataset="x")
    assert same.warm == 0


def test_orchestrator_loop_with_d3_proposer_promotes_valid_config(tmp_path):
    from recipe_lab.rsi.realdata import experiment as rb
    from recipe_lab.rsi.realdata.matrix import World

    uni = make_universe()
    w = World("strong", "mid", ("strong", "mid"), {"strong": 0.2}, {"mid": 0.5},
              ("math",), 0.7)
    b = RouterBenchBackend(uni, seed=2, n_calib=400, n_dev=600, n_live=400)
    arm = next(a for a in rb.ARMS if a.name == "X3_d3_zero")
    orch = rb._build(arm, b, tmp_path, 2, w, {"d3_cache": None, "dataset": "t"}, "t")
    orch.telemetry["proposers"]["d3_items"].client = ScriptedClient(_scripted)  # type: ignore[attr-defined]
    rb._seed_v0(orch, v0_document(b))
    promoted = 0
    for _ in range(3):
        b.advance_window()
        res = orch.run_once()
        orch.promotions_today = 0
        promoted += res.status == "promoted"
        assert real_schema_errors(orch.versions.get_active().document) == []
    assert promoted >= 1
    q = b.truth(orch.versions.get_active().document)
    assert q["quality"] >= 0.7 - 0.02
