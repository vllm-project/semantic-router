"""d3 item-wise proposer: policy view, composition, memory, validity."""

from __future__ import annotations

import json
import re

import pytest

np = pytest.importorskip("numpy")

from recipe_lab.rsi.configspace import default_space
from recipe_lab.rsi.d3 import (
    CountingBackend,
    D3ItemProposer,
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


def _scripted(state, qs, tol=5):
    """Pick the cheapest option within ``tol`` points of the best quality."""
    out = {}
    for name, q in qs.items():
        if q["type"] == "noul":
            out[name] = {"type": "noul", "noul": 0.9}
            continue
        opts = []
        for c in q["choices"]:
            m = re.search(r"quality (\d+)%, cost \$([0-9.e+-]+)/1k", c["description"])
            opts.append(
                (c["key"], int(m.group(1)) if m else 0, float(m.group(2)) if m else 0)
            )
        if opts and opts[0][1]:
            best = max(o[1] for o in opts)
            key = min((o for o in opts if o[1] >= best - tol), key=lambda o: o[2])[0]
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
    base = {
        "recipes": [
            {
                "name": "r",
                "decisions": [
                    {
                        "name": "default",
                        "priority": 0,
                        "modelRefs": [{"model": "a"}],
                        "algorithm": {"type": "static"},
                    }
                ],
            }
        ]
    }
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
    assert (
        keyword_domain("The court held the contract void; the plaintiff appealed.")
        == "law"
    )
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


def test_hybrid_refines_within_budget(world):
    b, doc, ev = world
    cb = CountingBackend(b)
    prop = D3ItemProposer(
        cb,
        default_space(),
        ev,
        ScriptedClient(_scripted),
        domain_labels=LABELS,
        budget=64,
        min_share=0.05,
        refine=True,
    )
    inv = RouterBenchInventory(b).snapshot(INTENT)
    cands = prop.propose([], _version(doc), _goal(0.7), inv, INTENT)
    assert cands
    assert all(real_schema_errors(c.document) == [] for c in cands)
    assert cb.count <= 64 + 12  # engines may finish a generation past the cap
    assert any(
        "refined" in c.change_summary or "d3 items" in c.change_summary for c in cands
    )


def test_null_client_runs_bo_and_evolution_from_the_parent(world):
    from recipe_lab.rsi.d3 import NullClient

    b, doc, ev = world
    cb = CountingBackend(b)
    prop = D3ItemProposer(
        cb,
        default_space(),
        ev,
        NullClient(),
        domain_labels=LABELS,
        budget=48,
        refine=True,
        min_share=0.05,
    )
    inv = RouterBenchInventory(b).snapshot(INTENT)
    prop.propose([], _version(doc), _goal(0.7), inv, INTENT)
    assert cb.count > 0


def test_d3_failure_is_not_fatal(world):
    from recipe_lab.rsi.d3 import D3Error

    b, doc, ev = world

    def boom(state, qs):
        raise D3Error("down")

    prop = D3ItemProposer(
        b, default_space(), ev, ScriptedClient(boom), domain_labels=LABELS
    )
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
    reply = RandomClient(1).ask(
        "s",
        {
            "q": {
                "type": "choice",
                "instructions": "i",
                "choices": [
                    {"key": "a", "description": "x"},
                    {"key": "b", "description": "y"},
                ],
            }
        },
    )
    assert abs(sum(reply["q"]["probabilities"].values()) - 1) < 1e-9


def test_replay_records_become_evidence_items(tmp_path):
    from recipe_lab.rsi.replay_evidence import ReplayEvidence

    recs = [
        {
            "id": "r1",
            "selected_model": "small",
            "actual_cost": 0.001,
            "currency": "USD",
            "signals": {"domain": ["math"]},
            "route_diagnostics": {"decision": "math"},
            "outcomes": [
                {"target": "model", "target_ref": "small", "verdict": "good_fit"},
                {"target": "model", "target_ref": "big", "verdict": "good_fit"},
                {
                    "source": "shadow_dispatch",
                    "target": "model",
                    "target_ref": "big",
                    "verdict": "completed",
                    "metadata": {"estimated_cost": "0.01", "cost_currency": "USD"},
                },
                {"target": "route", "verdict": "good_fit"},
            ],
        },
        {
            "id": "r2",
            "selected_model": "small",
            "actual_cost": 0.001,
            "outcomes": [
                {"target": "model", "verdict": "underpowered"},
                {"target": "model", "target_ref": "big", "verdict": "good_fit"},
            ],
        },
        {"id": "r3", "selected_model": "small", "outcomes": []},
        {
            "id": "r4",
            "selected_model": "small",
            "actual_cost": 0.001,
            "currency": "USD",
            "outcomes": [
                {"target": "model", "target_ref": "big", "verdict": "good_fit"},
                {
                    "source": "shadow_dispatch",
                    "target": "model",
                    "target_ref": "big",
                    "verdict": "completed",
                    "metadata": {"estimated_cost": "0.02", "cost_currency": "EUR"},
                },
            ],
        },
    ]
    p = tmp_path / "replay.json"
    p.write_text(json.dumps({"data": recs}))
    items = ReplayEvidence.from_file(p).query("latest", _goal()).items
    by = {(i["case_id"], i["model"]): i for i in items}
    assert by[("r1", "small")]["served"] and by[("r1", "small")]["correct"]
    assert by[("r1", "small")]["domain"] == "math"
    assert by[("r1", "big")]["cost"] == 0.01 and not by[("r1", "big")]["served"]
    assert [i["model"] for i in items if i["case_id"] == "r1"] == ["small", "big"]
    assert by[("r2", "small")]["correct"] is False
    assert ("r2", "big") not in by
    assert not any(i["case_id"] == "r3" for i in items)
    assert not any(i["case_id"] == "r4" for i in items)


def test_served_visibility_hides_unserved_models():
    b = RouterBenchBackend(
        make_universe(),
        seed=1,
        n_calib=300,
        n_dev=300,
        n_live=300,
        visibility="served",
        explore=0.0,
    )
    b.advance_window()
    items = b.evidence_items(v0_document(b))
    assert items and all(i["served"] for i in items)
    b2 = RouterBenchBackend(
        make_universe(),
        seed=1,
        n_calib=300,
        n_dev=300,
        n_live=300,
        visibility="served",
        explore=1.0,
    )
    b2.advance_window()
    items2 = b2.evidence_items(v0_document(b2))
    assert any(not i["served"] for i in items2)


def test_orchestrator_loop_with_d3_proposer_promotes_valid_config(tmp_path):
    from recipe_lab.rsi.realdata import experiment as rb
    from recipe_lab.rsi.realdata.matrix import World

    uni = make_universe()
    w = World(
        "strong",
        "mid",
        ("strong", "mid"),
        {"strong": 0.2},
        {"mid": 0.5},
        ("math",),
        0.7,
    )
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


def test_trust_book_learns_from_verdicts_and_persists(tmp_path):
    from recipe_lab.rsi.d3 import TrustBook

    path = tmp_path / "trust.json"
    t = TrustBook(state_path=path)
    assert t.factor("math", "pick") == 1.0 and not t.distrusted("math", "pick")
    for i in range(4):
        t.record(f"c{i}", [("math", "pick")])
    t.ingest(
        [{"payload": {"candidate_id": f"c{i}", "result": "FAIL"}} for i in range(4)]
    )
    assert t.distrusted("math", "pick")
    assert t.factor("math", "pick") < 1.0
    assert not t.distrusted("law", "pick")  # other domains are untouched
    # settled once: replaying the same verdicts changes nothing
    before = dict(t.bad)
    t.ingest([{"payload": {"candidate_id": "c0", "result": "FAIL"}}])
    assert t.bad == before
    again = TrustBook(state_path=path)
    assert again.distrusted("math", "pick")


def test_trust_blame_is_shared_and_passes_raise_trust():
    from recipe_lab.rsi.d3 import TrustBook

    t = TrustBook()
    t.record("a", [("x", "pick"), ("x", "gate")])
    t.record("b", [("y", "pick")])
    t.ingest(
        [
            {"payload": {"candidate_id": "a", "result": "FAIL"}},
            {"payload": {"candidate_id": "b", "result": "PASS"}},
        ]
    )
    assert abs(t.bad["x|pick"] - 0.5) < 1e-9
    assert t.trust("y", "pick") > t.trust("x", "pick")


class _FakeLedger:
    def __init__(self):
        self.rows = []

    def list(self, kind=None, limit=100):
        return [r for r in self.rows if kind is None or r["kind"] == kind]


def test_proposer_closes_the_loop_through_the_ledger(world):
    from recipe_lab.rsi.d3 import TrustBook

    b, doc, ev = world
    led, tb = _FakeLedger(), TrustBook()
    inv = RouterBenchInventory(b).snapshot(INTENT)
    prop = D3ItemProposer(
        CountingBackend(b),
        default_space(),
        ev,
        ScriptedClient(_scripted),
        domain_labels=LABELS,
        budget=24,
        min_share=0.05,
        ledger=led,
        trust=tb,
    )
    cands = prop.propose([], _version(doc), _goal(0.7), inv, INTENT)
    assert cands and tb.prov  # provenance recorded for what it emitted
    for cid in list(tb.prov):
        led.rows.append(
            {"kind": "verdict", "payload": {"candidate_id": cid, "result": "FAIL"}}
        )
    prop.propose([], _version(doc), _goal(0.7), inv, INTENT)
    assert prop.rounds[-1]["settled"] == len(cands)
    assert tb.global_rate() < 0.5


def test_generic_settings_are_asked_and_applied_with_valid_configs(world):
    b, doc, ev = world
    seen_q: list[str] = []

    def fn(state, qs):
        for q in qs.values():
            seen_q.append(q["instructions"])
        return _scripted(state, qs)

    cb = CountingBackend(b)
    prop = D3ItemProposer(
        cb,
        default_space(),
        ev,
        ScriptedClient(fn),
        domain_labels=LABELS,
        budget=48,
        min_share=0.05,
    )
    inv = RouterBenchInventory(b).snapshot(INTENT)
    cands = prop.propose([], _version(doc), _goal(0.7), inv, INTENT)
    assert any(t.startswith("Setting '") for t in seen_q)
    assert cands and all(real_schema_errors(c.document) == [] for c in cands)
    assert prop.rounds[-1]["params_asked"] >= 0


def test_param_stage_can_be_switched_off(world):
    b, doc, ev = world
    seen_q: list[str] = []

    def fn(state, qs):
        seen_q.extend(q["instructions"] for q in qs.values())
        return _scripted(state, qs)

    prop = D3ItemProposer(
        CountingBackend(b),
        default_space(),
        ev,
        ScriptedClient(fn),
        domain_labels=LABELS,
        budget=32,
        min_share=0.05,
        params=False,
    )
    inv = RouterBenchInventory(b).snapshot(INTENT)
    prop.propose([], _version(doc), _goal(0.7), inv, INTENT)
    assert not any(t.startswith("Setting '") for t in seen_q)


def _pick_meta(rng, n=5):
    rows = sorted(
        ([f"m{i}", rng.uniform(0.3, 0.95), rng.uniform(0.001, 0.02)] for i in range(n)),
        key=lambda r: -r[1],
    )
    best = rows[0]
    return {
        "kind": "pick",
        "dom": "x",
        "share": 0.2,
        "floor": 0.6,
        "now_q": 0.7,
        "cur": None,
        "best": best[0],
        "best_q": best[1],
        "best_c": best[2],
        "cheapest": min(rows, key=lambda r: r[2])[0],
        "rows": rows,
    }


def _truth(meta):  # cheapest model within 8 points of the best
    ok = [r for r in meta["rows"] if r[1] >= meta["best_q"] - 0.08]
    return min(ok, key=lambda r: r[2])[0]


def test_local_judge_learns_a_rule_from_labels_and_speaks_the_d3_interface():
    import random

    from recipe_lab.rsi.d3.learn import LocalClient, LocalJudge, TeacherStudentClient

    rng = random.Random(0)
    train = []
    for _ in range(300):
        m = _pick_meta(rng)
        train.append(
            {"meta": {"pick": m}, "labels": {"pick": _truth(m)}, "answers": {}}
        )
    judge = LocalJudge().fit(train, l2=1.0)
    test = [_pick_meta(rng) for _ in range(100)]
    hit = sum(max(judge.proba(m), key=judge.proba(m).get) == _truth(m) for m in test)
    assert hit >= 60  # chance is 20

    m = test[0]
    q = {
        "pick": {
            "type": "choice",
            "choices": [{"key": r[0], "description": ""} for r in m["rows"]],
        }
    }
    reply = LocalClient(judge).ask("", q, meta={"pick": m})["pick"]
    assert (
        reply["choice"] in {r[0] for r in m["rows"]}
        and abs(sum(reply["probabilities"].values()) - 1) < 1e-6
    )

    calls = []

    class Hosted:
        def ask(self, state, qs):
            calls.append(list(qs))
            return {
                n: {
                    "type": "choice",
                    "choice": "m0",
                    "probabilities": {"m0": 1.0},
                    "confidence": 1.0,
                }
                for n in qs
            }

    ts = TeacherStudentClient(
        LocalClient(judge), Hosted(), tau=0.0
    )  # always trust the local judge
    ts.ask("", q, meta={"pick": m})
    assert calls == [] and ts.local_answers == 1
    ts_unknown = TeacherStudentClient(
        LocalClient(LocalJudge()), Hosted(), tau=0.0
    )  # untrained: asks the hosted d3
    ts_unknown.ask("", q, meta={"pick": m})
    assert calls == [["pick"]]
