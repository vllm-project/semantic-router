"""d3 item-wise proposer: a decision model judges every item of the config.

The config is turned into small questions (which model for this domain? is a
cascade worth it? which fallback? which escalation threshold?). A System One
model (d3) answers them from a plain-language profile of the scenario. Answers
it is sure about are applied; the ones it is unsure about are settled by an
A/B step on the calibration split. The statistical gate downstream is
unchanged: this proposer only decides what is worth trying.

There is no generative model and no fixed list of "allowed edits": any model,
any domain, cascade or not, any gate. What stays fixed is the evaluator.
"""

from __future__ import annotations

import dataclasses
import random
import re
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from recipe_lab.rsi.d3.client import D3Error, NullClient
from recipe_lab.rsi.d3.policy import (
    DEFAULT,
    GATES,
    DomPol,
    Policy,
    apply_policy,
    policy_from_doc,
)
from recipe_lab.rsi.d3.trust import TrustBook
from recipe_lab.rsi.evolve.candidates import build_candidate
from recipe_lab.rsi.evolve.objective import make_objective, summarize
from recipe_lab.rsi.evolve.space_proposers import build_context
from recipe_lab.rsi.models import (
    Candidate,
    Finding,
    IntentSpec,
    InventorySnapshot,
    ResolvedGoal,
    Version,
    _stable_digest,
)

KINDS = ("pick", "casc", "fb", "gate")


def _dname(dom: str) -> str:
    return (
        "requests that match no domain rule (served by the default policy)"
        if dom == DEFAULT
        else dom
    )


def _q(dom: str) -> str:
    return "the default (unmatched)" if dom == DEFAULT else f"'{dom}'"


def _usd(c: float) -> str:
    return f"${c * 1000:.3g}/1k"


class D3ItemProposer:
    name = "d3_items"
    ungated = True  # not limited by the hand-written stage curriculum

    def __init__(
        self,
        backend: Any,
        space: Any,
        evidence: Any,
        client: Any,
        *,
        domain_labels: Sequence[str] = (),
        conf: float = 0.75,
        budget: int = 64,
        max_ab: int = 8,
        top_k: int = 3,
        refine: bool = False,
        params: bool = True,
        max_params: int = 48,
        max_param_ab: int = 6,
        min_share: float = 0.015,
        max_domains: int = 12,
        workers: int = 8,
        ledger: Any = None,
        trust: TrustBook | None = None,
        policy: Any = None,
        record: bool = False,
        oracle: bool = False,
        rng: random.Random | None = None,
    ) -> None:
        self.backend, self.space, self.evidence, self.client = (
            backend,
            space,
            evidence,
            client,
        )
        from recipe_lab.rsi.meta.policy import ImproverPolicy

        self.policy = policy or ImproverPolicy()
        if policy is not None:  # the policy sets how the search is run
            conf, top_k = policy.conf, policy.top_k
            max_ab = policy.max_ab(budget)
        self.domain_labels = list(domain_labels)
        self.conf, self.budget, self.max_ab, self.top_k = conf, budget, max_ab, top_k
        self.refine = refine
        self.params, self.max_params, self.max_param_ab = (
            params,
            max_params,
            max_param_ab,
        )
        self.min_share, self.max_domains, self.workers = min_share, max_domains, workers
        self.rng = rng or random.Random(0)
        self.ledger, self.trust = ledger, trust
        # training data for a local judge: what was asked, what d3 said, what truly was best
        self.recorder: list[dict[str, Any]] | None = [] if (record or oracle) else None
        self.oracle = oracle
        # telemetry for the harness
        self.evals = 0
        self.d3_calls = 0
        self.errors: list[str] = []
        self.rounds: list[dict[str, Any]] = []
        self._distrust_frac = 0.0

    # ------------------------------------------------------------------ utils
    def apply_policy(self, policy: Any) -> None:
        """Take a new improver policy (the meta level adopted it)."""
        self.policy = policy
        self.conf, self.top_k = policy.conf, policy.top_k
        self.max_ab = policy.max_ab(self.budget)

    def _reserve(self) -> int:
        """Evaluations kept back for BO and evolution after d3's own steps."""
        if not (self.refine and self.budget >= 32):
            return 0
        share = self.policy.reserve_frac + 0.3 * self._distrust_frac
        return int(self.budget * min(share, 0.8))

    def _now(self) -> int:
        """Evaluations spent so far (the backend counts them when it can)."""
        c = getattr(self.backend, "count", None)
        return int(c) if c is not None else self.evals

    def _count_score(self, doc: dict, objective, seen: set[str]) -> float:
        key = _stable_digest(doc)
        if key not in seen:
            seen.add(key)
            self.evals += 1
        return objective(summarize(self.backend.run(doc, "calib")))

    @staticmethod
    def _shares(items: Sequence[dict]) -> dict[str, float]:
        cases: dict[str, str] = {}
        for it in items:
            if it.get("domain"):
                cases[str(it.get("case_id"))] = str(it["domain"])
        n = max(len(cases), 1)
        out: dict[str, float] = {}
        for d in cases.values():
            out[d] = out.get(d, 0.0) + 1.0 / n
        return out

    @staticmethod
    def _default_view(items: Sequence[dict], eligible: Sequence[str]):
        """Share and per-model stats of cases no domain rule claimed."""
        cases: set[str] = set()
        agg: dict[str, list[float]] = {}
        total: set[str] = set()
        for it in items:
            cid = str(it.get("case_id"))
            total.add(cid)
            if str(it.get("decision")) not in ("default", "fallback"):
                continue
            cases.add(cid)
            if it.get("model") in eligible:
                a = agg.setdefault(str(it["model"]), [0.0, 0.0, 0.0])
                a[0] += float(it.get("correct", 0))
                a[1] += float(it.get("cost", 0.0))
                a[2] += 1.0
        stats = {m: (a[0] / a[2], a[1] / a[2]) for m, a in agg.items() if a[2] >= 8}
        return len(cases) / max(len(total), 1), stats

    def _table(self, stats: dict[str, tuple[float, float]], models: Sequence[str]):
        rows = [(m, *stats[m]) for m in models if m in stats]
        rows.sort(key=lambda r: -r[1])
        best_q = rows[0][1]
        bm = next(r for r in rows if r[1] == best_q)
        return rows, best_q, bm

    # ---------------------------------------------------------------- prompts
    def _profile(self, goal, floor, dom, share, rows, cur, lessons, now_q=None) -> str:
        shown = rows[:8] + list(sorted(rows[8:], key=lambda r: r[2])[:4])
        lines = [
            "You are tuning an LLM router. Goal: serve every request at the "
            f"lowest cost while overall quality stays at or above {floor:.0%}.",
            f"Domain: {_dname(dom)} ({share:.0%} of traffic). Quality is the share of "
            "requests answered correctly; cost is in US dollars per 1000 requests.",
            "Models measured on recent traffic of this domain:",
        ]
        for m, q, c in shown:
            lines.append(f"- {m}: quality {q:.0%}, cost {_usd(c)}")
        if now_q is not None:
            lines.append(
                f"Overall quality of the current config is {now_q:.0%}"
                + (
                    f", BELOW the required {floor:.0%}: restoring quality comes "
                    "first and a higher cost is acceptable."
                    if now_q < floor
                    else f" (required: at least {floor:.0%})."
                )
            )
        lines.append(f"Currently serving this domain: {cur}.")
        if lessons:
            lines.append("What happened in past, similar situations:")
            lines.extend(f"- {s}" for s in lessons)
        return "\n".join(lines)

    def _pick_q(self, dom, rows, best, floor):
        cheapest = min(rows, key=lambda r: r[2])[0]
        ch = []
        for m, q, c in rows[:12]:
            tag = (
                " (best quality)"
                if m == best[0]
                else (" (cheapest)" if m == cheapest else "")
            )
            ch.append(
                {"key": m, "description": f"quality {q:.0%}, cost {_usd(c)}{tag}"}
            )
        return {
            "type": "choice",
            "instructions": (
                f"Which single model should serve {_q(dom)} requests? Prefer the "
                "cheapest model whose quality stays close to the best one, "
                f"because overall quality must stay at or above {floor:.0%}."
            ),
            "choices": ch,
        }

    def _casc_qs(self, dom, m1, q1, c1, rows, best):
        mb, qb, cb = best
        stronger = [r for r in rows if r[1] > q1 + 1e-9][:6]
        qs: dict[str, Any] = {
            "casc": {
                "type": "noul",
                "instructions": (
                    f"For {_q(dom)} requests, {m1} has quality {q1:.0%} at {_usd(c1)} "
                    f"while the best model {mb} has {qb:.0%} at {_usd(cb)}. A "
                    f"cascade serves each request with {m1} first and escalates to "
                    "a stronger model only when an answer check says the answer "
                    "looks unreliable; escalated requests pay for both models. "
                    "Is a cascade worthwhile here?"
                ),
            },
            "gate": {
                "type": "choice",
                "instructions": (
                    f"If {_q(dom)} is served by a cascade starting with {m1}, how "
                    "strict should the answer check be before accepting the cheap "
                    "answer?"
                ),
                "choices": [
                    {
                        "key": str(GATES[0]),
                        "description": "lenient: accept most cheap answers, escalate rarely",
                    },
                    {"key": str(GATES[1]), "description": "balanced"},
                    {
                        "key": str(GATES[2]),
                        "description": "strict: escalate often, higher quality and higher cost",
                    },
                ],
            },
        }
        if len(stronger) >= 2:  # a choice question needs two or more options
            qs["fb"] = {
                "type": "choice",
                "instructions": (
                    f"If {_q(dom)} is served by a cascade starting with {m1}, which "
                    "stronger model should take the requests that need escalation? "
                    "Prefer a clearly better model that is not wasteful."
                ),
                "choices": [
                    {
                        "key": m,
                        "description": f"quality {q:.0%}, cost {_usd(c)}",
                    }
                    for m, q, c in stronger
                ],
            }
        return qs

    # ------------------------------------------------------------ d3 plumbing
    def _ask(
        self, state: str, qs: dict[str, Any], meta: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        try:
            self.d3_calls += 1
            if meta is not None and getattr(self.client, "wants_meta", False):
                reply = self.client.ask(state, qs, meta=meta)
            else:
                reply = self.client.ask(state, qs)
        except D3Error as e:
            self.errors.append(str(e)[:200])
            return None
        if self.recorder is not None and meta is not None:
            self.recorder.append(
                {"state": state, "questions": qs, "meta": meta, "answers": reply}
            )
        return reply

    def _label_oracle(self, P0, reply, rows_by, version, objective) -> None:
        """Which option is truly best, by replay on the dev split (training label)."""
        P1 = P0
        for (d, kind), a in reply.items():
            if kind == "pick":
                P1 = self._set(P1, d, "pick", a["top"], reply, rows_by)
        labels: dict[tuple[str, str], str] = {}
        for d, kind in reply:
            rows = rows_by.get(d, [])
            if kind == "pick":
                values, base = [r[0] for r in rows[:12]], P0
            elif kind == "casc":
                values, base = [True, False], P1
            elif kind == "fb":
                m1 = reply[(d, "pick")]["top"]
                q1 = next((r[1] for r in rows if r[0] == m1), 0.0)
                values, base = [r[0] for r in rows if r[1] > q1 + 1e-9][:6], P1
            else:
                values, base = list(GATES), P1
            sc = {}
            for v in values:
                Q = self._set(base, d, kind, v, reply, rows_by)
                sc[v] = objective(
                    summarize(
                        self.backend.run(
                            apply_policy(version.document, Q, list(rows_by)), "dev"
                        )
                    )
                )
            if len(sc) >= 2 and max(sc.values()) - min(sc.values()) > 1e-9:
                labels[(d, kind)] = str(max(sc, key=sc.get))
        for entry in self.recorder:
            if "labels" in entry or not isinstance(entry.get("meta"), dict):
                continue
            got = {}
            for name, m in entry["meta"].items():
                lab = labels.get((m["dom"], name))
                if lab is not None:
                    got[name] = lab
            entry["labels"] = got

    @staticmethod
    def _meta(
        kind, dom, share, floor, now_q, cur, rows, best, **extra
    ) -> dict[str, Any]:
        cheapest = min(rows, key=lambda r: r[2])[0] if rows else None
        return {
            "kind": kind,
            "dom": dom,
            "share": share,
            "floor": floor,
            "now_q": now_q,
            "cur": cur,
            "best": best[0],
            "best_q": best[1],
            "best_c": best[2],
            "cheapest": cheapest,
            "rows": [[m, q, c] for m, q, c in rows[:12]],
            **extra,
        }

    @staticmethod
    def _parse(a: dict[str, Any]) -> dict[str, Any]:
        if a.get("type") == "noul":
            p = float(a["noul"])
            return {"top": p >= 0.5, "second": p < 0.5, "conf": max(p, 1 - p)}
        pr = a["probabilities"]
        order = sorted(pr, key=lambda k: -pr[k])
        return {
            "top": order[0],
            "second": order[1] if len(order) > 1 else None,
            "conf": float(pr[order[0]]),
        }

    # ------------------------------------------------------------- policy ops
    def _get(self, P: Policy, dom: str, kind: str):
        p = P.doms.get(dom)
        if p is None:
            return None
        return {
            "pick": p.model,
            "casc": p.fallback is not None,
            "fb": p.fallback,
            "gate": str(p.gate),
        }[kind]

    def _set(self, P: Policy, dom: str, kind: str, v, reply, rows_by_dom) -> Policy:
        Q = P.copy()
        cur = Q.doms.get(dom)
        if kind == "pick":
            fb = cur.fallback if cur and cur.fallback != v else None
            Q.doms[dom] = DomPol(str(v), fb, cur.gate if cur else 0.7)
            return Q
        if cur is None:  # items below "pick" need a pick; use d3's own
            top = reply.get((dom, "pick"), {}).get("top")
            if top is None:
                return Q
            cur = DomPol(str(top))
        if kind == "casc":
            if v:
                fb = reply.get((dom, "fb"), {}).get("top") or self._default_fb(
                    cur.model, rows_by_dom.get(dom, [])
                )
                cur = DomPol(cur.model, fb, cur.gate) if fb and fb != cur.model else cur
            else:
                cur = DomPol(cur.model, None, cur.gate)
        elif kind == "fb":
            if v and v != cur.model:
                cur = DomPol(cur.model, str(v), cur.gate)
        elif kind == "gate":
            cur = DomPol(cur.model, cur.fallback, float(v))
        Q.doms[dom] = cur
        return Q

    @staticmethod
    def _default_fb(model: str, rows) -> str | None:
        q = next((r[1] for r in rows if r[0] == model), 0.0)
        up = [r for r in rows if r[1] > q + 1e-9]
        return up[0][0] if up else None

    # --------------------------------------------------------------- main API
    def propose(
        self,
        findings: Sequence[Finding],
        version: Version,
        goal: ResolvedGoal,
        inventory: InventorySnapshot,
        intent: IntentSpec,
    ) -> list[Candidate]:
        settled = self._learn()
        ctx = build_context(
            inventory, intent, self.evidence, goal, domain_labels=self.domain_labels
        )
        bundle = self.evidence.query("latest", goal)
        shares = self._shares(bundle.items)
        eligible = list(ctx.models)
        dshare, dstats = self._default_view(bundle.items, eligible)
        doms = [
            d
            for d, s in sorted(shares.items(), key=lambda kv: -kv[1])
            if s >= self.min_share
            and (not self.domain_labels or d in self.domain_labels)
        ][: self.max_domains]
        if dshare >= self.min_share and len(dstats) >= 2:
            doms.insert(0, DEFAULT)
            shares[DEFAULT] = dshare
        if not doms:
            return []
        ref = summarize(self.backend.run(version.document, "calib"))
        objective = make_objective(goal, ref)
        floor = (
            goal.min_quality
            if goal.min_quality is not None
            else (ref["quality"] - goal.non_inferior_delta)
        )
        seen: set[str] = set()
        start_evals = self._now()
        base_score = self._count_score(version.document, objective, seen)
        P0 = policy_from_doc(version.document)

        # ---- stage 1: pick, one request per domain
        rows_by: dict[str, list] = {}
        best_by: dict[str, tuple] = {}
        reqs: dict[str, tuple[str, dict]] = {}
        for d in doms:
            raw = (
                dstats
                if d == DEFAULT
                else (ctx.stats.get(d) or ctx.stats.get("*") or {})
            )
            st = {m: v for m, v in raw.items() if m in eligible}
            if len(st) < 2:
                continue
            rows, best_q, bm = self._table(st, eligible)
            rows_by[d], best_by[d] = rows, (bm[0], bm[1], bm[2])
            cur = P0.doms.get(d)
            cur_s = (
                "no per-domain rule yet (the flat default policy)"
                if cur is None
                else f"{cur.model}"
                + (f" with escalation to {cur.fallback}" if cur.fallback else "")
            )
            state = self._profile(
                goal, floor, d, shares[d], rows, cur_s, None, ref["quality"]
            )
            reqs[d] = (
                state,
                {"pick": self._pick_q(d, rows, best_by[d], floor)},
                {
                    "pick": self._meta(
                        "pick",
                        d,
                        shares[d],
                        floor,
                        ref["quality"],
                        cur.model if cur else None,
                        rows,
                        best_by[d],
                    )
                },
            )
        reply: dict[tuple, dict[str, Any]] = {}
        with ThreadPoolExecutor(self.workers) as ex:
            futs = {d: ex.submit(self._ask, *reqs[d]) for d in reqs}
            for d, f in futs.items():
                r = f.result()
                if r and "pick" in r:
                    reply[(d, "pick")] = self._parse(r["pick"])

        # ---- stage 2: cascade questions given the pick
        reqs2: dict[str, tuple[str, dict]] = {}
        for d in doms:
            if (d, "pick") not in reply:
                continue
            m1 = reply[(d, "pick")]["top"]
            rows = rows_by[d]
            row = next((r for r in rows if r[0] == m1), None)
            if row is None or row[1] >= best_by[d][1] - 1e-9:
                continue  # already the best model: nothing to escalate to
            qs = self._casc_qs(d, m1, row[1], row[2], rows, best_by[d])
            cur = P0.doms.get(d)
            cur_s = f"{m1}" + (
                f" with escalation to {cur.fallback}" if cur and cur.fallback else ""
            )
            state = self._profile(
                goal,
                floor,
                d,
                shares[d],
                rows,
                cur_s,
                None,
                ref["quality"],
            )
            stronger = [r for r in rows if r[1] > row[1] + 1e-9][:6]
            base = self._meta(
                "casc",
                d,
                shares[d],
                floor,
                ref["quality"],
                m1,
                rows,
                best_by[d],
                m1=m1,
                q1=row[1],
                c1=row[2],
            )
            meta2 = {
                "casc": base,
                "gate": {**base, "kind": "gate", "gates": [str(g) for g in GATES]},
            }
            if "fb" in qs:
                meta2["fb"] = {
                    **base,
                    "kind": "fb",
                    "rows": [[m, q, c] for m, q, c in stronger],
                }
            reqs2[d] = (state, qs, meta2)
        with ThreadPoolExecutor(self.workers) as ex:
            futs = {d: ex.submit(self._ask, *reqs2[d]) for d in reqs2}
            for d, f in futs.items():
                r = f.result() or {}
                for k in ("casc", "fb", "gate"):
                    if k in r:
                        reply[(d, k)] = self._parse(r[k])

        if not reply and not self.refine:
            return []

        if self.oracle and self.recorder is not None:
            self._label_oracle(P0, reply, rows_by, version, objective)

        # ---- compose: confident answers applied, the rest left to A/B
        def apply(P: Policy, keys, use: str = "top") -> Policy:
            for kind in KINDS:
                for d in doms:
                    a = reply.get((d, kind))
                    if a is None or (d, kind) not in keys:
                        continue
                    P = self._set(P, d, kind, a[use], reply, rows_by)
            return P

        distrust = (
            {k for k in reply if self.trust.distrusted(*k)} if self.trust else set()
        )
        self._distrust_frac = len(distrust) / len(reply) if reply else 0.0
        all_keys = set(reply) - distrust
        conf_keys = {
            k
            for k in all_keys
            if reply[k]["conf"] * (self.trust.factor(*k) if self.trust else 1.0)
            >= self.conf
        }
        unsure = sorted(
            (k for k in all_keys - conf_keys),
            key=lambda k: shares.get(k[0], 0.0) * (1 - reply[k]["conf"]),
            reverse=True,
        )[: self.max_ab]

        def doc_of(P: Policy) -> dict[str, Any]:
            return apply_policy(version.document, P, doms)

        P_full = apply(P0, all_keys)
        P_conf = apply(P0, conf_keys)
        scored: list[tuple[float, str, Policy]] = []
        for label, P in (("full", P_full), ("confident", P_conf)):
            if P.key() != P0.key():
                scored.append((self._count_score(doc_of(P), objective, seen), label, P))

        # ---- A/B on the calibration split for the unsure items
        cur, cur_s = P_conf, self._count_score(doc_of(P_conf), objective, seen)
        ab_log: list[tuple[str, str, bool, float]] = []
        for d, kind in sorted(unsure, key=lambda k: KINDS.index(k[1])):
            if self._now() - start_evals >= self.budget - self._reserve():
                break
            a = reply[(d, kind)]
            if isinstance(a["top"], bool):
                alts = [
                    not a["top"] if self._get(cur, d, kind) == a["top"] else a["top"]
                ]
            else:
                alts = [
                    v
                    for v in (a["top"], a["second"])
                    if v is not None and v != self._get(cur, d, kind)
                ]
            best_alt, best_s = None, cur_s
            for v in alts:
                Q = self._set(cur, d, kind, v, reply, rows_by)
                if Q.key() == cur.key():
                    continue
                s = self._count_score(doc_of(Q), objective, seen)
                ab_log.append((d, kind, s > cur_s + 1e-9, s - cur_s))
                if s > best_s + 1e-9:
                    best_alt, best_s = Q, s
            if best_alt is not None:
                cur, cur_s = best_alt, best_s
        if cur.key() != P_conf.key():
            scored.append((cur_s, "a/b", cur))

        pchanges: dict[str, dict[str, Any]] = {}
        if self.params:
            top_pol = max(
                (t for t in scored if t[0] > base_score + 1e-9),
                key=lambda t: t[0],
                default=None,
            )
            pbase = doc_of(top_pol[2]) if top_pol else version.document
            if self._now() - start_evals < self.budget - self._reserve():
                extra, pchanges = self._param_stage(
                    pbase, ctx, goal, floor, ref, objective, seen, start_evals
                )
                scored.extend(extra)

        out_docs = self._finalize(
            scored,
            base_score,
            version,
            doc_of,
            objective,
            seen,
            goal,
            inventory,
            intent,
            findings,
            start_evals,
        )
        cands: list[Candidate] = []
        for s, label, P in out_docs:
            doc = P if isinstance(P, dict) else doc_of(P)
            summary = (
                f"d3 items ({label}): {len(conf_keys)} confident, {len(unsure)} unsure "
                f"of {len(all_keys)}; calib objective {base_score:+.4f} -> {s:+.4f} "
                f"({self._now() - start_evals} evals, {self.d3_calls} d3 calls)"
            )
            cand = build_candidate(self.name, version, doc, summary, findings)
            if cand is None:
                continue
            cands.append(cand)
            if self.trust is not None:
                self.trust.record(
                    cand.id,
                    self._d3_items(P0, policy_from_doc(doc), reply, rows_by)
                    + self._param_items(doc, version.document, pchanges),
                )
        self.rounds.append(
            {
                "domains": len(doms),
                "answered": len(all_keys),
                "confident": len(conf_keys),
                "ab": len(ab_log),
                "ab_accept": sum(1 for x in ab_log if x[2]),
                "evals": self._now() - start_evals,
                "settled": settled,
                "distrusted": len(distrust),
                "params_asked": len(pchanges),
                "base": base_score,
                "best": max((s for s, _, _ in scored), default=base_score),
            }
        )
        return cands

    # ------------------------------------------------------- generic params
    _HINTS = {
        "signal_thresholds": (
            "A higher value makes this signal match fewer requests (stricter); "
            "a lower value makes it match more."
        ),
        "model_scores": (
            "A higher score makes the router prefer this model for the domain."
        ),
        "algorithm": (
            "Controls how the router weighs or accepts answers when it chooses "
            "between models."
        ),
    }

    @staticmethod
    def _leaf(path: str) -> str:
        parts = re.sub(r"\[[^\]]*\]", "", path).split(".")
        return ".".join(parts[-2:])

    @staticmethod
    def _owner(path: str) -> str:
        names = re.findall(r"\[name=([^\]]+)\]", path)
        return names[-1] if names else "*"

    def _param_options(self, prm, cur) -> list[tuple[str, Any, str]]:
        if prm.kind in ("float", "int"):
            span = float(prm.hi) - float(prm.lo)
            cur_f = float(cur)
            out = [("keep", cur, f"keep the current value {cur}")]
            for key, delta, word in (
                ("up", 0.2 * span, "raise"),
                ("down", -0.2 * span, "lower"),
            ):
                v = prm.clamp(cur_f + delta)
                if v != prm.clamp(cur_f) and all(v != o[1] for o in out):
                    out.append((key, v, f"{word} to {v}"))
            return out
        if prm.kind == "bool":
            return [("true", True, "turn on"), ("false", False, "turn off")]
        return [
            (str(c), c, ("keep " if c == cur else "set to ") + str(c))
            for c in prm.choices
        ]

    def _param_stage(
        self, base_doc, ctx, goal, floor, ref, objective, seen, start_evals
    ):
        """Ask d3 about every other tunable setting, one question each."""
        found = [
            p
            for p in self.space.params(base_doc, ctx)
            if p.risk != "high" and not p.path.endswith("escalate.accept.systemone.gte")
        ][: self.max_params]
        pans: dict[str, dict[str, Any]] = {}
        qs: dict[str, Any] = {}
        for i, prm in enumerate(found):
            cur = prm.read(base_doc)
            opts = self._param_options(prm, cur)
            if len(opts) < 2:
                continue
            owner = self._owner(prm.path)
            rng_txt = (
                f" Allowed range {prm.lo} to {prm.hi}."
                if prm.kind in ("float", "int")
                else ""
            )
            key = f"p{i}"
            qs[key] = {
                "type": "choice",
                "instructions": (
                    f"Setting '{self._leaf(prm.path)}'"
                    + (f" for {_q(owner)}" if owner != "*" else "")
                    + f" (current value {cur}).{rng_txt} "
                    + self._HINTS.get(prm.domain, "")
                    + " Which choice fits this scenario best?"
                ),
                "choices": [{"key": k, "description": d} for k, _, d in opts],
            }
            pans[key] = {
                "param": prm,
                "opts": {k: v for k, v, _ in opts},
                "cur": cur,
                "item": (owner, "param:" + self._leaf(prm.path)),
            }
        if not qs:
            return [], {}
        state = (
            "You are tuning an LLM router. Goal: serve every request at the lowest "
            f"cost while overall quality stays at or above {floor:.0%}.\n"
            f"The current config reaches quality {ref['quality']:.0%} at "
            f"{_usd(ref['cost'])}"
            + (
                ", which is BELOW the requirement: restoring quality comes first."
                if ref["quality"] < floor
                else f", which meets the requirement (at least {floor:.0%})."
            )
        )
        keys = list(qs)
        batches = [keys[i : i + 48] for i in range(0, len(keys), 48)]
        for b in batches:
            r = self._ask(state, {k: qs[k] for k in b}) or {}
            for k in b:
                if k in r:
                    a = self._parse(r[k])
                    pans[k].update(top=a["top"], second=a["second"], conf=a["conf"])
        pans = {k: v for k, v in pans.items() if "top" in v}

        def factor(v):
            return self.trust.factor(*v["item"]) if self.trust else 1.0

        def banned(v):
            return bool(self.trust and self.trust.distrusted(*v["item"]))

        cur_doc = base_doc
        scored: list[tuple[float, str, Any]] = []
        changes = {
            k: v
            for k, v in pans.items()
            if v["top"] != "keep"
            and not banned(v)
            and v["opts"].get(v["top"]) != v["cur"]
        }
        conf_ch = {
            k: v for k, v in changes.items() if v["conf"] * factor(v) >= self.conf
        }
        if conf_ch:
            doc = cur_doc
            for v in conf_ch.values():
                doc = v["param"].with_value(doc, v["opts"][v["top"]])
            sc = self._count_score(doc, objective, seen)
            scored.append((sc, "params", doc))
            cur_doc, cur_s = doc, sc
        else:
            cur_s = self._count_score(cur_doc, objective, seen)
        unsure = sorted(
            (k for k in changes if k not in conf_ch),
            key=lambda k: 1 - changes[k]["conf"],
            reverse=True,
        )[: self.max_param_ab]
        accepted = False
        for k in unsure:
            if self._now() - start_evals >= self.budget - self._reserve():
                break
            v = changes[k]
            doc = v["param"].with_value(cur_doc, v["opts"][v["top"]])
            sc = self._count_score(doc, objective, seen)
            if sc > cur_s + 1e-9:
                cur_doc, cur_s, accepted = doc, sc, True
        if accepted:
            scored.append((cur_s, "params a/b", cur_doc))
        return scored, changes

    def _param_items(self, doc, parent, changes) -> list[tuple[str, str]]:
        out = []
        for v in changes.values():
            want = v["opts"][v["top"]]
            if v["param"].read(doc) == want and v["param"].read(parent) != want:
                out.append(v["item"])
        return out

    def _learn(self) -> int:
        """Settle earlier candidates from the gate's verdicts in the ledger."""
        if self.trust is None or self.ledger is None:
            return 0
        try:
            rows = self.ledger.list(kind="verdict", limit=1_000_000)
        except OSError:
            return 0
        return self.trust.ingest(rows)

    def _d3_items(
        self, P0: Policy, Pc: Policy, reply, rows_by
    ) -> list[tuple[str, str]]:
        """Items of a candidate that d3 proposed and that differ from the parent."""
        out = []
        for (d, kind), a in reply.items():
            want = self._get(self._set(P0, d, kind, a["top"], reply, rows_by), d, kind)
            got, was = self._get(Pc, d, kind), self._get(P0, d, kind)
            if got != was and got == want:
                out.append((d, kind))
        return out

    def _finalize(
        self,
        scored,
        base,
        version,
        doc_of,
        objective,
        seen,
        goal,
        inventory,
        intent,
        findings,
        start_evals,
    ):
        good = sorted((t for t in scored if t[0] > base + 1e-9), key=lambda t: -t[0])
        uniq: list[tuple[float, str, Any]] = []
        keys: set[tuple] = set()
        for s, label, P in good:
            k = _stable_digest(P) if isinstance(P, dict) else P.key()
            if k in keys:
                continue
            keys.add(k)
            uniq.append((s, label, P))
        out = uniq[: self.top_k]
        remaining = self.budget - (self._now() - start_evals)
        if self.refine and remaining >= 8:
            # d3 chose structure; STAGE-BO refines continuous thresholds on leftover budget.
            cur_doc = (
                (uniq[0][2] if isinstance(uniq[0][2], dict) else doc_of(uniq[0][2]))
                if uniq
                else version.document
            )
            cur_s = uniq[0][0] if uniq else base

            def seeded() -> Version:
                return dataclasses.replace(version, document=cur_doc)

            from recipe_lab.rsi.evolve.d3_stage_bo import D3StageBOProposer

            refiner = D3StageBOProposer(
                self.backend,
                self.space,
                self.evidence,
                client=NullClient(),
                domain_labels=self.domain_labels,
                rng=random.Random(self.rng.random()),
                top_k=2,
                max_evaluations=remaining,
            )
            for c in refiner.propose(findings, seeded(), goal, inventory, intent):
                s = objective(summarize(self.backend.run(c.document, "calib")))
                if s > cur_s + 1e-9:
                    out.append((s, "stage_bo", c.document))
                    cur_doc, cur_s = c.document, s
            out = sorted(out, key=lambda t: -t[0])[: self.top_k]
        return out
