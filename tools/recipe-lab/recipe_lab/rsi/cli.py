"""recipe-lab rsi subcommands (canonical orchestration CLI)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import yaml

from recipe_lab.rsi.adapters_builtin import MemoryEvidence, StaticInventory
from recipe_lab.rsi.models import IntentSpec
from recipe_lab.rsi.orchestrator import NotDeployed, RSIOrchestrator, WorkdirBusy

# What a running loop takes from the intent file when it changes. The runtime
# bindings, the inventory, the redlines and the proposers it was built with take
# effect on a restart
RESTART = ("runtime_bindings", "providers", "models", "redlines", "long_loop")
RELOADED = (
    "profile",
    "autonomy",
    "graduation",
    "schedule",
    "short_loop",
    "objectives",
    "constraints",
    "evaluation",
)


def _load_intent(path: Path) -> IntentSpec:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit("intent must be a mapping")
    return IntentSpec.from_mapping(data)


# Commands that read the state and change nothing, the Router's config included
READ_ONLY = frozenset({"plan", "status", "ledger"})
# Commands that may take over the Router's current recipe as the first version
ADOPTING = frozenset({"bootstrap", "run", "autotune"})


def _live(intent: IntentSpec) -> bool:
    """Whether the intent binds a live Router, whose config RSI deploys: any
    runtime binding does, as autotune reads them all."""
    return bool(intent.runtime_bindings)


def _orch(args: argparse.Namespace) -> RSIOrchestrator:
    intent = _load_intent(Path(args.intent))
    models = list(args.model or [])
    # a rollback or an approval deploys through the live Router's actuator; a
    # read-only command reads the workdir and never builds it
    if (_live(intent) and args.cmd not in READ_ONLY) or args.cmd == "autotune":
        from recipe_lab.rsi.live import build_orchestrator

        return build_orchestrator(
            intent, Path(args.workdir), models=models, adopt=args.cmd in ADOPTING
        )
    evidence_items = []
    if args.evidence:
        for line in Path(args.evidence).read_text(encoding="utf-8").splitlines():
            if line.strip():
                evidence_items.append(json.loads(line))
    return RSIOrchestrator(
        intent=intent,
        workdir=Path(args.workdir),
        inventory=StaticInventory(models),
        evidence=MemoryEvidence(evidence_items),
    )


def _autotune(orch: RSIOrchestrator, args: argparse.Namespace) -> int:
    import itertools
    import time

    from recipe_lab.rsi.live.backend import NotEnoughReplay

    path = Path(args.intent)
    seen, started = path.stat().st_mtime, _load_intent(path)
    try:
        _print(orch.ensure_bootstrap())
    except WorkdirBusy as e:
        # the round bootstraps too; a loop waits for the workdir, one round fails
        _print({"status": "busy", "detail": str(e)})
        if not args.forever:
            return 1
    from recipe_lab.rsi.live.factory import LiveSettings

    st = LiveSettings.from_intent(orch.intent)
    args._meta = {
        "every": st.meta_every,
        "seeds": st.meta_seeds,
        "proposals": st.meta_proposals,
        "dir": Path(args.workdir),
    }
    rounds = itertools.count() if args.forever else range(args.rounds)
    failed = False
    for i in rounds:
        try:
            saved = path.stat().st_mtime
            if saved != seen:
                seen = saved
                _print(_reload_intent(orch, _load_intent(path), started))
        except (SystemExit, Exception) as e:
            # a missing, half-written or broken intent keeps the one the loop runs
            _print({"intent": "not reloaded", "detail": f"{type(e).__name__}: {e}"})
        try:
            res = orch.run_once().to_dict()
        except NotEnoughReplay as e:
            res = {"status": "waiting_for_replay", "detail": str(e)}
        except WorkdirBusy as e:
            res = {"status": "busy", "detail": str(e)}
        res["round"] = i
        _print(res)
        failed = failed or res.get("status") == "apply_failed"
        meta = getattr(args, "_meta", None)
        if meta and meta["every"] and (i + 1) % meta["every"] == 0:
            from recipe_lab.rsi.live.meta import meta_tune

            try:
                _print(
                    {
                        "meta": meta_tune(
                            orch,
                            meta["dir"],
                            seeds=meta["seeds"],
                            proposals=meta["proposals"],
                            round_id=i,
                        )
                    }
                )
            except NotEnoughReplay as e:
                _print({"meta": {"status": "waiting_for_replay", "detail": str(e)}})
        if args.every and (args.forever or i + 1 < args.rounds):
            time.sleep(args.every)
    # a round that did not deploy what it promoted fails the run, as the
    # Dashboard's Run once reads it
    return 1 if failed else 0


def _reload_intent(orch: RSIOrchestrator, new: IntentSpec, started: IntentSpec) -> dict:
    """Take what the saved intent changed into the running loop. started is the
    file as the loop first read it, since building the loop fills in models."""
    old = orch.intent
    orch.intent = dataclasses.replace(old, **{f: getattr(new, f) for f in RELOADED})
    out: dict = {"intent": "reloaded", "autonomy": orch.intent.autonomy.value}
    changed = [f for f in RESTART if getattr(new, f) != getattr(started, f)]
    if changed:
        out["restart_needed"] = f"{', '.join(changed)} changed; they apply on a restart"
    return out


def _persist_autonomy(path: Path, mode: str) -> None:
    """Write the mode set-autonomy accepted into the intent file, which a running
    loop reads again."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if "spec" in data:
        data["spec"] = spec = data["spec"] or {}
    else:
        spec = data
    autonomy = spec.get("autonomy") if isinstance(spec.get("autonomy"), dict) else {}
    spec["autonomy"] = {**autonomy, "mode": mode}
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    tmp.replace(path)


def _print(obj: dict) -> None:
    json.dump(obj, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="recipe-lab rsi")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--intent", required=True, help="IntentSpec YAML path")
        sp.add_argument("--workdir", default=".rsi", help="RSI state directory")
        sp.add_argument(
            "--model",
            action="append",
            default=[],
            help="Inventory model name (repeatable)",
        )
        sp.add_argument(
            "--evidence",
            default=None,
            help="JSONL evidence file (outcome/class per line)",
        )

    for name in ("plan", "status", "bootstrap", "run", "ledger"):
        sp = sub.add_parser(name)
        add_common(sp)

    sp = sub.add_parser(
        "autotune",
        help="tune the router from replay: bootstrap, then run the loop (needs only the intent)",
    )
    add_common(sp)
    sp.add_argument("--rounds", type=int, default=1, help="iterations to run now")
    sp.add_argument(
        "--every",
        type=float,
        default=0.0,
        help="seconds between iterations; 0 runs them back to back",
    )
    sp.add_argument("--forever", action="store_true", help="keep going until stopped")

    sp = sub.add_parser("set-autonomy")
    add_common(sp)
    sp.add_argument("mode", choices=["observe", "propose", "shadow", "canary", "auto"])

    sp = sub.add_parser("approve")
    add_common(sp)
    sp.add_argument("candidate_id")

    sp = sub.add_parser("rollback")
    add_common(sp)
    sp.add_argument("--to", dest="version_id", default=None)

    sp = sub.add_parser("sim", help="closed-loop study on the synthetic routing world")
    sp.add_argument("--seeds", type=int, default=20)
    sp.add_argument("--rounds", type=int, default=12)
    sp.add_argument("--workers", type=int, default=8)
    sp.add_argument(
        "--scenario", action="append", default=None, help="repeatable; default all"
    )
    sp.add_argument("--out", default=None, help="write full JSON results here")

    sp = sub.add_parser("real", help="closed-loop study on real multi-model outcomes")
    sp.add_argument("--data", default=None, help="routerbench_0shot.pkl path")
    sp.add_argument(
        "--dataset",
        default="routerbench",
        choices=["routerbench", "sprout", "llmrouterbench"],
    )
    sp.add_argument("--d3-model", default="vllm-sr/d3-flash")
    sp.add_argument(
        "--visibility",
        default="full",
        choices=["full", "served"],
        help="served: evidence holds only the answering model plus exploration",
    )
    sp.add_argument("--explore", type=float, default=0.1)
    sp.add_argument(
        "--history", type=int, default=3, help="windows of replay to learn from"
    )
    sp.add_argument(
        "--budget", type=int, default=0, help="calib evals per proposer call"
    )
    sp.add_argument("--d3-cache", default=None, help="disk cache for d3 answers")
    sp.add_argument("--seeds", type=int, default=5)
    sp.add_argument("--rounds", type=int, default=12)
    sp.add_argument("--workers", type=int, default=8)
    sp.add_argument("--scenario", action="append", default=None)
    sp.add_argument("--arm", action="append", default=None)
    sp.add_argument(
        "--validate-router",
        action="store_true",
        help="check final recipes with the router image",
    )
    sp.add_argument("--out", default=None)

    sp = sub.add_parser(
        "feedback", help="record a result signal, or judge shadow answers pairwise"
    )
    fb = sp.add_subparsers(dest="fb_cmd", required=True)
    f1 = fb.add_parser("submit")
    f1.add_argument("--outcomes", required=True)
    f1.add_argument("--replay-id", required=True)
    f1.add_argument("--model", required=True)
    f1.add_argument(
        "--verdict",
        required=True,
        choices=["good_fit", "overprovisioned", "underpowered", "failed"],
    )
    f1.add_argument("--source", default="user")
    f2 = fb.add_parser("judge")
    f2.add_argument("--outcomes", required=True)
    f2.add_argument("--mgmt-url", default="http://127.0.0.1:8080")
    f2.add_argument("--router-url", default="http://127.0.0.1:8899")
    f2.add_argument("--blinding-key", required=True)
    f2.add_argument("--limit", type=int, default=None)

    sp = sub.add_parser("init")
    sp.add_argument("--output", required=True)
    sp.add_argument("--name", default="default")
    sp.add_argument(
        "--preset",
        default="balanced",
        help="Strategy preset: cost_saver | balanced | quality_first | latency_first (or Chinese alias)",
    )
    sp.add_argument("--proposer", default="d3_stage_bo", choices=("d3_stage_bo",))
    sp.add_argument(
        "--decision-backend",
        default="auto",
        choices=("auto", "hosted_d3", "local_d3", "router_llm", "openai_chat", "none"),
        help="Decision model backend for d3_stage_bo semantic layer",
    )
    sp.add_argument(
        "--decision-model",
        default=None,
        help="Model name/alias for the decision backend",
    )
    sp.add_argument("--min-quality", type=float, default=None)
    sp.add_argument("--max-cost-per-1k", type=float, default=None)
    sp.add_argument("--max-p95-ms", type=float, default=None)
    sp.add_argument("--max-error-rate", type=float, default=None)
    sp.add_argument("--provider-name", default="local")
    sp.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    sp.add_argument("--autonomy", default="shadow")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "init":
        intent = IntentSpec.from_preset(
            args.preset,
            name=args.name,
            min_quality=args.min_quality,
            max_cost_per_1k=args.max_cost_per_1k,
            max_p95_ms=args.max_p95_ms,
            max_error_rate=args.max_error_rate,
            proposers=[args.proposer],
            autonomy_mode=args.autonomy,
            runtime_bindings={
                "evidence": "replay_api",
                "router_mgmt_url": "http://127.0.0.1:8080",
                "actuator": "management",
                "prune": True,
                "internal_llm": True,
                "agent_plugins": 1,
                "live_canary": True,
                "explore_rate": 0.3,
                "decision_backend": args.decision_backend,
                **(
                    {"decision_model": args.decision_model}
                    if args.decision_model
                    else {}
                ),
            },
        )
        doc = intent.to_dict()
        doc["spec"]["inventory"]["providers"] = [
            {
                "name": args.provider_name,
                "base_url": args.base_url,
                "discovery": "openai_models",
            }
        ]
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        _print(
            {
                "status": "ok",
                "path": str(out),
                "profile": intent.profile,
                "proposer": args.proposer,
            }
        )
        return 0

    if args.cmd == "feedback":
        from recipe_lab.rsi.feedback import (
            FeedbackIntake,
            PairwiseJudgeGrader,
            RouterLLM,
        )

        intake = FeedbackIntake(args.outcomes)
        if args.fb_cmd == "submit":
            _print(
                {
                    "recorded": intake.submit(
                        args.replay_id, args.model, args.verdict, source=args.source
                    )
                }
            )
        else:
            _print(
                PairwiseJudgeGrader(
                    args.mgmt_url,
                    RouterLLM(args.router_url),
                    intake,
                    blinding_key=args.blinding_key,
                ).run(limit=args.limit)
            )
        return 0

    if args.cmd == "sim":
        from recipe_lab.rsi.sim.experiment import (
            SCENARIOS,
            format_table,
            run_experiments,
        )

        result = run_experiments(
            seeds=args.seeds,
            rounds=args.rounds,
            scenarios=tuple(args.scenario or SCENARIOS),
            workers=args.workers,
        )
        print(format_table(result["summary"]))
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(
                json.dumps(result, indent=1, sort_keys=True), encoding="utf-8"
            )
        return 0

    if args.cmd == "real":
        from recipe_lab.rsi.realdata import experiment as rb

        if args.data:
            rb.DATA = Path(args.data)
        result = rb.run_experiments(
            seeds=args.seeds,
            rounds=args.rounds,
            scenarios=tuple(args.scenario or rb.SCENARIOS),
            arms=tuple(args.arm) if args.arm else None,
            workers=args.workers,
            dataset=args.dataset,
            opts={
                "d3_model": args.d3_model,
                "d3_cache": args.d3_cache,
                "budget": args.budget,
                "visibility": args.visibility,
                "explore": args.explore,
                "history": args.history,
            },
        )
        print(rb.format_table(result["summary"]))
        if args.validate_router:
            result["router_validation"] = rb.validate_with_router(result["trials"])
            print(
                "\nrouter -validate-config:",
                json.dumps(result["router_validation"], indent=1),
            )
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(
                json.dumps(result, indent=1, sort_keys=True, default=str),
                encoding="utf-8",
            )
        return 0

    try:
        orch = _orch(args)
    except NotDeployed as e:
        _print({"status": "error", "detail": str(e)})
        return 1
    try:
        return _dispatch(orch, args, parser)
    except WorkdirBusy as e:
        _print({"status": "busy", "detail": str(e)})
        return 1


def _dispatch(orch: RSIOrchestrator, args, parser) -> int:
    if args.cmd == "plan":
        _print(orch.plan())
        return 0
    if args.cmd == "status":
        _print(orch.status())
        return 0
    if args.cmd == "bootstrap":
        res = orch.ensure_bootstrap()
        _print(res)
        return 1 if res.get("status") == "error" else 0
    if args.cmd == "run":
        res = orch.run_once().to_dict()
        _print(res)
        return 1 if res.get("status") == "apply_failed" else 0
    if args.cmd == "autotune":
        return _autotune(orch, args)
    if args.cmd == "ledger":
        _print({"events": orch.ledger.top(limit=50)})
        return 0
    if args.cmd == "set-autonomy":
        res = orch.set_autonomy(args.mode)
        if res.get("status") == "ok":
            _persist_autonomy(Path(args.intent), args.mode)
        _print(res)
        return 0
    # a command that did not do what it was asked exits 1, so a caller such as
    # the Dashboard reports it as failed
    if args.cmd == "approve":
        res = orch.approve(args.candidate_id).to_dict()
        _print(res)
        return 0 if res.get("status") == "promoted" else 1
    if args.cmd == "rollback":
        res = orch.rollback(args.version_id)
        _print(res)
        return 0 if res.get("status") == "ok" else 1
    parser.error(f"unknown command {args.cmd}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
