"""Import independent runner, transport and grader receipts into the loop."""

from pathlib import Path

import yaml

from recipe_lab.core import loop_evidence as evidence
from recipe_lab.core.loop_evidence import check, component, digest, sha
from recipe_lab.evidence import execution_usage
from recipe_lab.evidence.schedule import canonical


def _outcome(files, folder, result, spec):
    score_path = folder / "grade" / "score.json"
    if result.get("submitted") is False:
        end = files.json(folder / "execution-end.json")
        check(
            not score_path.exists()
            and result.get("grade") is None
            and result["termination"] in evidence.AGENT_BUDGET_STOPS
            and end.get("submitted") is False
            and end["termination"] == result["termination"]
            and end["result_sha256"] == files.refs[str(folder / "result.json")],
            "unverified budget stop or conflicting grade",
        )
        return {
            "correct": False,
            "passed": 0,
            "total": len(spec["expected_criteria"]),
            "failed": [],
            "grade_status": "not_run_no_submission",
        }
    score = files.json(score_path)
    check(
        score["result_sha256"] == files.refs[str(folder / "result.json")]
        and sha(score["judge_sha256"]) == sha(spec["judge_sha256"]),
        "independent grade belongs to another result or judge",
    )
    return evidence._grade_summary(score, spec["expected_criteria"])


def _episode(files, root, args, config_hash, name, controls, cards):
    task = component(name)
    folder = root / "runs" / task / args.arm / "main"
    binding_path = root / "bindings" / task / (args.arm + ".json")
    binding = files.json(binding_path)
    result_path = folder / "result.json"
    result = files.json(result_path)
    evidence.check_runtime_result(result, task)
    spec = controls["case"]
    sha(spec["instruction_sha256"])
    sha(controls["runner_sha256"])
    check(
        type(controls["client_window"]) is int and controls["client_window"] > 0,
        "invalid client window",
    )
    check(
        binding["controls_sha256"] == digest(canonical(controls).encode())
        and binding["source_sha256"] == config_hash
        and binding["task"] == task
        and binding["arm"] == args.arm
        and binding["public_model"] == args.public_model
        and binding["frozen_sha256"] == files.refs[str(root / "frozen.json")]
        and result["binding_sha256"] == files.refs[str(binding_path)],
        "task, split, policy or controls changed",
    )
    seconds = result["agent_seconds"]
    check(evidence.is_number(seconds) and seconds > 0, "invalid task duration")
    requests = files.read(folder / "requests.jsonl")
    check(digest(requests) == result["requests_sha256"], "request log changed")
    for receipt in ("execution-start.json", "execution-end.json"):
        if (folder / receipt).exists():
            files.read(folder / receipt)
    analysis = {}
    if cards:
        check(
            result.get("grade") is None, "routed result must reference a separate grade"
        )
        transport = files.read(folder / "router-replay.jsonl")
        sources = {"events": requests, "replay": transport}
        analysis = evidence.traffic(
            requests, result, args.public_model, cards, args.strong
        )
    else:
        transport = files.read(folder / "provider.jsonl")
        sources = {"native": requests, "provider": transport}
    check(digest(transport) == result["transport_sha256"], "transport log changed")
    if "counters_sha256" in result:
        counters = files.read(folder / "counters.json")
        check(
            digest(counters) == result["counters_sha256"], "provider counters changed"
        )
        sources["counters"] = counters
    usage = execution_usage.receipt(
        **sources,
        config=config_hash,
        roles={args.strong: "strong", **({args.fast: "fast"} if args.fast else {})},
    )
    calls = usage["calls"]
    check(
        usage["requests_complete"]
        and calls
        and all(isinstance(c.get("request_id"), str) and c["request_id"] for c in calls)
        and type(result["model_requests"]) is int
        and len(calls) == result["model_requests"],
        "incomplete or conflicting transport evidence",
    )
    if cards:
        check(all(c["model"] in cards for c in calls), "undeclared routed model")
    return {
        "active_sha256": sha(binding["active_runtime_hash"]),
        "controls": controls,
        "seconds": seconds,
        "termination": result["termination"],
        "usage": usage,
        **analysis,
        **_outcome(files, folder, result, spec),
    }


def read_bundle(args):
    """Keep endpoint controls out of recipe planning, proposals and search ancestry."""
    root = Path(args.run).resolve()
    config = Path(args.config).resolve()
    files = evidence.Files()
    config_bytes = files.read(config)
    check(config_bytes.strip(), "empty deployment policy")
    config_hash = digest(config_bytes)
    frozen = files.json(root / "frozen.json")
    check(
        frozen["schema"] == "recipe-lab-run-receipts-v1"
        and evidence.packet_split(frozen, args.split) == frozen["split"] == "dev"
        and frozen["cases"]
        and sorted(frozen["planned_tasks"]) == sorted(frozen["cases"]),
        "expected a complete frozen development allocation",
    )
    check(args.fast != args.strong, "work and strong models must differ")
    cards = {}
    extra = {}
    if args.format == "routed":
        doc = yaml.safe_load(config_bytes)
        recipe = evidence.require_isolated(doc, args.public_model)
        cards = {
            m["name"]: m.get("provider_model_id") or m["name"]
            for m in doc["providers"]["models"]
        }
        check(
            args.strong in cards and (not args.fast or args.fast in cards),
            "unknown provider alias",
        )
        extra = {"recipe": recipe["name"], "format": "routed"}
    else:
        check(not args.based_on, "invalid endpoint control")
    arm = component(args.arm)
    cases = {
        name: _episode(
            files,
            root,
            args,
            config_hash,
            name,
            {**frozen["controls"], "case": spec},
            cards,
        )
        for name, spec in sorted(frozen["cases"].items())
    }
    calls = [call for case in cases.values() for call in case["usage"]["calls"]]
    check(
        len({case["active_sha256"] for case in cases.values()}) == 1
        and len({c["request_id"] for c in calls}) == len(calls)
        and (not cards or len({c["replay_id"] for c in calls}) == len(calls)),
        "runtime changed or a request was reused",
    )
    usage = execution_usage.summarize(
        {"usage": c["usage"], "seconds": c["seconds"], "strict": c["correct"]}
        for c in cases.values()
    )
    return {
        "kind": "measurement" if cards else "endpoint",
        **extra,
        "arm": arm,
        "split": "dev",
        "hypothesis": args.hypothesis,
        "based_on": args.based_on,
        "public_model": args.public_model,
        "strong_model": args.strong,
        **({"fast_model": args.fast} if args.fast else {}),
        "config": str(config),
        "config_sha256": config_hash,
        "cases": cases,
        "execution_usage": usage,
        "evidence": files.refs,
    }
