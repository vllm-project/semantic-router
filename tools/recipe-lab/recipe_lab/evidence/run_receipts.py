"""Import independent runner, transport and grader receipts into the loop."""

from pathlib import Path

from recipe_lab.core import loop_evidence as evidence
from recipe_lab.core.loop_evidence import check, component, digest, sha
from recipe_lab.evidence import execution_usage
from recipe_lab.evidence.schedule import canonical


def _episode(files, root, args, config_hash, name, controls):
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
    provider = files.read(folder / "provider.jsonl")
    check(digest(provider) == result["transport_sha256"], "transport log changed")
    usage = execution_usage.receipt(
        native=requests,
        provider=provider,
        config=config_hash,
        roles={args.strong: "strong", **({args.fast: "fast"} if args.fast else {})},
    )
    calls = usage["calls"]
    check(
        usage["requests_complete"]
        and calls
        and type(result["model_requests"]) is int
        and len(calls) == result["model_requests"],
        "incomplete or conflicting transport evidence",
    )
    score = files.json(folder / "grade" / "score.json")
    check(
        score["result_sha256"] == files.refs[str(result_path)]
        and sha(score["judge_sha256"]) == sha(spec["judge_sha256"]),
        "independent grade belongs to another result or judge",
    )
    return {
        "active_sha256": sha(binding["active_runtime_hash"]),
        "controls": controls,
        "seconds": seconds,
        "termination": result["termination"],
        "usage": usage,
        **evidence._grade_summary(score, spec["expected_criteria"]),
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
    check(args.fast != args.strong and not args.based_on, "invalid endpoint control")
    arm = component(args.arm)
    cases = {
        name: _episode(
            files, root, args, config_hash, name, {**frozen["controls"], "case": spec}
        )
        for name, spec in sorted(frozen["cases"].items())
    }
    calls = [call for case in cases.values() for call in case["usage"]["calls"]]
    check(
        len({case["active_sha256"] for case in cases.values()}) == 1
        and len({c["request_id"] for c in calls}) == len(calls),
        "runtime changed or a request was reused",
    )
    usage = execution_usage.summarize(
        {"usage": c["usage"], "seconds": c["seconds"], "strict": c["correct"]}
        for c in cases.values()
    )
    return {
        "kind": "endpoint",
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
