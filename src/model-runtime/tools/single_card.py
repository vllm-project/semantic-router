"""Capture released and online decisions, then compare two runs offline."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any

from bench_answers import validate_answers

IDENTITY = (
    "model_sha256",
    "family",
    "device",
    "engine",
    "dtype",
    "numerics",
    "engine_args",
)


def require(condition: Any, message: str) -> None:
    if not condition:
        raise ValueError(message)


def encoded(value: Any) -> bytes:
    # Preserve question and criterion order, including for the input fingerprint.
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode()


def validate(case: dict[str, Any]) -> None:
    keys = case["questions"]
    require(isinstance(keys, list) and keys, "missing questions")
    for path, answers in (
        ("released", case["released"]),
        ("online", case["online"]["answers"]),
    ):
        validate_answers(answers, dict.fromkeys(keys), path, case["source"])
        require(list(answers) == keys, f"{path}: question order changed")
    for field in ("input_tokens", "output_tokens"):
        value = case["online"]["usage"][field]
        require(type(value) is int and value >= 0, f"invalid usage.{field}")
    if case["reference"] is not None:
        for path in ("released", "online"):
            counts = case["reference"][path]
            require(
                counts["checked"] == len(keys) and 0 <= counts["matched"] <= len(keys),
                f"{path}: invalid reference counts",
            )
    encoded(case)  # Reject non-finite results even in a manually edited snapshot.


async def replay(runtime: Any, extra: list[dict[str, Any]]) -> dict[str, Any]:
    from vllm_srun.supervision.readiness import CPU_TOLERANCE, GPU_TOLERANCE

    served = runtime.lookup(None)
    card = served.card([])
    require(card["ready"] and "decisions" in card["surfaces"], "decisions unavailable")
    readiness = card["golden"]
    require(readiness["status"] in ("matched", "unverified"), "readiness check failed")
    tolerance = CPU_TOLERANCE if card["accelerator"] == "cpu" else GPU_TOLERANCE
    key = readiness["reference"]
    goldens = [
        g for g in served.family.golden(served.package) if g["surface"] == "decisions"
    ]
    requests = goldens + [{"body": body} for body in extra]
    require(requests, "no decision requests to replay")
    cases = []
    for i, request in enumerate(requests):
        body = request["body"]
        source = f"golden-{i}" if i < len(goldens) else f"extra-{i - len(goldens)}"
        require(isinstance(body.get("questions"), dict), f"{source}: no questions")
        payload = encoded(body)
        released = served.golden_surface("decisions", deepcopy(body))
        status, online = await runtime.call(
            "decisions", deepcopy(body), size=len(payload)
        )
        require(status == 200, f"{source}: status {status}")
        # Keep all decision data, including Vela's top-level spans, sets and thresholds.
        case = {
            "source": source,
            "request_sha256": hashlib.sha256(payload).hexdigest(),
            "questions": list(body["questions"]),
            "released": released,
            "online": {k: v for k, v in online.items() if k not in ("meta", "model")},
            "reference": None,
        }
        validate(case)
        if key and i < len(goldens):
            expected = request["expected"][key]
            counts = {}
            for name, values in (("released", released), ("online", online["answers"])):
                pair = served.model.golden_compare(
                    "decisions", values, expected, tolerance
                )
                require(
                    pair and pair[0] == len(released), f"{source}: incomplete reference"
                )
                counts[name] = {"checked": pair[0], "matched": pair[1]}
            case["reference"] = counts
        cases.append(case)
    return {
        "identity": {k: card[k] for k in IDENTITY},
        "readiness": readiness,
        "tolerance": tolerance,
        "cases": cases,
    }


def read_requests(path: Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    bodies = json.loads(path.read_text(encoding="utf-8"))
    require(
        isinstance(bodies, list)
        and bodies
        and all(isinstance(r, dict) for r in bodies),
        "requests must be a non-empty list of decision bodies",
    )
    return bodies


def capture(args: argparse.Namespace) -> dict[str, Any]:
    from vllm_srun.config import ModelConfig, ServeConfig
    from vllm_srun.runtime import Runtime

    require(args.model.is_dir(), "provide a local model directory")
    require(not args.output.exists(), "output already exists")
    extra = read_requests(args.requests)
    require(isinstance(args.model_options, dict), "model options must be an object")
    model = ModelConfig(
        model=str(args.model.resolve()),
        device=args.device,
        engine=args.engine,
        max_num_batched_tokens=args.max_num_batched_tokens,
        options=args.model_options,
    )
    runtime = Runtime(
        ServeConfig(
            models=(model,),
            offline=True,
            result_cache_entries=0,
            media_workers=0,
            exit_on_device_error=False,
        )
    )
    try:
        runtime.start(background=False)
        result = asyncio.run(replay(runtime, extra))
        identity = result["identity"]
        identity["options"] = args.model_options
        require(identity["device"] == args.device, "unexpected device placement")
    finally:
        errors = runtime.stop()
        require(not errors, f"shutdown failed: {errors}")
    data = encoded(result)
    with args.output.open("xb") as f:
        f.write(data + b"\n")
    return result


def difference(
    left: Any, right: Any, atol: float, thresholds: list[float]
) -> dict[str, Any]:
    """Apply tolerance only to floats. Compare choices and offsets exactly."""
    changes: list[str] = []
    flips: list[dict[str, Any]] = []
    maximum = 0.0
    probability = 0.0

    def visit(a: Any, b: Any, path: str) -> None:
        nonlocal maximum, probability
        if type(a) is not type(b):
            changes.append(path)
        elif isinstance(a, dict):
            if list(a) != list(b):
                changes.append(f"{path} keys/order")
            for k in a:
                if k in b:
                    visit(a[k], b[k], f"{path}.{k}")
        elif isinstance(a, list):
            if len(a) != len(b):
                changes.append(f"{path} length")
            for i, (x, y) in enumerate(zip(a, b, strict=False)):
                visit(x, y, f"{path}[{i}]")
        elif isinstance(a, float):
            delta = abs(a - b)
            maximum = max(maximum, delta)
            if delta > atol:
                changes.append(path)
            if ".probabilities." in path or path.endswith((".noul", "_probability")):
                probability = max(probability, delta)
                for threshold in thresholds:
                    if (a >= threshold) != (b >= threshold):
                        flips.append({"field": path, "threshold": threshold})
        elif a != b:
            changes.append(path)

    visit(left, right, "$")
    return {
        "max_abs": maximum,
        "max_probability_delta": probability,
        "changes": changes,
        "threshold_flips": flips,
    }


def compare(
    a: dict[str, Any], b: dict[str, Any], args: argparse.Namespace
) -> dict[str, Any]:
    thresholds = args.threshold or [0.5]
    require(math.isfinite(args.atol) and args.atol >= 0, "invalid atol")
    require(all(0 <= t <= 1 for t in thresholds), "invalid threshold")
    for field in ("identity", "readiness", "tolerance"):
        require(a[field] == b[field], f"{field} changed")
    require(all(a["identity"].get(k) for k in IDENTITY), "incomplete identity")
    require(a["cases"] and len(a["cases"]) == len(b["cases"]), "incomplete replay")
    rows = []
    compatible = True
    reference_ok = bool(a["readiness"]["reference"])
    for x, y in zip(a["cases"], b["cases"], strict=True):
        validate(x)
        validate(y)
        if x["reference"] != y["reference"]:
            compatible = False
        for key in ("source", "request_sha256", "questions"):
            require(x[key] == y[key], f"{key} changed")
        row = {
            "source": x["source"],
            "reference_a": x["reference"],
            "reference_b": y["reference"],
        }
        for path in ("released", "online"):
            delta = difference(x[path], y[path], args.atol, thresholds)
            row[path] = delta
            if delta["changes"] or delta["threshold_flips"]:
                compatible = False
        if x["source"].startswith("golden-"):
            for case in (x, y):
                ref = case["reference"]
                if ref is None or ref["online"]["matched"] != len(case["questions"]):
                    reference_ok = False
        for version, case in (("a", x), ("b", y)):
            gap = difference(
                case["released"], case["online"]["answers"], 0.0, thresholds
            )
            row[f"released_to_online_{version}"] = {
                "max_probability_delta": gap["max_probability_delta"],
                "threshold_flips": gap["threshold_flips"],
            }
        rows.append(row)
    return {
        "compatible": compatible,
        "online_reference_matched": reference_ok,
        "readiness": a["readiness"],
        "cases": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("capture")
    record.add_argument("--model", type=Path, required=True)
    record.add_argument(
        "--device", required=True, help="exact device label, e.g. cpu or npu:0"
    )
    record.add_argument("--engine", default="native")
    record.add_argument("--max-num-batched-tokens", type=int)
    record.add_argument("--model-options", type=json.loads, default={})
    record.add_argument("--requests", type=Path)
    record.add_argument("--output", type=Path, required=True)
    check = commands.add_parser("compare")
    check.add_argument("captures", nargs=2, type=Path)
    check.add_argument("--atol", type=float, default=0.0)
    check.add_argument("--threshold", type=float, action="append")
    check.add_argument("--require-online-reference", action="store_true")
    args = parser.parse_args()
    if args.command == "capture":
        result = capture(args)
        summary = {"readiness": result["readiness"], "requests": len(result["cases"])}
        print(json.dumps(summary))
    else:
        a, b = [json.loads(p.read_text(encoding="utf-8")) for p in args.captures]
        report = compare(a, b, args)
        print(json.dumps(report, indent=2))
        if not report["compatible"] or (
            args.require_online_reference and not report["online_reference_matched"]
        ):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
