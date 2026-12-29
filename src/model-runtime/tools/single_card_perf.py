"""Measure one fixed group of local decision requests per fresh process."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import statistics
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

from bench_answers import validate_answers
from single_card import IDENTITY, difference, encoded, read_requests, require


def summary(times: list[float], width: int) -> dict[str, float]:
    require(times and all(math.isfinite(t) and t > 0 for t in times), "bad durations")
    return {
        "p50_ms": statistics.median(times),
        "p95_ms": sorted(times)[math.ceil(0.95 * len(times)) - 1],
        "requests_per_second": width * 1000 / statistics.mean(times),
    }


def check(left: Any, right: Any, atol: float) -> None:
    encoded(right)
    delta = difference(left, right, atol, [0.5])
    require(not delta["changes"] and not delta["threshold_flips"], "responses changed")


async def exercise(
    runtime: Any, device: Any, args: argparse.Namespace
) -> dict[str, Any]:
    from vllm_srun.timing import ServerTiming

    card = runtime.lookup(None).card([])
    require(card["ready"] and card["device"] == args.device, "unexpected placement")
    bodies = read_requests(args.requests)
    require(bodies and all(b.get("questions") for b in bodies), "empty request group")
    sizes = [len(encoded(b)) for b in bodies]
    times = []
    timings = []
    first = None
    for i in range(args.warmup + args.samples):
        group = deepcopy(bodies)
        marks = [ServerTiming() for _ in group]
        if device and i == args.warmup:
            device.reset_peak_memory_stats()
        start = time.perf_counter_ns()
        responses = await asyncio.gather(
            *(
                runtime.call("decisions", b, size=n, timing=t)
                for b, n, t in zip(group, sizes, marks, strict=True)
            )
        )
        if device:
            device.synchronize()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        values = []
        for j, (status, response) in enumerate(responses):
            require(status == 200, f"request {j} failed with {status}")
            validate_answers(response["answers"], bodies[j]["questions"], "online", j)
            require(
                list(response["answers"]) == list(bodies[j]["questions"]),
                "order changed",
            )
            values.append(
                {k: v for k, v in response.items() if k not in ("meta", "model")}
            )
        if first is None:
            first = values
        check(first, values, args.atol)
        if i >= args.warmup:
            times.append(elapsed)
            timings.append(
                [
                    {
                        k: 1000 * getattr(m, k)
                        for k in ("tokenize", "queue", "forward", "post")
                    }
                    for m in marks
                ]
            )
    identity = {k: card[k] for k in IDENTITY}
    identity.update(
        requests_sha256=hashlib.sha256(encoded(bodies)).hexdigest(),
        width=len(bodies),
        warmup=args.warmup,
        samples=args.samples,
        affinity=(
            sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None
        ),
        env={
            k: os.getenv(k)
            for k in (
                "PYTHONHASHSEED",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
            )
        },
    )
    return {
        "identity": identity,
        "answers": first,
        "group_ms": times,
        "request_phases_ms": timings,
        "peak_bytes": device.max_memory_allocated() if device else None,
    }


def record(args: argparse.Namespace) -> None:
    from vllm_srun.config import ModelConfig, ServeConfig
    from vllm_srun.runtime import Runtime

    require(
        args.samples >= 20 and args.warmup >= 1, "need warmup and at least 20 groups"
    )
    require(args.model.is_dir() and not args.output.exists(), "check local paths")
    device = None
    if args.device == "npu:0":
        import torch
        import torch_npu  # noqa: F401

        device = torch.npu
        require(device.device_count() == 1, "reserve one NPU")
        device.set_device(0)
    model = ModelConfig(
        model=str(args.model.resolve()),
        device=args.device,
        engine="native",
        max_num_batched_tokens=args.max_num_batched_tokens,
    )
    runtime = Runtime(
        ServeConfig(
            models=(model,),
            offline=True,
            media_workers=0,
            result_cache_entries=0,
            exit_on_device_error=False,
        )
    )
    try:
        start = time.monotonic()
        runtime.start(background=False)
        if device:
            device.synchronize()
        startup = time.monotonic() - start
        print(f"ready in {startup:.2f} s", flush=True)
        result = asyncio.run(exercise(runtime, device, args))
        result["startup_s"] = startup
    finally:
        require(not runtime.stop(), "shutdown failed")
    with args.output.open("xb") as f:
        f.write(encoded(result) + b"\n")
    print(summary(result["group_ms"], result["identity"]["width"]))


def compare(runs: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    # Input order is chronological. Keep both pair directions and the A/A spread.
    require(len(runs) == 4, "expected four captures")
    spec = runs[0]["identity"]
    n, width = spec["samples"], spec["width"]
    per_run = []
    for run in runs:
        require(run["identity"] == spec, "different workloads or environments")
        require(len(run["group_ms"]) == n and n >= 20, "incomplete run")
        require(len(run["request_phases_ms"]) == n, "incomplete phase capture")
        for group in run["request_phases_ms"]:
            require(len(group) == width, "missing request timing")
            for phase in group:
                require(
                    set(phase) == {"tokenize", "queue", "forward", "post"}
                    and all(math.isfinite(v) and v >= 0 for v in phase.values()),
                    "invalid request timing",
                )
        require(len(run["answers"]) == width and width > 0, "missing answers")
        check(runs[0]["answers"], run["answers"], args.atol)
        if spec["device"] == "npu:0":
            require(run["peak_bytes"] > 0, "missing device peak")
        per_run.append(summary(run["group_ms"], width))
    a, b = ([i for i, k in enumerate(args.order) if k == side] for side in "AB")
    pooled = [
        summary([t for i in indices for t in runs[i]["group_ms"]], width)
        for indices in (a, b)
    ]
    review = []
    stats = {}
    for name, bound in (("p50_ms", args.p50_limit), ("p95_ms", args.p95_limit)):
        delta = 100 * (pooled[1][name] / pooled[0][name] - 1)
        spread = 100 * abs(per_run[a[1]][name] / per_run[a[0]][name] - 1)
        pairs = [
            100 * (per_run[j][name] / per_run[i][name] - 1)
            for i, j in zip(a, b, strict=True)
        ]
        stats[name] = {"delta_pct": delta, "aa_pct": spread, "paired_pct": pairs}
        if max(delta, spread, min(pairs)) > bound:
            review.append(name)
    peaks = [run["peak_bytes"] for run in runs]
    if spec["device"] == "npu:0" and max(peaks[i] for i in b) > max(
        peaks[i] for i in a
    ):
        review.append("peak_bytes")
    return {
        "order": args.order,
        "per_run": per_run,
        "A": pooled[0],
        "B": pooled[1],
        "changes": stats,
        "peak_bytes": peaks,
        "startup_s": [run["startup_s"] for run in runs],
        "review": review,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atol", type=float, default=1e-6)
    sub = parser.add_subparsers(dest="action", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("--model", type=Path, required=True)
    rec.add_argument("--requests", type=Path, required=True)
    rec.add_argument("--output", type=Path, required=True)
    rec.add_argument("--device", choices=("cpu", "npu:0"), required=True)
    rec.add_argument("--samples", type=int, default=32)
    rec.add_argument("--warmup", type=int, default=4)
    rec.add_argument("--max-num-batched-tokens", type=int)
    cmp = sub.add_parser("compare")
    cmp.add_argument("--order", choices=("ABBA", "BAAB"), required=True)
    cmp.add_argument("--p50-limit", type=float, required=True, help="percentage")
    cmp.add_argument("--p95-limit", type=float, required=True, help="percentage")
    cmp.add_argument("runs", nargs=4, type=Path)
    args = parser.parse_args()
    require(math.isfinite(args.atol) and args.atol >= 0, "invalid tolerance")
    if args.action == "record":
        record(args)
    else:
        require(len({p.resolve() for p in args.runs}) == 4, "duplicate run")
        for bound in (args.p50_limit, args.p95_limit):
            require(math.isfinite(bound) and bound >= 0, "invalid limit")
        result = compare([json.loads(p.read_bytes()) for p in args.runs], args)
        print(json.dumps(result, indent=2))
        if result["review"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
