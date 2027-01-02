"""Latency and throughput of an engine (native by default) on one device (performance records).

    python3 tools/gpu_bench.py --package DIR --prompts PROMPTS.jsonl --output OUT.json [--count 400]
        [--device rocm:0] [--base-path DIR] [--engine native] [--concurrency 1,4,16,64] [--throughput-count 512]
        [--served-limits] [--no-length-cut] [--answers OUT.jsonl] [--compare ANSWERS.jsonl]

latency     the first --count prompts as single requests, each alone in its released forwards, --warmup-passes
            untimed passes (graphs are captured on a shape's second use) then one timed pass: p50 / p95 / mean,
            requests/s
many        the public many-question request (``many_questions.py``) at 16, 64 and 128 questions as one request,
            alone in its released forwards and as one shared-context tree: p50 / p95 of --runs requests
throughput  the first --throughput-count prompts in waves of C concurrent requests through the scheduler, each
            request alone in its released forwards and with the default engine arguments (rows of concurrent
            requests merged), two untimed passes then a timed one: requests/s, the mean wave latency and the
            timed pass's graph lookups / misses / captures / replays / eager forwards per C
--served-limits plans the merged waves with the limits the server resolves for the device (its memory class,
then the startup calibration) instead of the engine argument defaults; --no-length-cut plans them without the
model's length cut (``LoadedModel.length_cut_tokens``). --answers writes each merged wave's answers per C and
prompt; --compare counts, per C, the prompts whose answer category differs from an earlier --answers file and
the largest absolute difference of any probability, confidence, Noul or Score value.
Every request is timed with the device synchronized around it.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import many_questions
from gpu_parity import category, load, numbers, system_one
from vllm_srun.config import EngineArgs
from vllm_srun.scheduler import calibration
from vllm_srun.scheduler.batching import Batcher, SharedContext
from vllm_srun.scheduler.scheduler import Scheduler, SchedulerLimits


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def summary(milliseconds: list[float]) -> dict[str, float]:
    return {
        "p50": percentile(milliseconds, 0.5),
        "p95": percentile(milliseconds, 0.95),
        "mean": statistics.mean(milliseconds),
        "min": min(milliseconds),
        "max": max(milliseconds),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--package", required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=400)
    parser.add_argument("--warmup-passes", type=int, default=2)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--concurrency", default="1,4,16,64")
    parser.add_argument("--throughput-count", type=int, default=512)
    parser.add_argument("--device", default="rocm:0")
    parser.add_argument("--base-path")
    parser.add_argument("--engine", default="native")
    parser.add_argument("--no-graphs", action="store_true")
    parser.add_argument("--no-fused", action="store_true")
    parser.add_argument("--served-limits", action="store_true")
    parser.add_argument("--no-length-cut", action="store_true")
    parser.add_argument("--answers", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    for path in (args.output, args.answers):
        if path is not None and path.exists():
            parser.error(f"{path} exists")
    import torch

    model = load(args, args.engine)
    prompts = [json.loads(line) for line in open(args.prompts, encoding="utf-8")]
    result: dict = {
        "schema": "model-runtime-gpu-bench/1",
        "model": model.info.id,
        "device": model.engine_model.device_info.name,
        "engine": args.engine,
        "fast_path_options": {
            "graphs": not args.no_graphs,
            "fused_kernels": not args.no_fused,
        },
    }

    def timed(state, questions, sharing=None):
        torch.cuda.synchronize()
        started = time.perf_counter()
        response = system_one(model, sharing, state, questions)
        torch.cuda.synchronize()
        return 1000 * (time.perf_counter() - started), response

    single = prompts[: args.count]
    for _ in range(args.warmup_passes):
        for prompt in single:
            system_one(model, None, prompt["state"], prompt["questions"])
    milliseconds = [timed(p["state"], p["questions"])[0] for p in single]
    result["latency"] = {
        "requests": len(single),
        "ms": summary(milliseconds),
        "requests_per_s": 1000 * len(single) / sum(milliseconds),
    }
    print(json.dumps({"latency": result["latency"]}), flush=True)

    request = many_questions.request(128)
    shared: SharedContext | None = SharedContext()
    if shared.unavailable(model):
        shared = None
    else:
        shared.bind(model)
    result["many"] = {}
    for n in (16, 64, 128):
        questions = dict(list(request["questions"].items())[:n])
        entry = {}
        for name, sharing in (("alone", None), ("shared", shared)):
            if name == "shared" and sharing is None:
                continue
            for _ in range(5):
                system_one(model, sharing, request["state"], questions)
            milliseconds = [
                timed(request["state"], questions, sharing)[0] for _ in range(args.runs)
            ]
            entry[name] = {
                "ms": summary(milliseconds),
                "shared_prefix": (
                    sharing.share(
                        model.plan(request["state"], questions).items,
                        model.forward_token_budget(),
                    )
                    if sharing is not None
                    else 0
                ),
            }
        result["many"][str(n)] = {"ms": entry["alone"]["ms"], **entry}
        print(
            json.dumps(
                {"many": n, **{k: round(v["ms"]["p50"], 2) for k, v in entry.items()}}
            ),
            flush=True,
        )

    if args.no_length_cut:
        model.length_cut_tokens = None
    engine_args = EngineArgs()
    if args.served_limits:
        engine = model.engine_model
        engine_args, source = calibration.resolve(engine_args, engine.device_info)
        chosen = None
        if calibration.device_class(engine.device_info) is not None:
            chosen = calibration.calibrate(
                model,
                lambda work: work(),
                engine_args.max_num_batched_tokens,
                calibration.gpu_memory(engine.device),
                integrated=engine.device_info.integrated,
            )
        if chosen is not None:
            engine_args = dataclasses.replace(
                engine_args, max_num_batched_tokens=chosen.max_num_batched_tokens
            )
            source = f"{source}, calibrated"
        result["engine_args"] = {
            "max_num_seqs": engine_args.max_num_seqs,
            "max_num_batched_tokens": engine_args.max_num_batched_tokens,
            "source": source,
        }
    result["length_cut_tokens"] = model.length_cut_tokens
    print(
        json.dumps(
            {
                "engine_args": result.get("engine_args"),
                "length_cut_tokens": model.length_cut_tokens,
            }
        ),
        flush=True,
    )

    load_prompts = prompts[: args.throughput_count]
    plans = [model.plan(p["state"], p["questions"]) for p in load_prompts]
    answers: dict[tuple[int, str], dict] = {}
    result["throughput"] = {}
    for name in ("alone", "merged"):
        batcher = Batcher(engine_args)
        batcher.bind(model)
        scheduler = Scheduler(
            model, batcher, SchedulerLimits(max_queue=4096, batch_window_ms=2.0)
        )
        scheduler.start()
        per = {}
        graphs = getattr(model.engine_model, "graphs", None)
        for concurrency in [int(c) for c in args.concurrency.split(",")]:
            for _ in range(3):
                before = dict(graphs.receipt()) if graphs is not None else {}
                latencies = []
                waves = []
                torch.cuda.synchronize()
                started = time.perf_counter()
                for s in range(0, len(plans), concurrency):
                    wave = plans[s : s + concurrency]
                    t = time.perf_counter()
                    futures = [
                        scheduler.submit(
                            p.items, deadline=None, reference=name == "alone"
                        )
                        for p in wave
                    ]
                    results = [future.result() for future in futures]
                    latencies.append(1000 * (time.perf_counter() - t))
                    if name == "merged":
                        waves.append((s, results))
                torch.cuda.synchronize()
                seconds = time.perf_counter() - started
            for s, results in waves:
                for offset, rows in enumerate(results):
                    plan = plans[s + offset]
                    answers[(concurrency, load_prompts[s + offset]["id"])] = {
                        item.question_id: model.answer(item, row)
                        for item, row in zip(plan.items, rows, strict=True)
                    }
            per[str(concurrency)] = {
                "requests_per_s": len(plans) / seconds,
                "wave_ms_mean": statistics.mean(latencies),
            }
            if graphs is not None:
                after = graphs.receipt()
                per[str(concurrency)]["graphs"] = {
                    key: after.get(key, 0) - before.get(key, 0)
                    for key in ("lookups", "misses", "captures", "replays", "eager")
                }
            print(
                json.dumps(
                    {
                        "throughput": name,
                        "concurrency": concurrency,
                        **per[str(concurrency)],
                    }
                ),
                flush=True,
            )
        scheduler.stop()
        result["throughput"][name] = per
    if args.answers is not None:
        with args.answers.open("x", encoding="utf-8") as sink:
            for (concurrency, prompt_id), answer in answers.items():
                row = {"concurrency": concurrency, "id": prompt_id, "answers": answer}
                sink.write(json.dumps(row) + "\n")
    if args.compare is not None:
        earlier = {}
        with args.compare.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                earlier[(row["concurrency"], row["id"])] = row["answers"]
        result["compare"] = {}
        for concurrency in sorted({c for c, _ in answers}):
            changed, largest, compared = 0, 0.0, 0
            for (c, prompt_id), answer in answers.items():
                before = earlier.get((c, prompt_id))
                if c != concurrency or before is None:
                    continue
                compared += 1
                changed += any(
                    category(answer.get(q)) != category(before.get(q))
                    for q in set(answer) | set(before)
                )
                for q in set(answer) & set(before):
                    now, then = numbers(answer[q]), numbers(before[q])
                    for key in set(now) & set(then):
                        largest = max(largest, abs(now[key] - then[key]))
            result["compare"][str(concurrency)] = {
                "prompts": compared,
                "category_changes": changed,
                "max_abs_diff": largest,
            }
        print(json.dumps({"compare": result["compare"]}), flush=True)
    result["fast_path"] = (
        model.engine_model.receipt() if hasattr(model.engine_model, "receipt") else None
    )
    with args.output.open("x", encoding="utf-8") as sink:
        json.dump(result, sink, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
