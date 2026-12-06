"""Compare cold and repeated text states with the Decision 3.0 state cache.

With no package, use the small state-once test model. Pass the directory or
hub name of the production model with --package to time real weights. Each
request pair asks different questions about the same text, one batch at a
time. The runtime's answer cache is disabled in both arms.
"""

import argparse
import asyncio
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import torch
from vllm_srun.config import EngineArgs, ModelConfig, ServeConfig
from vllm_srun.engines.native.models import branch_cache
from vllm_srun.runtime import Runtime
from vllm_srun.testing.decision3 import write_fixture


def run_trial(package, revision, device, dtype, cache_bytes, pairs, words):
    runtime = Runtime(
        ServeConfig(
            models=(
                ModelConfig(
                    model=package,
                    revision=revision,
                    device=device,
                    options={"state_cache_bytes": cache_bytes},
                ),
            ),
            engine_args=EngineArgs(dtype=dtype, max_num_batched_tokens=8192),
            result_cache_entries=0,
            threads=2,
            media_workers=0,
        )
    )
    runtime.start(background=False)
    try:
        model = runtime.lookup(None).model
        eng = model.engine_model
        encode_samples, question_samples, serves, outcomes = [], [], [], []
        sync = (
            (lambda: torch.cuda.synchronize(eng.device))
            if eng.device.type == "cuda"
            else lambda: None
        )
        counts = [0, 0]
        states = []

        def measure(fn, times):
            def wrapped(*args, **kwargs):
                sync()
                t = perf_counter()
                out = fn(*args, **kwargs)
                sync()
                times.append(1000 * (perf_counter() - t))
                return out

            return wrapped

        def tap_batch(batch):
            states.extend(map(len, batch.states))
            counts[0] += len(batch.states)
            counts[1] += 1
            return original_branch(batch)

        def body(i, turn):
            return {
                "options": {"long_context": True},
                "state": (
                    ("merge two sorted lists of integers " * words)
                    + f"This is separate case number {i}."
                ),
                "questions": {
                    f"q{n}": {
                        "type": "noul",
                        "instructions": f"Is topic {n + turn * 5} related to this case?",
                    }
                    for n in range(5)
                },
            }

        def request(i, turn):
            t = perf_counter()
            code, value = asyncio.run(runtime.call("decisions", body(i, turn)))
            ms = (perf_counter() - t) * 1000
            assert code == 200 and len(value["answers"]) == 5, (code, value)
            assert all(
                a["type"] == "noul" and "error" not in a
                for a in value["answers"].values()
            ), value["answers"]
            return ms, [a["noul"] for a in value["answers"].values()]

        # Warm both question shapes while using a separate state from all timed requests.
        request(-1, 0)
        request(-1, 1)
        before = eng.receipt().get("state_cache")
        if eng.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(eng.device)
        # Time end-to-end separately from the synchronized phase samples.
        original_branch = eng.branch
        with patch.object(eng, "branch", tap_batch):
            for i in range(pairs):
                first, output1 = request(i, 0)
                second, output2 = request(i, 1)
                serves.append((first, second))
                outcomes.extend(output1 + output2)
        after = eng.receipt().get("state_cache")
        peak = (
            torch.cuda.max_memory_allocated(eng.device)
            if eng.device.type == "cuda"
            else None
        )
        if cache_bytes:
            with patch.object(
                branch_cache,
                "encode_state",
                measure(branch_cache.encode_state, encode_samples),
            ), patch.object(
                branch_cache,
                "answer_blocks",
                measure(branch_cache.answer_blocks, question_samples),
            ):
                for i in range(pairs, pairs + min(3, pairs)):
                    request(i, 0)
                    request(i, 1)
        return {
            "state_tokens": [min(states), max(states)],
            "first_ms": median(a for a, _ in serves),
            "second_ms": median(b for _, b in serves),
            "encode_count": after["misses"] - before["misses"] if after else counts[0],
            "branch_calls": counts[1],
            "hits": after["hits"] - before["hits"] if after else 0,
            "stored_bytes": after["bytes"] if after else 0,
            "device_peak_allocated_bytes": peak,
            "encode_ms": median(encode_samples) if encode_samples else None,
            "question_block_ms": median(question_samples) if question_samples else None,
        }, outcomes
    finally:
        runtime.stop()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package")
    ap.add_argument("--revision")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--cache-mib", default=256, type=int)
    ap.add_argument("--pairs", default=9, type=int)
    ap.add_argument("--repeat-words", default=160, type=int)
    ap.add_argument("--cache-first", action="store_true")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.revision and not args.package:
        ap.error("--revision requires --package")
    if args.cache_mib <= 0 or args.pairs <= 0 or args.repeat_words <= 0:
        ap.error("cache-mib, pairs and repeat-words must be positive")
    with TemporaryDirectory() as tmp:
        package = args.package or str(
            write_fixture(Path(tmp) / "tiny-turbo", "turbo", seed=31)
        )
        cache_bytes = args.cache_mib << 20
        order = (cache_bytes, 0) if args.cache_first else (0, cache_bytes)
        result_by_budget = {
            budget: run_trial(
                package,
                args.revision,
                args.device,
                args.dtype,
                budget,
                args.pairs,
                args.repeat_words,
            )
            for budget in order
        }
        disabled, comparison = result_by_budget[0]
        enabled, actual = result_by_budget[cache_bytes]
        assert disabled["encode_count"] == 2 * args.pairs, disabled
        assert enabled["encode_count"] == args.pairs, enabled
        assert enabled["hits"] == args.pairs, enabled
        gap = max(abs(a - b) for a, b in zip(comparison, actual, strict=True))
        result = {
            "package": args.package or "tiny turbo fixture (seed 31)",
            "revision": args.revision,
            "device": args.device,
            "dtype": args.dtype,
            "torch": torch.__version__,
            "pairs": args.pairs,
            "cache_first": args.cache_first,
            "cache_budget_bytes": cache_bytes,
            "off": disabled,
            "on": enabled,
            "max_answer_probability_gap": gap,
        }
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
