"""Compare cold and repeated text states with the Decision 3.0 state cache.

With no package, use the small state-once test model. Pass the directory or
hub name of the production model with --package to time real weights. Each
request pair has two sequential batches with different questions. Control
how many pairs reuse the first state with --reuse-pairs. The runtime's
answer cache is disabled in both arms.
"""

import argparse
import asyncio
import json
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import torch
from vllm_srun.config import EngineArgs, ModelConfig, ServeConfig
from vllm_srun.runtime import Runtime
from vllm_srun.supervision.readiness import drift
from vllm_srun.testing.decision3 import write_fixture


def request_pairs(pairs: int, reuse_pairs: int) -> list[tuple[int, int]]:
    """Use distinct fixed-width state IDs and spread repeated pairs across the run."""
    states = []
    for i in range(pairs):
        first = 1000 + 2 * i
        repeats = (i + 1) * reuse_pairs // pairs > i * reuse_pairs // pairs
        states.append((first, first if repeats else first + 1))
    return states


def run_trial(
    package, revision, device, dtype, cache_bytes, workload, words, mixed=False
):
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
        miss_samples, question_samples, outcomes = [], [], []
        first_samples, second_samples, new_samples, repeat_samples = [], [], [], []
        sync = (
            (lambda: torch.cuda.synchronize(eng.device))
            if eng.device.type == "cuda"
            else lambda: None
        )
        counts = [0, 0]
        states = []

        def measure(embeds, positions, layout, *args, **kwargs):
            # A miss now encodes the state and answers its questions together.
            times = question_samples if layout.past is not None else miss_samples
            sync()
            t = perf_counter()
            out = forward(embeds, positions, layout, *args, **kwargs)
            sync()
            times.append(1000 * (perf_counter() - t))
            return out

        def tap_batch(batch):
            states.extend(map(len, batch.states))
            counts[0] += len(batch.states)
            counts[1] += 1
            return original_branch(batch)

        def body(i, turn):
            questions = {
                f"q{n}": {
                    "type": "noul",
                    "instructions": f"Is topic {n + turn * 5} related to this case?",
                }
                for n in range(5)
            }
            if mixed:
                questions["q0"] = {
                    "type": "choice",
                    "instructions": (
                        "Choose a domain.",
                        "Pick the subject of the ticket.",
                    )[turn],
                    "criteria": {"code": "Programming", "other": "Other"},
                }
                questions["q1"] = {
                    "type": "score",
                    "instructions": (
                        "Rate the difficulty.",
                        "How much effort does this take?",
                    )[turn],
                    "criteria": ["Low", "Medium", "High"],
                }
            return {
                "options": {"long_context": True},
                "state": (
                    ("merge two sorted lists of integers " * words)
                    + f"This is separate case number {i}."
                ),
                "questions": questions,
            }

        def request(i, turn):
            payload = body(i, turn)
            t = perf_counter()
            code, value = asyncio.run(runtime.call("decisions", payload))
            ms = (perf_counter() - t) * 1000
            assert code == 200 and len(value["answers"]) == 5, (code, value)
            scores = {}
            for name, question in payload["questions"].items():
                a = value["answers"][name]
                assert a["type"] == question["type"] and "error" not in a, a
                scores[name] = a["noul"] if a["type"] == "noul" else a["probabilities"]
            return ms, scores

        # Warm both question shapes while using a separate state from all timed requests.
        request(9000, 0)
        request(9000, 1)
        before_receipt = eng.receipt()
        before = before_receipt.get("state_cache", {})
        if eng.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(eng.device)
        # Time end-to-end separately from the synchronized phase samples.
        original_branch = eng.branch
        with patch.object(eng, "branch", tap_batch):
            for first_state, second_state in workload:
                first, output1 = request(first_state, 0)
                second, output2 = request(second_state, 1)
                first_samples.append(first)
                second_samples.append(second)
                new_samples.append(first)
                if second_state == first_state:
                    repeat_samples.append(second)
                else:
                    new_samples.append(second)
                outcomes.extend((output1, output2))
        after_receipt = eng.receipt()
        after = after_receipt.get("state_cache", {})
        cache_mode = after_receipt.get("state_cache_mode")
        misses = after.get("misses", 0) - before.get("misses", 0)
        graph_before = before_receipt.get("branch_graphs", {})
        graph_after = after_receipt.get("branch_graphs", {})
        peak = (
            torch.cuda.max_memory_allocated(eng.device)
            if eng.device.type == "cuda"
            else None
        )
        reserved = (
            torch.cuda.max_memory_reserved(eng.device)
            if eng.device.type == "cuda"
            else None
        )
        if after and cache_mode != "packed_attention":
            forward = eng.backbone.forward_branches
            with patch.object(eng.backbone, "forward_branches", measure):
                for state in range(9500, 9500 + min(3, len(workload))):
                    request(state, 0)
                    request(state, 1)
        return {
            "state_tokens": [min(states), max(states)],
            "first_ms": median(first_samples),
            "second_ms": median(second_samples),
            "new_state_median_ms": median(new_samples),
            "repeat_state_median_ms": (
                median(repeat_samples) if repeat_samples else None
            ),
            "mean_request_ms": mean(first_samples + second_samples),
            "state_cache_mode": cache_mode,
            "encode_count": (
                misses if after and cache_mode != "packed_attention" else counts[0]
            ),
            "branch_calls": counts[1],
            "branch_graph_replays": graph_after.get("replays", 0)
            - graph_before.get("replays", 0),
            "hits": after.get("hits", 0) - before.get("hits", 0),
            "misses": misses,
            "stored_bytes": after.get("bytes", 0),
            "device_peak_allocated_bytes": peak,
            "device_peak_reserved_bytes": reserved,
            "miss_forward_ms": median(miss_samples) if miss_samples else None,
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
    ap.add_argument(
        "--reuse-pairs",
        type=int,
        help="How many of the pairs repeat the first text (default: all pairs)",
    )
    ap.add_argument("--repeat-words", default=160, type=int)
    ap.add_argument("--cache-first", action="store_true")
    ap.add_argument(
        "--mixed-questions",
        action="store_true",
        help="Mix choice, score and noul blocks",
    )
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.revision and not args.package:
        ap.error("--revision requires --package")
    if args.cache_mib <= 0 or args.pairs <= 0 or args.repeat_words <= 0:
        ap.error("cache-mib, pairs and repeat-words must be positive")
    reuse_pairs = args.pairs if args.reuse_pairs is None else args.reuse_pairs
    if not 0 <= reuse_pairs <= args.pairs <= 4000:
        ap.error("require 0 <= reuse-pairs <= pairs <= 4000")
    workload = request_pairs(args.pairs, reuse_pairs)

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
                workload,
                args.repeat_words,
                args.mixed_questions,
            )
            for budget in order
        }
        disabled, comparison = result_by_budget[0]
        enabled, actual = result_by_budget[cache_bytes]
        gap = drift(comparison, actual)
        assert gap is not None, "Different answer shapes or non-finite scores"
        result = {
            "package": args.package or "tiny turbo fixture (seed 31)",
            "revision": args.revision,
            "device": args.device,
            "dtype": args.dtype,
            "torch": torch.__version__,
            "pairs": args.pairs,
            "reuse_pairs": reuse_pairs,
            "expected_hit_rate": reuse_pairs / (2 * args.pairs),
            "workload": workload,
            "mixed_questions": args.mixed_questions,
            "cache_first": args.cache_first,
            "cache_budget_bytes": cache_bytes,
            "off": disabled,
            "on": enabled,
            "max_answer_probability_gap": gap,
        }
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        assert disabled["encode_count"] == 2 * args.pairs, disabled
        if enabled["state_cache_mode"] != "packed_attention":
            assert enabled["encode_count"] == 2 * args.pairs - reuse_pairs, enabled
            assert enabled["hits"] == reuse_pairs, enabled


if __name__ == "__main__":
    main()
