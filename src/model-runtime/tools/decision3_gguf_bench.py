import argparse
import asyncio
import json
import os
import resource
import statistics
import subprocess
import sys
import time

from vllm_srun.config import ModelConfig, ServeConfig
from vllm_srun.families.decision3.family import GOLDEN_QUESTIONS, GOLDEN_STATE
from vllm_srun.runtime import Runtime


async def measure(runtime, concurrency):
    async def request(index):
        body = {
            "state": GOLDEN_STATE + " " + str(index),
            "questions": {"domain": GOLDEN_QUESTIONS["domain"]},
        }
        start = time.monotonic()
        status, answer = await runtime.call("decisions", body)
        if status != 200:
            raise RuntimeError(answer)
        return time.monotonic() - start

    if concurrency == 1:
        await request(99)
    start = time.monotonic()
    samples = []
    for i in range(0, 12, concurrency):
        samples.extend(
            await asyncio.gather(*(request(i + j) for j in range(concurrency)))
        )
    elapsed = time.monotonic() - start
    return {
        "p50": statistics.median(samples),
        "p95": max(samples),
        "requests_per_second": len(samples) / elapsed,
    }


async def measure_both(runtime):
    return {n: await measure(runtime, n) for n in (1, 2)}


def main():
    if sys.platform != "darwin":
        raise SystemExit("This benchmark measures macOS memory in MiB.")
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=["native", "llamacpp"])
    parser.add_argument("device", choices=["cpu", "mps"])
    args = parser.parse_args()
    gguf = args.engine == "llamacpp"
    model = ModelConfig(
        model="vllm-sr/d3-nano-GGUF" if gguf else "vllm-sr/d3-nano",
        revision="56a4b83f62b792430b36cfb3a02d47fe328068de" if gguf else None,
        device=args.device,
        engine=args.engine,
        max_num_seqs=4,
        max_num_batched_tokens=1024,
    )
    start = time.monotonic()
    runtime = Runtime(
        ServeConfig(
            models=(model,),
            threads=4,
            media_workers=0,
            result_cache_entries=0,
            offline=True,
            load_attempts=1,
        )
    )
    try:
        runtime.start(background=False)
        startup = time.monotonic() - start
        rss = (
            int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]))
            / 1024
        )
        warm = asyncio.run(measure_both(runtime))
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576
        print(
            json.dumps(
                {
                    "startup_seconds": startup,
                    "loaded_mib": rss,
                    "peak_mib": peak,
                    "warm": warm,
                }
            )
        )
    finally:
        runtime.stop()


if __name__ == "__main__":
    main()
