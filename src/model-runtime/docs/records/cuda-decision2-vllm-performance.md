# Decision 2.0 on the vllm engine: speed against native on NVIDIA H200

`tools/gpu_bench.py` once per engine and model, on one GPU, one run after the
other. Times are p50 in ms (native → vllm); throughput is requests per second.
Machine readable:
[`cuda-decision2-vllm-performance.json`](cuda-decision2-vllm-performance.json).

- **Date, hardware, software, code and prompts:** as in
  [`cuda-decision2-vllm-parity.md`](cuda-decision2-vllm-parity.md).
- **Device / options:** `cuda:0`, both engines at their defaults (native with
  CUDA graphs and fused kernels).
- **One request:** the first 400 prompts, one question each, two untimed
  passes then one timed pass.
- **Questions per request:** the public many-question request
  (`many_questions.py`) at 16, 64 and 128 questions, 20 runs. Native runs it
  with shared context, its Decision 2.0 default; the vllm engine has none. The
  JSON also has native without shared context.
- **Concurrent requests:** the 512 prompts in waves of 1, 16 and 64 requests
  through the scheduler, with the default engine arguments (rows of concurrent
  requests merged), two untimed passes then a timed one.

| Model | One request | 16 questions | 64 questions | 128 questions |
| --- | ---: | ---: | ---: | ---: |
| Kai-0.6B | 6.00 → 6.18 | 38.5 → 39.8 | 98.3 → 146.4 | 187.4 → 281.1 |
| Eos-0.8B | 6.88 → 10.65 | 63.9 → 71.2 | 127.7 → 255.5 | 236.5 → 496.2 |
| Sol-2B | 7.21 → 10.53 | 62.8 → 72.7 | 147.4 → 257.1 | 273.8 → 505.9 |
| Nox-4B | 11.37 → 13.06 | 80.6 → 95.2 | 257.3 → 370.3 | 498.8 → 736.6 |
| Lux-9B | 14.93 → 12.98 | 98.0 → 147.3 | 330.8 → 588.8 | 641.3 → 1196.7 |

| Model | 1 client (req/s) | 16 clients (req/s) | 64 clients (req/s) |
| --- | ---: | ---: | ---: |
| Kai-0.6B | 130.8 → 124.3 | 451.8 → 677.2 | 430.1 → 850.3 |
| Eos-0.8B | 117.8 → 74.3 | 324.9 → 370.3 | 302.4 → 437.9 |
| Sol-2B | 113.0 → 74.7 | 246.9 → 368.0 | 221.0 → 436.8 |
| Nox-4B | 76.1 → 61.1 | 118.6 → 270.5 | 101.2 → 294.7 |
| Lux-9B | 62.7 → 61.3 | 83.1 → 175.2 | 69.4 → 180.2 |

- **Under load the vllm engine answers more.** With 16 and 64 clients of
  one-question requests it serves 1.1 to 2.9 times as many requests per
  second, the most on Nox-4B and Lux-9B (2.1 to 2.9 times).
- **One request at a time, native is faster.** The vllm engine adds 0.2 ms
  on Kai-0.6B and 1.7 to 3.8 ms on Eos, Sol and Nox; only Lux-9B is 1.95 ms
  faster. With one client it serves 2% to 37% fewer requests per second.
- **Many questions in one request, native is faster.** Shared context makes
  native 1.03 to 2.1 times as fast at every size. Without it, the vllm engine
  is faster on every model but Eos-0.8B.

## Reproduce

```bash
python3 tools/gpu_bench.py --package PACKAGE_DIR --prompts mmlu_pro_prompts.jsonl --device cuda:0 \
  --concurrency 1,16,64 [--engine vllm] --output ENGINE.json
```
