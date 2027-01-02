# Quantized state-once (d3-turbo) packages

Measures quantized `d3-turbo` (`attention_mode: prefix_bidir`) packages on the
state-once path (`StateOnceModel`, `EngineModel.branch`), NVFP4 first, against
BF16 `vllm-sr/d3-turbo` on Blackwell.

- **Date:** 2026-12-07.
- **Runtime:** `main` at `59e546987` plus the eager-branch `quantized.project()`
  change of #8361 (rebased onto `00938fb07` with no other runtime diff).
- **Device:** NVIDIA Blackwell GPU (compute capability 10.0, 192 GB HBM),
  PyTorch 2.14.1+cu132, CUDA 13.2, Triton 3.8.0, `fla-core` 0.5.2, default
  engine options (`--dtype auto`, `fused_layers: 64`, `static_branches: True`,
  CUDA graphs). On compute capability 10.0, `nvfp4_product` keeps cuBLAS
  (`torch.nn.functional.scaled_mm`), as FlashInfer's FP4 GEMM is scoped to 12.x.
- **Packages:** public Hugging Face packages BF16 `vllm-sr/d3-turbo`
  (`ada23d21`, `model_sha256` `bd87578b3778`, 52.18 GB on disk) vs NVFP4
  `vllm-sr/d3-turbo-NVFP4` (`e2ba8520`, `model_sha256` `60774b475dca`,
  `nvfp4-pack-quantized`, 400 quantized projections, 80 merged sibling groups —
  16 `q/k/v` + 64 `gate/up`, GDN `in_proj_qkv`/`in_proj_z` kept as separate
  weights sharing FP4 input quantization via `quantized.project()` where their
  `input_global` matches, GDN `in_proj_a`/`in_proj_b` and vision tower in BF16,
  17.21 GB on disk).

## Agreement and accuracy

Evaluated with a standalone single-request Python harness calling
`Runtime.call("decisions", ...)` (`concurrency = 1` per GPU across 4 GPUs, no
cross-request batching) over the test split of
`tasksource/tasksource-jev-typed-decisions` at revision `28c39125`
(`datasets.load_dataset(..., revision="28c39125", split="test")`, 14,829 raw
rows: 11,674 `choice`, 2,069 `noul`, 1,086 `score`). Skipping only the 108 rows
with an empty `state` leaves 14,721 valid requests (11,570 `choice`, 2,065
`noul`, 1,086 `score`; zero refused by either model). By contrast,
`docs/records/decision3-quantized.md` reused the 14,031-row filtered subset
from `decision3-float8.md` (not checked into the repo), which excludes 690
additional rows; both all 14,721 valid rows and the 13,635-row `choice + noul`
subset are shown below. Accuracy is scored on rows with a unique gold winner
(`gold_n`).

| Split | Requests | Changed | Agreement | BF16 accuracy | NVFP4 accuracy | McNemar p | Mean \|Δp\| |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All valid test rows | 14,721 | 577 | 96.08% | 0.8254 | 0.8241 | 0.394 | 0.0316 |
| Choice + Noul | 13,635 | 515 | 96.22% | 0.8320 | 0.8300 | 0.202 | 0.0309 |
| Choice only | 11,570 | 450 | 96.11% | 0.8225 | 0.8216 | 0.609 | 0.0326 |
| Noul only | 2,065 | 65 | 96.85% | 0.8852 | 0.8770 | 0.046 | 0.0214 |
| Score only | 1,086 | 62 | 94.29% | 0.7416 | 0.7491 | 0.312 | 0.0394 |

## Branched vs per-row parity

`tools/state_once_parity.py --floor` on the default 8 requests (170 questions):

| Package | Comparison | Identical | Agreement | Max \|Δp\| | Mean \|Δp\| |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 `d3-turbo` | Branched vs per-row / alone / alone-vs-rows | 170 / 169 / 169 | 100.0% / 99.4% / 99.4% | 0.023 / 0.018 / 0.017 | 0.0036 / 0.0037 / 0.0038 |
| NVFP4 `d3-turbo-NVFP4` | Branched vs per-row / alone / alone-vs-rows | 160 / 159 / 163 | 94.1% / 93.5% / 95.9% | 0.226 / 0.188 / 0.220 | 0.0458 / 0.0447 / 0.0395 |

NVFP4's branched-vs-rows mean shift (0.0458) sits at its own per-row batching
floor (0.0395), because per-projection FP4 activation quantization amplifies
1-ULP differences at E2M1 rounding boundaries equally under batching and
branching.

## Device memory

Each setting measured in its own fresh process on one GPU:

| Package | Weights (`engine.memory_bytes`) | Loaded allocated | Peak (`thread-64q`, 4,924 tok) | Peak (20 longest test rows, up to 22,864 tok) |
| --- | ---: | ---: | ---: | ---: |
| BF16 `d3-turbo` | 52.17 GB | 52.33 GB | 54.19 GB | 57.51 GB |
| NVFP4 `d3-turbo-NVFP4` (merged) | 17.20 GB | 17.62 GB | 20.99 GB | 22.33 GB |
| NVFP4 `d3-turbo-NVFP4` (separate) | 17.20 GB | 17.56 GB | 20.93 GB | 22.27 GB |

## Latency and throughput

`tools/state_once_bench.py --questions 1,4,8,16,64 --concurrency 8` (p50 of 10
timed calls after 3 warm-up; 8 concurrent copies, 2 warm-up + 5 timed rounds).
Both packages ran CUDA branch graphs with zero failures and zero eager
fallbacks (NVFP4: 18 captures, 172 replays; BF16: 29 captures, 253 replays).

| Workload | Tokens | BF16 p50 | NVFP4 p50 | Speedup | BF16 8-conc QPS | NVFP4 8-conc QPS | QPS gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ticket-1q` | 352 | 39.7 ms | 19.7 ms | 2.02× | 58.1 | 180.9 | 3.12× |
| `ticket-4q` | 533 | 57.1 ms | 28.4 ms | 2.01× | 83.3 | 381.5 | 4.58× |
| `ticket-8q` | 770 | 73.9 ms | 35.4 ms | 2.09× | 138.8 | 416.7 | 3.00× |
| `ticket-16q` | 1,243 | 104.9 ms | 49.7 ms | 2.11× | 202.6 | 499.7 | 2.47× |
| `ticket-64q` | 4,160 | 293.8 ms | 150.6 ms | 1.95× | 217.0 | 425.7 | 1.96× |
| `thread-1q` | 1,116 | 87.0 ms | 39.2 ms | 2.22× | 36.3 | 80.9 | 2.23× |
| `thread-4q` | 1,297 | 106.4 ms | 47.5 ms | 2.24× | 78.3 | 217.2 | 2.78× |
| `thread-8q` | 1,534 | 122.5 ms | 56.5 ms | 2.17× | 120.9 | 321.4 | 2.66× |
| `thread-16q` | 2,007 | 154.4 ms | 69.8 ms | 2.21× | 146.4 | 392.0 | 2.68× |
| `thread-64q` | 4,924 | 349.6 ms | 165.9 ms | 2.11× | 220.2 | 415.9 | 1.89× |
| `image-8q` | 2,112 | 254.6 ms | 256.7 ms | 0.99× | 20.9 | 26.4 | 1.27× |

With merged projections disabled (`merge_siblings` returning 0), NVFP4 p50
moves from 19.79 / 34.40 / 145.24 / 54.82 / 150.14 ms to 20.16 / 34.55 /
150.63 / 55.96 / 154.48 ms across `ticket-1q/8q/64q` and `thread-8q/64q`.
