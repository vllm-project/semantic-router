# Record: the branched attention on the NPU through the device's SDPA

Status: **measured on Ascend 910_9362 (199), CANN 9.1.0, torch_npu 2.10.0.post4** —
`d3-mini` base, causal state-once layout.

> Follow-up: `_sdpa_attention` now prefers the fused infer-attention op in its
> TND layout when available; see `npu-fused-infer-attention.md`.

## What changed

`engines/native/models/branch.py` gains `_sdpa_attention`: per segment of a branched
forward, `F.scaled_dot_product_attention` on the segment (square state segments mask-free
with `is_causal` and `enable_gqa`; block segments, fewer queries than keys, a small
end-aligned bool mask). `_attend` sends NPU half-precision segments there instead of
`reference_attention`. CUDA keeps its `VARLEN` kernel; CPU and FP32 inputs keep
`reference_attention` unchanged.

## Why

A state-once request branches once its row outgrows `state_once.ROWS_MASK_ELEMENTS`
(`1 << 26`, i.e. > 8192 tokens): the state segment attends within itself and each
question block attends to its state's keys plus its own. `branch_attention._attend` only
used a variable-length kernel on CUDA (`VARLEN` checks `query.is_cuda`), so on the NPU
every branched attention ran `reference_attention`: FP32 eager `q @ k^T` with a
materialized `[H, L, L]` score matrix. For 16,367 tokens that is 4.48 s (the dense single
row is 1.63 s); for 32,751 tokens it asks ~68.7 GB and the request fails as
`413 request_too_large`.

## Measurements

`d3-mini-causal` (`d3-mini-566da0ea` with `attention_mode: causal`, manifest recomputed),
one question, serial, P50, 5 reps, same card, runtime except `branch.py`:

| tokens | before (`reference_attention`) | after (NPU SDPA) | dense single row (for reference) |
|---:|---:|---:|---:|
| 16,367 | 4.4785 s | 1.8538 s | 1.6290 s |
| 32,751 | `413 request_too_large` | 4.1001 s | 4.1852 s |
| 65,522 | — (not run) | 9.9175 s | 12.1865 s |

Op-level, 910_9362 (`_sdpa_attention` vs `reference_attention`, bf16):

| segment | L | SDPA | reference | max abs delta |
|---|---:|---:|---:|---:|
| state, causal (square, GQA 4) | 2,048 | 0.0442 s | 0.0472 s | 0.015625 |
| state, causal (square, GQA 4) | 8,192 | 0.0100 s | 0.4703 s | 0.015625 |
| block, causal (17 queries × keys) | 8,192 | 0.0009 s | 0.0012 s | 0.000488 |
| block, non-causal | 8,192 | 0.0006 s | 0.0012 s | 0.000244 |
| state, causal (timing only) | 16,384 | 0.0297 s | — | — |
| state, causal (timing only) | 32,768 | 0.0986 s | — | — |

## Numerics

The bf16 SDPA rounds as the dense rows already do; `reference_attention` is FP32. At
request level the branched forward's option probabilities against the dense single row:

| tokens | dense P(keep) | branched P(keep) | max abs delta | choice |
|---:|---:|---:|---:|---|
| 16,367 | 0.748504 | 0.747099 | 0.001405 | `keep` both |
| 32,751 | 0.742856 | 0.737733 | 0.005123 | `keep` both |
| 65,522 | 0.762213 | 0.745659 | 0.016554 | `keep` both |

The largest move (0.0166 at 64k) stays under the NPU readiness gate's `GPU_TOLERANCE`
(0.02). `tests/test_state_once.py` (81 tests, including four new ones for `_sdpa_attention`
and the dispatch) passes on CPU.

## Reproduction

Artifacts on 199 under `/home/j00987262/sr-npu/bench/framework-comparison/`:
`test_branch_npu.py` (op-level), `sr-fix/` (branched arm), `probs_dense.json` /
`probs_fix.json` (probabilities), `runtime-fix/` (runtime with the change), `report.md`
(the framework comparison this came from).
