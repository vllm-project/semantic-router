# Native CANN ACLNN and exact block-FP32 GDN kernels on Ascend 910B2 (`ascend910b`)

Issue: #9466 (accepted, Router Models & Inference Runtime). Stacked on #9555
(`npu-fla-chunk-ascend910b2.md`).

## What was measured

The `chunk_gated_delta_rule` slot of the Qwen3.5 / Vela3-D3 backbone on Ascend
910B2 (`Ascend910B2`, 64 GB HBM per card, Linux aarch64, CANN 9.1.0, torch
2.10.0, torch_npu 2.10.0.post7), compared head-to-head on the same card against
both the reference implementation (`chunk_gated_delta_rule_ref`) and the
910B1-aligned `fla-npu 26.9.1 a2` baseline from #9555.

Two complementary slot implementations are registered for the `ascend910b` CANN
binary target (recorded for `Ascend910B1` and `Ascend910B2`, measured here on
`Ascend910B2`), with no external operator wheel dependency:

1. **`torch-npu-block-fp32` (`chunk_gated_delta_rule_exact`, `exact=True`)**:
   replaces `torch.linalg.solve_triangular` on 64×64 unit lower-triangular
   blocks `(I + L)` with a 5-step block-recursive doubling inverse
   (`2 → 4 → 8 → 16 → 32 → 64`), keeping all intra/inter-chunk math in FP32.
   Every intermediate is a principal subblock of `(I + L)^{-1}`, avoiding the
   FP32 overflow seen with Euler-product powers on real weights (`max_rel_err =
   4.11e-7` on ill-conditioned 64×64 systems).
2. **`torch-npu-aclnn` (`chunk_gated_delta_rule`, `exact=False`)**: wraps stock
   CANN 9.1.0 `torch_npu.npu_chunk_gated_delta_rule` (packed 3D `[total, H, D]`
   BF16 inputs, FP32 Q/K L2 norm, FP32 `g`, `int32` `actual_seq_lengths`, and
   transposed `[num_seqs, H, V, K]` BF16 state), supporting packed varlen
   `cu_seqlens` natively.

### Operator-level measurements (same 910B2 card, full wrapper overhead)

Served GDN shapes (`v_heads=32`, `k_heads=16`, `head_k=head_v=128`, `chunk=64`,
BF16, `use_qk_l2norm_in_kernel=True`, 5 warmup + 30 timed iterations, median):

| Shape (`B`, `T`) | Reference | Block-FP32 (`exact=True`) | `fla-npu 26.9.1` (#9555) | Native ACLNN (`exact=False`) | ACLNN vs `fla-npu` | Max \|Δ\| vs ref (block / fla / aclnn) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `B=1, T=256` | `29.654 ms` | `3.649 ms` (`8.1×`) | `0.908 ms` | **`0.810 ms`** | **`1.12×`** (`+11%`) | `6.1e-5` / `3.7e-4` / `3.7e-4` |
| `B=1, T=512` | `57.050 ms` | `4.458 ms` (`12.8×`) | `0.976 ms` | **`0.888 ms`** | **`1.10×`** (`+9%`) | `6.1e-5` / `3.7e-4` / `3.7e-4` |
| `B=1, T=1343` | `147.274 ms` | `8.389 ms` (`17.6×`) | `1.326 ms` | **`1.296 ms`** | **`1.02×`** (`+2%`) | `6.1e-5` / `3.7e-4` / `3.7e-4` |
| `B=4, T=384` | `167.192 ms` | `4.018 ms` (`41.6×`) | **`1.305 ms`** | `1.538 ms` | `0.85×` (`-15%`) | `6.1e-5` / `3.7e-4` / `3.7e-4` |
| `B=8, T=512` | `405.919 ms` | `6.560 ms` (`61.9×`) | **`2.239 ms`** | `3.026 ms` | `0.74×` (`-26%`) | `6.1e-5` / `4.9e-4` / `4.9e-4` |

At `B=1`, stock CANN ACLNN is `2%–12%` faster than `fla-npu 26.9.1`; at `B=4/8`,
the wrapper's per-call 32-head FP32 `l2norm` and zero initial-state allocation
currently make it `15%–26%` slower than `fla-npu` (a follow-up optimization
target). For exact callers (`exact=True`), `torch-npu-block-fp32` is
`8.1×–61.9×` faster than `chunk_gated_delta_rule_ref` with `6.1e-5` max diff.

## Serving impact (head-to-head against #9555 on the same 910B2 card)

Served `vllm-sr/vela3-mini` (`bbc0206e`) over `vllm-sr/d3-mini` (`566da0ea`) on
1× Ascend 910B2 (`npu:0`, `--result-cache-entries 0`), 5 warmup + 60 sequential
`POST /v1/decisions` requests (`vela3_d3_parity:seed0:60_requests`, 416
sub-questions: 298 decision + 118 span, 152,402 input tokens):

| Metric | Reference (`main`) | `fla-npu 26.9.1` (#9555) | Native ACLNN + `generate` guard (this PR) | Delta vs #9555 |
| --- | ---: | ---: | ---: | ---: |
| `e2e_seq_p50_ms` | `4,973.97 ms` | `961.59 ms` | **`941.24 ms`** | **`-2.1%`** (`5.28×` vs ref) |
| `e2e_seq_p95_ms` | `39,776.8 ms` | `2,078.0 ms` | **`2,069.3 ms`** | **`-0.4%`** |
| `e2e_seq_mean_ms` | `9,277.1 ms` | `1,104.5 ms` | **`1,039.7 ms`** | **`-5.9%`** |
| Total wall time (60 reqs) | `556.6 s` | `66.3 s` | **`62.4 s`** | **`-5.9%`** |
| Calibrated `max_num_batched_tokens` | `256` | `4,096` | **`4,096`** | Parity |
| Forward count / `batch_rows <= 1` | `423` / `402` | `157` / `76` | **`157` / `76`** | Parity |
| Answer agreement (416 questions) | `416/416` (`100.0%`) | `415/416` (`99.76%`, 1 flip) | **`416/416` (`100.0%`, 0 flips)** | Zero flips |
| Max \|Δp\| (`<= 0.02` gate) | `0.0` | `0.0396` (`3` over tol) | **`0.0171` (`0` over tol)** | Within `0.02` |
| External operator wheel required | No | Yes (`fla-npu` a2 wheel) | **No (stock CANN 9.1.0)** | Zero ext deps |

## Numerics

- Pinning one-time cached `LabelDefiner` greedy `generate()` to exact
  `torch-reference` GDN eliminates the open-label span prompt drift (`0.0396 ->
  0.0171`, `0/416` flips) without forcing `SpanReader` off `torch-npu-aclnn`.
- Exact-only ablation on the same card confirmed `torch-npu-block-fp32` speeds
  up exact `SpanReader` forwards from `1,999.5 ms` p50 (`197.3 s` wall) to
  `1,076.6 ms` p50 (`76.7 s` wall) — **`1.86×` p50 / `2.57×` wall** for exact
  callers (`--exact-kernels` and BF16 `decision3`).
- `input_token_mismatches = 0`; `GET /health == ready`.
- Quantized `decision3` packages were not measured in this round.

## Registration and precedence

- Registers `torch-npu-block-fp32` (`exact=True`) and `torch-npu-aclnn`
  (`exact=False`, gated by `available()` + load-time `self_test`) on
  `ascend910b` before `npu_fla`:
  - Default (no `FLA_NPU_APPROXIMATE`): exact callers use
    `torch-npu-block-fp32`; consented approximate families (`vela3_d3`) use
    `torch-npu-aclnn` on CANN 9.1.0+ builds that ship
    `torch_npu.npu_chunk_gated_delta_rule` (older CANN builds keep
    `torch-npu-block-fp32` via `available()`).
  - With explicit `FLA_NPU_APPROXIMATE=1` + `fla_npu` installed: `npu_fla`
    registers afterwards and takes precedence for approximate callers, keeping
    #9555's opt-in path intact.
