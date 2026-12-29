# The fla-npu Ascend C chunk on Ascend 910B2 (`ascend910b`)

Issue: #9466 (accepted, Router Models & Inference Runtime). Precedents:
`npu-fla-chunk-ascend950dt.md` (the slot's first SoC round and consent verdict),
`npu-fla-chunk-ascend910b1.md` (the a2 wheel on 910B1), and
`npu-fla-chunk-ascend910_93.md` (910B3-class).

## What was measured

The `chunk_gated_delta_rule` slot of the Qwen3.5 / Vela3-D3 backbone on Ascend
910B2 (`Ascend910B2`, 64 GB HBM per card, Linux aarch64, CANN 9.1.0, torch
2.10.0, torch_npu 2.10.0.post7, fla-npu a2 wheel `26.9.1`). Unlike `ascend910_93`,
the stock a2 wheel's `ascend910b` OPP kernels launch directly on `Ascend910B2`
with no directory overlay.

As in `npu-fla-chunk-ascend910_93.md`, because the environment does not ship
`triton-ascend`, the wrapper calls `fla_npu.ops.ascendc.chunk_gated_delta_rule_fwd`
directly with Q/K L2 normalization applied in FP32 torch outside the kernel.

### Operator-level measurements

Served GDN shapes (`v_heads=32`, `k_heads=16`, `head_k=head_v=128`, `chunk=64`,
BF16, `use_qk_l2norm_in_kernel=True`, 5 warmup + 30 timed iterations, median):

| Shape (`B`, `T`) | Reference (`chunk_gated_delta_rule_ref`) | fla-npu Ascend C (`26.9.1`) | Speedup | Max \|fla − ref\| |
| --- | ---: | ---: | ---: | ---: |
| `B=1, T=256` | `29.654 ms` | `0.908 ms` | `32.7×` | `3.66e-4` |
| `B=1, T=512` | `57.050 ms` | `0.976 ms` | `58.5×` | `3.66e-4` |
| `B=1, T=1343` | `147.274 ms` | `1.326 ms` | `111.1×` | `3.66e-4` |
| `B=4, T=384` | `167.192 ms` | `1.305 ms` | `128.1×` | `3.66e-4` |
| `B=8, T=512` | `405.919 ms` | `2.239 ms` | **`181.3×`** | `4.88e-4` |

Every shape's max divergence sits at `3.66e-4–4.88e-4`, well below the
`3.9e-3` (`2^-8`) BF16 GDN rounding floor reported in the earlier rounds.

## Serving impact

Served `vllm-sr/vela3-mini` (`bbc0206e`) over `vllm-sr/d3-mini` (`566da0ea`) on
1× Ascend 910B2 (`npu:0`, `--result-cache-entries 0`), measuring 60 sequential
`POST /v1/decisions` requests after 5 warmup requests
(`vela3_d3_parity:seed0:60_requests`, 416 sub-questions: 298 decision + 118
span, 152,402 input tokens), back-to-back against the reference serve:

| Metric | Reference kernels | fla-npu Ascend C (`FLA_NPU_APPROXIMATE=1`) |
| --- | ---: | ---: |
| `e2e_seq_p50_ms` | `4,973.972 ms` | **`961.589 ms` (`5.17×`, `-80.67%`)** |
| `e2e_seq_p95_ms` | `39,776.8 ms` | **`2,078.0 ms` (`19.1×`)** |
| `e2e_seq_mean_ms` | `9,277.1 ms` | **`1,104.5 ms` (`8.4×`)** |
| Total wall time (60 reqs) | `556.6 s` | **`66.3 s` (`8.4×`)** |
| Calibrated `max_num_batched_tokens` | `256` | **`4,096`** (`0.3 s` cap `5,120`) |
| Calibration probe (2,048 tokens) | `5,186.8 ms` | **`133.6 ms`** |
| Forward count / `batch_rows <= 1` | `423` / `402` | **`157` / `76`** |

## Numerics

Serve-level comparison over all 60 requests / 416 sub-questions against the
reference serve's recorded answers:

- **415/416 agreement (`99.76%`)**: 1 borderline decision flip on request 21
  `domain` (`other` vs `computer science`, `|Δp| = 0.0115`).
- **3 open-label span probability diffs above `0.02`**: `0.0208`, `0.0227`,
  and `0.0396` (on requests with uncached open span labels where greedy
  `LabelDefiner.generate()` also ran on the approximate chunk kernel).
- `input_token_mismatches = 0`; `GET /health == ready`.
- Quantized `decision3` packages were not measured in this round.

## Registration

- `npu_soc.EXACT` records `"Ascend910B2": "ascend910b"`, sharing the CANN
  `ascend910b` binary target already recorded for `Ascend910B1` and present in
  `npu_fla.MEASURED` (unrecorded 910B variants such as `Ascend910B4` continue
  to resolve to `None`).
- Because approximate numerics can flip borderline decisions and drift
  open-label span prompts, the slot keeps all four existing gates: recorded
  SoC, `npu_fla.MEASURED`, family NPU approximate consent, and explicit
  `FLA_NPU_APPROXIMATE=1` opt-in (off by default), plus the load-time
  `self_test`.
