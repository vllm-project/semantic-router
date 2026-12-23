# Record: fused vector slots and layout-free gated-delta path on Ascend 910_9362

Status: **measured on Ascend 910_9362 (199), CANN 9.1.0, torch_npu 2.10.0.post4** —
`d3-mini-causal` (state-once layout), one question, serial, BF16, with
`NPU_FUSED_APPROXIMATE=1` + `FLA_NPU_APPROXIMATE=1` and the family's
`DtypePolicy.approximate_kernels` consent.

## What changed

- **P0 — fold RMSNorm gamma and fuse residual add.** `accel/npu_fused.py` gains
  two wrappers: `rms_norm_weighted(x, gamma, eps)` calls
  `torch_npu.npu_rms_norm(x, gamma, eps)` with the module's weight folded in
  (`ZeroCenteredRMSNorm` uses `1 + weight`, `RMSNorm`/`GatedRMSNorm` use
  `weight`), and `add_rms_norm(residual, x, gamma, eps)` calls
  `torch_npu.npu_add_rms_norm_cast` and returns `(residual + x, normed)`. The
  norm modules bind `normalize_weighted` / `add_normalize`; `ZeroCenteredRMSNorm.add`
  runs the fused add-norm and `Qwen3_5Layer`'s post-attention norm uses it.
  Both slots register approximate on `ascend910_93` behind the opt-in and
  consent; off the NPU, on other dtypes, or on a row width off the 16-element
  alignment the reference path runs.
- **P1 — run the gated MLP through the fused SwiGLU op.** `accel/npu_fused.py::swiglu`
  wraps `torch_npu.npu_swiglu(x, dim=-1)` (`swish(A) * B`, halves split along
  the last dim). At load `fuse_swiglu` packs `gate_proj`/`up_proj` into one
  `gate_up_proj` (`[gate; up]`, same parameter count: the originals are
  dropped) for plain BF16/FP16 `nn.Linear` pairs without bias or adapters;
  `GatedMLP.forward` calls the bound slot and falls back to the eager
  `silu(gate) * up` path when the slot is unbound or returns `None`.
- **P2 — gate GatedRMSNorm through the fused SwiGLU op.** `GatedRMSNorm.forward`
  packs `[gate, normalized]` along the last dim and calls the bound `swiglu`
  slot (`swish(gate) * normalized`); otherwise it keeps the FP32 silu path.
- **P3a — pass grouped gated-delta heads unexpanded to fla-npu.** The fla-npu
  composite Ascend C op takes fewer key heads than value heads directly (GVA);
  passing the served 16-key/32-value-head q/k unexpanded is bit-identical to
  repeating them. `accel/kernels.py::gated_delta_heads(rule, q, k, v)` expands
  q/k only when the bound rule does not mark `grouped_heads`; `npu_fla.chunk_gated_delta_rule`
  marks itself and expands inside its non-bf16 reference fallback. All model
  call sites (qwen3_5, branch, tree, packed, forest, fast) use the helper;
  the branch path skips its pre-call `.contiguous()` copies for grouped
  kernels so the wrapper's transpose+copy is one pass. `_probe` runs the
  grouped 16/32 shape, and `_load_wrapper` treats an installed `fla_npu`
  whose CANN libraries fail to load as unavailable (the examples path or
  `None` answers instead).
- **P3b — run the branch convolution through the fla-npu NLC op.**
  `accel/npu_fla.py::causal_conv1d` adapts the `causal_conv1d` slot to
  `fla_npu.ops.ascendc.causal_conv1d_fn`: the projection's `[B, C, T]` input
  is a transposed view of a contiguous `[B, T, C]` tensor, so the op reads it
  directly (no copy), takes weight `[width, C]` (the slot's `[C, width]`
  transposed) and returns its `[B, T, C]` output as a `[B, C, T]` view, so
  callers' transpose back is a contiguous `[B, T, C]` result and joins need
  no copy. It registers approximate on the same fla gate (measured SoC,
  opt-in, self-test) and falls back to `causal_conv1d_ref` off the NPU, for
  other dtypes/activations, or when the input is not an NLC view.
- **P3c — skip the long-run convolution split for the NLC kernel.**
  `Branches.convolved` used to split a state run in `(16384, 32768]` rows into
  two 16k chunks for the vendor `F.conv1d` slow tiling, joining them in
  `[1, C, T]`. The NLC conv has no slow tiling and returns a transposed view,
  so the split's joins became strided copies at 32k; `npu_fla.causal_conv1d`
  marks `channels_last=True`, `_convolve_run` keeps such runs whole, and
  `branch_gated_delta` propagates the attribute to the convolution it passes.

## Why: measurements

### Op-level A/B (BF16, same shapes, same slot contracts)

| stage | case | reference / old | new | max abs diff | mean diff | bf16 equal |
|---|---|---:|---:|---:|---:|---:|
| P0 | `npu_rms_norm` with folded gamma | old chain | fused op | 0.03125 | 0.00145 | — |
| P0 | `npu_add_rms_norm_cast` | add + norm chain | fused op | 0.0625 | 0.00186 | — |
| P1 | `npu_swiglu` 16,367 x 9,216 | 1.410 ms | **0.860 ms** | 0.0625 | 0.000476 | 72.5% |
| P1 | merged `gate_up` GEMM vs two GEMMs | 6.710 ms | 6.915 ms | **0.0** | 0.0 | 100% |
| P2 | GatedNorm 523,744 x 128 | 2.076 ms | **1.139 ms** | **0.0** | 0.0 | 100% |
| P3a | GVA T=4,096 | 2.413 ms | **2.130 ms** | **0.0** | 0.0 | 100% |
| P3a | GVA T=16,384 | 9.382 ms | **7.780 ms** | **0.0** | 0.0 | 100% |
| P3b | NLC conv T=16,326, no activation | 4.138 ms | **0.823 ms** | **0.0** | 0.0 | 100% |
| P3b | NLC conv T=16,326, silu | 4.664 ms | **1.127 ms** | 0.03125 | 0.000273 | 75.1% |
| P3b | NLC conv T=41, silu | 0.404 ms | **0.082 ms** | 0.015625 | 0.000266 | 75.0% |

The P1 merged GEMM is not faster by itself (6.915 vs 6.710 ms), but packing
the weights removes the `cat` the fused SwiGLU would otherwise need (cat +
`npu_swiglu` was 1.797 ms vs 1.410 ms eager); the P1 end-to-end gain comes
from removing the eager silu/mul passes. P2's probe shape had both the old
and new paths bit-equal to the FP32 reference; in the model the old path
also had a separate FP32 silu pass. P3a's 16,384-row `repeat_interleave` alone
was 0.568 ms; the saving is the repeat, the halved normalize/transpose copies
and the kernel reading half the q/k. P3b's silu diff is the op's rounding at
the BF16 floor.

### End-to-end (HTTP P50, same card, `run_sr.sh`, 5 reps each at 16k/32k/64k)

| tokens | fused (pre-P0) | P0 | P1 | P2 | P3a | P3b | P3c | vs vLLM-Ascend |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,367 | 1.2503 s | 1.2139 | 1.1997 | 1.1747 | 1.1337 | 1.0414 | **1.0375 s** | 1.033x |
| 32,751 | 2.7540 s | 2.6753 | 2.6290 | 2.5976 | 2.5211 | 2.4182 | **2.2951 s** | 1.026x |
| 65,522 | 6.4267 s | 6.2659 | 6.2450 | 6.1516 | 6.0119 | 5.6440 | **5.6486 s** | 1.027x |

Cumulative P0 -> P3c: −213 ms (−17.0%) / −459 ms (−16.7%) / −778 ms (−12.1%).
vLLM-Ascend baseline (`ascend/results.json`, same card and requests, measured
12/21, 20/10/10 reps): 1.0048 / 2.2367 / 5.4992 s; the P3c gaps are +32.7 /
+58.4 / +149.4 ms. The comparison was not an alternating SR/Ascend round;
earlier alternating tests showed same-arm drift <= 0.4–0.7%.

### Profile deltas (16k in-process profile)

- P2 -> P3a: `RepeatInterleaveV2` 12.2 -> 0 ms, `Transpose` 73.3 -> 53.2,
  `RealDiv` 22.3 -> 9.4, `LpNormV2` 9.7 -> 5.5, `Slice` 29.6 -> 17.6.
- P3a -> P3b: `Transpose` 53.2 -> 5.1, `Slice` 17.6 -> 6.6, `TransData`
  34.8 -> 0, `Conv2D` 12.5 -> 0; `CausalConv1d` 48 calls = 25.15 ms;
  in-process e2e 1.1453 -> 1.0337 s.
- P3b at 32k: the old two-chunk split made `Transpose` 105.2 ms and
  `ConcatD` 81.7 ms (24 x 46.38 + 26.63 + 23.65 ms transposes and
  22.43 + 20.51 ms concats); P3c removes the split and brings the 32k HTTP
  P50 from 2.4182 to 2.2951 s.

## Numerics

- Op-level diffs are in the table above (all at BF16 rounding floor or
  bit-identical).
- Three-request option probabilities against the pre-P0 fused runtime at
  16k/32k/64k (max |dp|, choices all `keep`):

  | stage | 16k | 32k | 64k |
  |---|---:|---:|---:|
  | P0 | 0.001736 | 0.000082 | 0.001318 |
  | P1 | 0.000090 | 0.000295 | 0.000204 |
  | P2 | 0.000090 | 0.000295 | 0.000204 |
  | P3a | 0.000090 | 0.000295 | 0.000204 |
  | P3b | 0.002081 | 0.001207 | 0.002286 |
  | P3c | 0.002081 | 0.001207 | 0.002286 |

- 60-request label-diff corpus (`d3-mini`, `ld-p3c/`), exact reference arm vs
  the P3c approximate arm: **0 flips** on 480 choice leaves, 60 noul leaves
  and 60 score leaves, agreement 1.0; max abs diff 0.018024 / 0.01014 /
  0.013076 in round 1 and 0.018024 / 0.005471 / 0.013076 in round 2
  (round 1 vs round 2: 0 flips, max diff 0.006064 / 0.006196 / 0.007819).
  The exact arm is bit-identical (max diff 0.0) to the earlier `exact2.json`
  capture, so the exact path is unchanged. All diffs are under the NPU
  readiness gate's 0.02.

## Gating

Every approximate slot stays off by default: `rms_norm_weighted`,
`add_rms_norm` and `swiglu` register only on `ascend910_93` behind
`NPU_FUSED_APPROXIMATE=1`; `chunk_gated_delta_rule` (and its GVA path) and
`causal_conv1d` register only on the measured SoC behind
`FLA_NPU_APPROXIMATE=1` and their self-tests; all require the family's
`DtypePolicy.approximate_kernels` consent (`KernelSet.select`). Without them
the reference kernels and the repeated q/k run unchanged.

## Tests

`tests/test_npu_fused.py`, `tests/test_rms_norm.py`, `tests/test_npu_fla.py`
and `tests/test_state_once.py` add cases for the fused wrappers, module
binding and fallbacks, SwiGLU weight merging, GatedNorm gating, grouped
heads (expanded for ungrouped rules, unexpanded for the fla wrapper, expanded
in the reference fallback), the NLC convolution wrapper's layout/fallbacks
and registration, and the channels-last whole-run path. On CPU in the
vllm-ascend image: `test_npu_fla.py + test_state_once.py +
test_npu_accelerator.py + test_npu_fused.py + test_rms_norm.py +
test_npu_attention.py + test_packed_forwards.py` give **188 passed, 18
skipped**; `black --check` / `ruff check` clean.

## Reproduction

Artifacts on 199 under `/home/j00987262/sr-npu/vector-fusion/`:
`runtime-p0` ... `runtime-p3c` (runtime snapshots), `sr-p0` ... `sr-p3c`
(`results.json` + serve/bench logs), `probe_p0.py`/`probe_p0b.py`/`probe_p1.py`/
`probe_p2.py`/`probe_p3.py`/`probe_p3b.py` + `run_probe_*.sh`,
`probs_p0.json` ... `probs_p3c.json`, `prof-p2.json`/`prof-p3a.json`/
`prof-p3b.json`/`traces-prof-p3b32/`, `ld-p3c/{exact,approx,diff-p3c}.json`
and `run_label_diff_p3c.sh`. The vLLM-Ascend baseline is
`/home/j00987262/sr-npu/bench/framework-comparison/ascend/results.json`.
