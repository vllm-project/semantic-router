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
- **P4a — run the gated-delta chunk through the direct Ascend C composite op.**
  `accel/npu_fla.py` prefers
  `fla_npu.ops.ascendc.chunk_gated_delta_rule_fwd` when it is available and the
  slot inputs are bf16 / K=128 / V in (128, 256) / GVA repeat 1-4 / matching
  shapes: the q/k L2 normalize runs through `torch_npu.npu_rms_norm` with
  gamma `128**-0.5` and eps `1e-6/128` (the wrapper's four-op torch
  `F.normalize` chain becomes one fused op), the op takes head-major strided
  views with `layout="BNSD"` and `chunk_size=64`, and `use_qk_l2norm_in_kernel`
  is left false because the CANN 9.1.0 workspace check rejects the in-kernel
  l2norm flag with `161002` on this SoC. The direct path is measured on
  `ascend910_93` alone: other measured SoCs (`ascend950dt`, `ascend910b`) keep
  the previous wrapper until their direct-path parity is recorded. `npu.py`
  accepts a direct-op-only install, `_probe` exercises the direct path with the
  l2norm flag the callers request, and any ineligible input or missing op keeps
  the wrapper/reference path. `chunk_size=128` was measured and rejected: it
  moved the 60-request label-diff noul/score leaves by up to 0.063 and flipped
  one score leaf.
- **P5 — tokenize long state prompts in exact parallel chunks.**
  The host gap is almost entirely `tokenize` (Server-Timing: 43.5 / 86.5 /
  169.3 ms at 16k/32k/64k; forward minus profiled ops is only +10 / -4 / -11
  ms, and `run` already syncs, so graph capture has nothing to hide).
  `PromptEncoder._read_runs` splits a long run that is read whole (>2 x 8192
  chars) at a Qwen2 pre-tokenizer boundary -- a `' '` whose previous character
  is not whitespace -- into at most 64 chunks of ~8k chars, encodes the chunks
  in one `tokenizers.encode_batch` (Rust releases the GIL and runs the batch on
  its thread pool), and reassembles the ids/offsets. The split is exact: ids
  and offsets match the whole-text encoding, and the 60-request label-diff has
  zero flips. `state_tokens` sums the layout lengths instead of joining the
  block, and `state_once._plan` drops two redundant list copies.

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
| P4a | L2 normalize via `npu_rms_norm` vs `F.normalize` | old chain | fused op | 0.001953 | 0.0000983 | 74.3% |
| P4a | direct BNSD c64 + rmsnorm vs old wrapper | 8.018 ms | **7.659 ms** | 0.000488 | 0.0000073 | 35.6% |
| P4a | direct BNSD c128 (rejected) | 8.018 ms | 7.507 ms | 0.000488 | 0.0000074 | 35.4% |
| P5 | long-state tokenize (whole vs 8/16/32/64 chunks) | 39.3 / 81.5 / 164 ms | **8.7 / 12.7 / 19.6 ms** | exact ids/offsets | 0 | 100% |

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

P4a (direct GDN composite + fused L2 normalize) was measured in an alternating
same-window A/B against P3c (2 rounds x 5 reps, HTTP P50): P3c mean
1.0383 / 2.3025 / 5.6699 s -> P4a mean **1.0321 / 2.2688 / 5.6249 s**
(−6.2 / −33.7 / −45.0 ms, −0.6% / −1.5% / −0.8%; rounds: −3.1/−9.2,
−27.8/−39.6, −17.1/−72.8 ms). Against vLLM-Ascend the P4a ratios are
**1.027x / 1.014x / 1.023x** (+27.3 / +32.1 / +125.7 ms). A standalone P4a
run (1.0397 / 2.3084 / 5.6842 s) was discarded because of the same-day drift
the alternating round controls.

P5 (parallel chunked state tokenize) was measured in an alternating
same-window A/B against P4a (2 rounds x 5 reps, HTTP P50): P4a mean
1.0301 / 2.2756 / 5.6149 s -> P5 mean **1.0030 / 2.2171 / 5.5330 s**
(−27.1 / −58.5 / −82.0 ms, −2.63% / −2.57% / −1.46%; rounds: −27.5/−26.6,
−55.2/−61.7, −71.5/−92.4 ms). Server-Timing `tokenize` drops 43.5 -> 18.4,
86.5 -> 32.8, 169.3 -> 69.1 ms. Against vLLM-Ascend the P5 ratios are
**0.998x / 0.991x / 1.006x** (1.0030 vs 1.0048, 2.2171 vs 2.2367, 5.5330 vs
5.4992 s): SR is now faster at 16k and 32k and +33.8 ms at 64k.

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
- P4a (16k): ops total 983.5 -> 971.8 ms; the `LpNormV2` + `RealDiv` +
  `ClipByValueV2` + `BroadcastTo` normalize chain (~17.7 ms) becomes 96
  `RmsNorm` calls (7.7 ms) so total `RmsNorm` rises 19.8 -> 27.6 ms; the q/k
  copies move inside `npu_rms_norm` (`aclnnContiguous_AsStrided` 8.55 ms) and
  the v copy inside the composite op
  (`aclnnChunkGatedDeltaRuleFwd_AsStrided` 8.28 ms), so `AsStrided` stays
  21.2 ms and the net saving is the normalize chain (~9-10 ms per 16k state
  pass). 32k ops 2200.5 -> 2182.0 ms; 64k ops 5481.6 -> 5465.9 ms.
- P5 host-gap decomposition (runtime-p4a, `Server-Timing` + in-process):
  parse/tokenize/queue/forward/post/serialize = 0.3/43.5/0.2/982.1/0.1/0.1
  ms at 16k (0.5/86.5/0.3/2178.3/0.1/0.1 at 32k, 1.0/169.3/0.3/5455.3/0.2/0.1
  at 64k). `forward` minus profiled ops is +10.3/-3.7/-10.6 ms; `run` sync is
  0.06-0.13 ms and `answer` 0.03 ms, so there is no launch gap for graph
  capture to hide (and `graph_captures` is 0 on NPU: `_install_fast` is
  CUDA-only). `model.plan` is 44.4/95.6/189.7 ms, of which `read_batch` is
  41.7/83.6/169.1 ms and the raw single-thread tokenizer 39.3/81.5/164 ms;
  `state_tokens` split is 1.1/2.1/3.5 ms and render/header/question <0.1 ms.
  After P5: `plan` 17.3/31.6/58.1 ms, `read_batch` 13.1/22.8/50.8 ms,
  `tokenize` 18.4/32.8/69.1 ms; the remaining 64k cost is the offsets
  tuple construction/extend (~24 ms under cProfile), `_assemble` (~8 ms) and
  the chunk `encode_batch` (~15 ms).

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
  | P4a | 0.000956 | 0.000225 | 0.002243 |
  | P5 | 0.000956 | 0.000225 | 0.002243 |

- 60-request label-diff corpus (`d3-mini`, `ld-p3c/`), exact reference arm vs
  the P3c approximate arm: **0 flips** on 480 choice leaves, 60 noul leaves
  and 60 score leaves, agreement 1.0; max abs diff 0.018024 / 0.01014 /
  0.013076 in round 1 and 0.018024 / 0.005471 / 0.013076 in round 2
  (round 1 vs round 2: 0 flips, max diff 0.006064 / 0.006196 / 0.007819).
  The exact arm is bit-identical (max diff 0.0) to the earlier `exact2.json`
  capture, so the exact path is unchanged. All diffs are under the NPU
  readiness gate's 0.02.
- P4a label-diff (`ld-p3c/p4a.json`, `diff-p4a.json`): **0 flips** in both
  rounds; max abs diff 0.013278 / 0.008395 / 0.01595 (round 1) and
  0.016225 / 0.007877 / 0.01595 (round 2), round 1 vs round 2 0 flips with
  0.005439 / 0.014306 / 0.005797. The rejected `chunk_size=128` variants gave
  max abs diff up to 0.06285 / 0.044824 (noul/score) and one `domain-13`
  difficulty score flip in one round (0.050492), which is why P4a keeps 64.
- P5 label-diff (`ld-p3c/p5.json`, `diff-p5.json`): **0 flips** in both rounds;
  max abs diff 0.012822 / 0.008395 / 0.01595 (round 1) and 0.017577 / 0.008395
  / 0.016455 (round 2). The chunked tokenization's ids and offsets are
  bit-identical to whole-text encoding (unit test and probe on the 16k/32k/64k
  states), so P5's 3-request probabilities are identical to P4a's.

## Gating

Every approximate slot stays off by default: `rms_norm_weighted`,
`add_rms_norm` and `swiglu` register only on `ascend910_93` behind
`NPU_FUSED_APPROXIMATE=1`; `chunk_gated_delta_rule` (and its GVA/direct-op
path) and `causal_conv1d` register only on the measured SoC behind
`FLA_NPU_APPROXIMATE=1` and their self-tests; all require the family's
`DtypePolicy.approximate_kernels` consent (`KernelSet.select`). Without them
the reference kernels and the repeated q/k run unchanged. Approximate kernels
bound to norms and MLPs re-check `KernelSet.allows(slot)` at dispatch, so
`generate()`'s temporary `allow_approximate=False` keeps greedy label text on
the reference path even after load-time binding. Branched attention also passes
`KernelSet.allows("sdpa")` through `common.attention` into its per-segment
dispatch, so exact-only/batch-invariant or unconsenting models keep SDPA even
with the opt-in set. P4a's L2 normalize is part of the direct-op path inside
the `chunk_gated_delta_rule` slot, so it inherits the same fla opt-in/consent
gate and the `ascend910_93` direct-path restriction; installs with only the
wrapper, non-bf16 inputs, other head dims or shapes outside the op's guards
keep the wrapper or reference path.

## Tests

`tests/test_npu_fused.py`, `tests/test_rms_norm.py`, `tests/test_npu_fla.py`
and `tests/test_state_once.py` add cases for the fused wrappers, module
binding and fallbacks, SwiGLU weight merging, GatedNorm gating, grouped
heads (expanded for ungrouped rules, unexpanded for the fla wrapper, expanded
in the reference fallback), the NLC convolution wrapper's layout/fallbacks
and registration, the channels-last whole-run path, the direct chunk op
(loader, fused L2 normalize gamma/eps, head-major views, chunk 64, the
l2norm-flag guard, wrapper fallback on other measured SoCs, and the
ascend910_93 device guard), bound approximate-norm dispatch and `generate()`
fallback, branch attention's `allow_approximate` propagation, and exact
parallel chunked tokenization (ids/offsets, state split, no-space fallback,
over-limit None).
On CPU in the vllm-ascend image: `test_npu_fla.py + test_state_once.py +
test_npu_accelerator.py + test_npu_fused.py + test_rms_norm.py +
test_npu_attention.py + test_packed_forwards.py` give **194 passed, 18
skipped**; `black --check` / `ruff check` clean.

## Reproduction

Artifacts on 199 under `/home/j00987262/sr-npu/vector-fusion/`:
`runtime-p0` ... `runtime-p3c`, `runtime-p4a` and `runtime-p5` (runtime
snapshots), `sr-p0` ... `sr-p3c`, `sr-ab-{p3c,p4a}-{1,2}`,
`sr-ab-{p4a,p5}-p5-{1,2}` (`results.json` + serve/bench logs), `probe_p0.py`/
`probe_p0b.py`/`probe_p1.py`/`probe_p2.py`/`probe_p3.py`/`probe_p3b.py`/
`probe_p4*.py`/`probe_host_inproc.py`/`probe_tokenize*.py`/
`probe_plan_profile.py` + `run_probe_*.sh`, `probs_p0.json` ...
`probs_p3c.json`/`probs_p4a.json`/`probs_p5.json`,
`host-gap-{p4a,p5}.json`, `host-gap-inproc-p5.json`, `prof-p2.json`/
`prof-p3a.json`/`prof-p3b.json`/`prof-p4a.json`/`traces-prof-p3b32/`,
`ld-p3c/{exact,approx,diff-p3c,p4a,diff-p4a,p5,diff-p5}.json` and
`run_label_diff_p3c.sh`. The vLLM-Ascend baseline is
`/home/j00987262/sr-npu/bench/framework-comparison/ascend/results.json`.
