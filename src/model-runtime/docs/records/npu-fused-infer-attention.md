# Record: branched attention through the fused infer-attention op (TND) on Ascend 910_9362

Status: **measured on Ascend 910_9362 (199), CANN 9.1.0, torch_npu 2.10.0.post4** —
`d3-mini-causal` (state-once layout), one question, serial, BF16.

## What changed

`engines/native/models/branch.py::_sdpa_attention` now asks
`accel/npu_attention.attention` for each segment first: on the NPU (bf16/fp16,
head dim <= 256) on the measured `ascend910_93` soc_version (Ascend910_9362)
with the explicit `VLLM_SRUN_FUSED_ATTN` opt-in it calls
`torch_npu.npu_fused_infer_attention_score` in the packed `[T, H, D]` (TND)
layout — `sparse_mode=3` with the op's compressed 2048x2048 causal mask for a
causal segment, `sparse_mode=0` without a mask for a non-causal one — and keeps
`F.scaled_dot_product_attention` when the device, dtype, opt-in, soc_version,
the model's `KernelSet.allows("sdpa")` permission or op does not qualify.
Inputs and outputs stay `[T, H, D]`, so the transposes around the old SDPA call
are gone. The per-segment loop and the end-aligned causal block contract are
unchanged.

## Why: TND layout is the op's fast path

Measured single-op at the state-segment shape (16Q / 4KV, head_dim 256, bf16,
causal, S = 16326 / 32710 / 65481):

| op / layout | 16k | 32k | 64k | max abs diff vs SDPA |
|---|---:|---:|---:|---:|
| `F.sdpa` (FlashAttentionScore) | 20.08 ms / 108.7 TFLOPS | 94.52 / 92.7 | 412.90 / 85.1 | baseline |
| `npu_fusion_attention` BNSD | 20.02 / 109.1 | 94.38 / 92.9 | 402.15 / 87.3 | 0.0 (S=128) |
| `npu_fused_infer_attention_score` BNSD | 19.91 / 109.7 | 83.43 / 105.1 | 322.30 / 109.0 | 0.0020–0.0039 |
| `npu_fused_infer_attention_score` TND | **13.45 / 162.3** | **59.25 / 147.9** | **252.76 / 139.0** | 0.0020–0.0039 |
| `npu_fused_infer_attention_score_v2` TND | 13.35 / 163.6 | 59.06 / 148.4 | 252.39 / 139.2 | 0.0020–0.0039 |

The same op in BNSD gives no gain; TND is what reaches vLLM-Ascend's
`FusedInferAttentionScore` level (its profile: 106.2 / 459.0 / 1962.9 ms per 8
layers = 164.5 / 152.8 / 143.2 TFLOPS). Block segment (41 x 16326) matches
`reference_attention` at max abs diff 0.0002 and runs 0.348 ms vs 0.758 ms.

## End-to-end (HTTP P50, alternating A/B/A/B, 10 reps at 1k/16k, 5 above)

| tokens | SDPA (conv1 / conv2) | FIA TND (fia1 / fia2) | change | vs vLLM-Ascend |
|---:|---:|---:|---:|---:|
| 1,023 | 0.0945 / 0.0938 s | 0.0936 / 0.0940 s | dense path, unchanged | 1.20× |
| 16,367 | 1.4185 / 1.4094 s | 1.3491 / 1.3481 s | −65 ms (−4.6%), **1.049×** | 1.34× |
| 32,751 | 3.3365 / 3.3436 s | 3.0241 / 3.0288 s | −314 ms (−9.4%), **1.104×** | 1.35× |
| 65,522 | 8.0868 / 8.0837 s | 6.7865 / 6.7896 s | −1.30 s (−16.0%), **1.191×** | 1.24× |

Peak HBM unchanged (30.4 GiB both arms).

## Numerics

Option probabilities at 16k/32k/64k against the SDPA arm (same request, same
server flags): choices unchanged (`keep`), max |dp| = 0.0029 / 0.0008 / 0.0015 —
below the NPU readiness gate's 0.02. Op-level `_sdpa_attention` vs
`reference_attention` maxdiff is identical to the SDPA path's (0.015625 state
causal 2048/8192, 0.000977/0.000488 block causal, 0.000244 block non-causal).

## Tests

`tests/test_npu_attention.py` (faked `torch_npu`: TND kwargs, causal mask,
non-causal, contiguity, measured-SoC and opt-in gating, fallback; short
equal-length causal, short-Q/long-K causal and non-causal TND-vs-SDPA parity)
and `tests/test_state_once.py`'s `test_sdpa_attention_prefers_the_npu_fused_kernel`:
`test_npu_attention.py` + `test_state_once.py` + the parity-tool tests give
**124 passed, 2 skipped** on CPU (vllm-ascend image). On device
`tools/npu_branch_attention_parity.py` gives the reproducible short/asymmetric/
non-causal parity check; `test_branch_fia_npu.py` checks
`_sdpa_attention`/`_attend` against `reference_attention` and times
16k/32k/64k.

## Short / asymmetric / non-causal parity check

`tools/npu_branch_attention_parity.py` uses fixed-seed BF16 inputs at the
record's head shape (16Q / 4KV, D=256) and compares
`npu_attention._fused_infer_attention` against the branch's per-segment SDPA
path. It calls the op wrapper directly so it can run on any NPU that ships the
op; `npu_attention.attention` keeps the measured-SoC + `VLLM_SRUN_FUSED_ATTN`
rollout gate. Run on Ascend 910B2 (CANN 9.1.0, torch 2.10.0+cpu,
torch_npu 2.10.0.post7), a different SoC from the Ascend 910_9362 measurements
above:

| case | Q | K | causal | max abs delta | finite |
|---|---:|---:|---|---:|---|
| `short_equal_causal` | 64 | 64 | yes | 0.00195312 | true |
| `short_q_long_k_causal` | 17 | 4096 | yes | 0.000488281 | true |
| `non_causal` | 17 | 4096 | no | 0.000488281 | true |

All three stay within the record's 0.02 readiness tolerance (`passed: true`).

## Reproduction

Artifacts on 199 under `/home/j00987262/sr-npu/bench/`:
`framework-comparison/runtime-fia` (runtime with the change),
`framework-comparison/alt-fia/{conv1,fia1,conv2,fia2}/` (A/B ladders),
`calib/{probs_conv,probs_fia}.json` (probabilities),
`calib/test_branch_fia_npu.py` (op-level).

The reproducible parity check runs with fixed-seed inputs on the pinned device
stack:

```bash
python tools/npu_branch_attention_parity.py --device npu:0 \
  --output branch-attention-parity.json
```
