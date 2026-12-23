# Record: fused RMSNorm slot and chunked long branched convolution on Ascend 910_9362

Status: **measured on Ascend 910_9362 (199), CANN 9.1.0, torch_npu 2.10.0.post4** —
`d3-mini-causal` (state-once layout), one question, serial, BF16.

## What changed

- `accel/npu_fused.py::rms_norm`: the `rms_norm` kernel slot calls
  `torch_npu.npu_rms_norm(x, ones, eps)` (the modules multiply their own weight
  afterwards, so the gamma passed is a cached ones vector). It registers as an
  **approximate** kernel only on the measured SoC (`ascend910_93`) behind the
  `NPU_FUSED_APPROXIMATE` opt-in and the family's `DtypePolicy.approximate_kernels`
  consent; off the NPU, on other dtypes, or on a row width off the op's alignment
  the reference runs. A strided view (q's half of the packed query/gate split) is
  made contiguous once instead of falling back.
- `engines/native/models/branch.py::_convolve_run`: a state run longer than
  `CONV_CHUNK_ROWS = 16384` rows is convolved in 16k chunks, each later chunk
  carrying the `window - 1` rows in front of it; chunks join in the
  convolution's `[1, C, T]` layout and transpose back once.

## Why: RMSNorm is a 5-pass chain and the 32k conv hits a slow tiling

Per request the model runs 105 norms (64 pre-norms, 16 q/k norms, 24 GatedNorm,
1 final). The reference chain is `to(fp32)` + `pow` + `mean` + `rsqrt` + `mul` +
`to(bf16)`; at 16k that is `Pows` 35.5 ms + `ReduceMean` 24.1 + `Cast` 72.3 +
`Mul` 93.0 ms of the vector budget. `npu_rms_norm` does it in one kernel.

Single-op probe (bf16, `eps=1e-6`, same slot contract):

| shape | reference chain | fused op | speed-up | max abs diff | mean diff | bf16 equal |
|---|---:|---:|---:|---:|---:|---:|
| 16,367 x 2560 | 1.260 ms | **0.398 ms** | 3.2x | 0.0156 | 0.0011 | 99.995% |
| 32,751 x 2560 | 2.398 | **0.735** | 3.3x | 0.0156 | 0.0011 | 99.993% |
| 65,522 x 2560 | 4.670 | **1.365** | 3.4x | 0.0156 | 0.0011 | 99.996% |
| 16,367 x 128 | 0.168 | **0.099** | 1.7x | 0.0153 | 0.0011 | 100% |

The op rounds once to bf16 where the reference keeps FP32 until the module's
cast, hence the approximate registration behind the opt-in.

The branched convolution runs 24 state runs + 24 block runs per request. State
run Conv2D time is 0.49 ms at 16,326 rows, **6.33 ms at 32,710** and 1.86 ms at
65,481 (the 32k shape is a vendor scalar-bound tiling: `scalar_ratio=0.999`,
`mte2=0.394`). Chunking at 16,384 rows gives bit-identical values (max diff 0.0)
and brings the 32k Conv2D total from **152.5 to 28.7 ms**.

## End-to-end (HTTP P50, same card, final round `fia -> fused`, 10 reps at 16k, 5 above)

| tokens | FIA arm (before) | this change (after) | change | vs vLLM-Ascend |
|---:|---:|---:|---:|---:|
| 16,367 | 1.3541 s | **1.2510 s** | −103 ms (−7.6%), **1.082x** | 1.35x -> **1.25x** |
| 32,751 | 3.0308 s | **2.7558 s** | −275 ms (−9.1%), **1.100x** | 1.35x -> **1.23x** |
| 65,522 | 6.7937 s | **6.5264 s** | −267 ms (−3.9%), **1.041x** | 1.24x -> **1.19x** |

Two earlier rounds (before the q-norm contiguity fix) agree within 0.4%: fia
1.3491 / 3.0305 / 6.7686 and 1.3542 / 3.0364 / 6.7858; fused 1.2633 / 2.7754 /
6.5816 and 1.2624 / 2.7829 / 6.6022.

Profile (`prof-fused4.json`, e2e 1.2691 / 2.7577 / 6.5135 s): `Pows` 105 -> 0,
`ReduceMean` 105 -> 0, `Cast` 441 -> 312, `Mul` 333 -> 228, new `RmsNorm`
29.9 / 60.3 / 119.5 ms; 32k `Conv2D` 152.5 -> 28.7 ms. Kernel count 3518 ->
2969 / 3257 / 3785 (chunking adds concat/slice ops at 64k). Peak HBM unchanged
(11.36 / 14.08 / 19.52 GiB).

## Numerics

Option probabilities against the FIA arm (same request, same flags): choices
unchanged (`keep`), max |dp| = 0.00006 / 0.00059 / 0.00346 at 16k/32k/64k —
below the NPU readiness gate's 0.02. The chunked convolution is bit-identical
to the whole-run call.

## Tests

`tests/test_npu_fused.py` gains cases for the ones gamma/epsilon, gamma cache,
reference fallback off the NPU, guard (device/dtype/row width), strided-view
contiguity, measured-SoC + opt-in gating, and consent selection;
`tests/test_state_once.py` gains the chunked-convolution equivalence case.
`test_npu_fused.py + test_state_once.py` give **101 passed, 1 skipped** on CPU
(vllm-ascend image); `black --check` / `ruff check` clean.

## Reproduction

Artifacts on 199 under `/home/j00987262/sr-npu/bench/framework-comparison/`:
`runtime-fused` (runtime with the change), `prof/prof-fused4.json` +
`traces-prof-fused/`, `probe_fused.py` (op-level), `probs_fused4.json`,
`ab-fused{,2,3}.log` (A/B ladders).
