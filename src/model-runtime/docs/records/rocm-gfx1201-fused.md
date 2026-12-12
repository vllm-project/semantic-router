# Fused kernels on RDNA4 (gfx1201): Windows and Linux ROCm

Issue [#7967](https://github.com/vllm-project/semantic-router/issues/7967):
bit-exactness of the fused element-wise kernels of `triton_gfx942` on an
RX 9070 XT before gfx1201 joins `rocm.FUSED_ARCHS`. `exact=True` means bit for
bit equal to the eager ops of the PyTorch build in use, so the same checks ran
on the Windows and the Linux build of one PyTorch nightly. Machine readable
summary: [`rocm-gfx1201-fused.json`](rocm-gfx1201-fused.json).

- **Date:** 2026-12-04.
- **Device:** one AMD Radeon RX 9070 XT (gfx1201, 16 GB), pinned with
  `HIP_VISIBLE_DEVICES`. Windows driver 32.0.32029.2010.
- **Windows:** Windows 11, Python 3.13, PyTorch
  `2.16.0a0+rocm10.3.0a20261201` (AMD nightly), triton-windows 3.8.0.post29,
  fla-core 0.5.2. causal-conv1d is not installed.
- **Linux:** WSL2 (kernel 6.18.58.1) Ubuntu 24.04.5 on the same GPU through
  ROCm's WSL runtime (librocdxg 1.2.2, `HSA_ENABLE_DXG_DETECTION=1`), Python
  3.12, the Linux wheels of the same nightly from
  `https://nightly.repo.amd.com/rocm/whl-next/`: PyTorch
  `2.16.0a0+rocm10.3.0a20261201` with `amd-torch-device-gfx1201` and
  `amd-torch-device-gfx12-0`, Triton `3.8.0+gita3c5afb7.rocm10.3.0a20261027`,
  fla-core 0.5.2. causal-conv1d is not installed. The nightly pins Triton 3.9,
  on which fla-core 0.5.2 does not import (its autotuner keys name `BT`, which
  Triton 3.9 rejects), so Triton 3.8 replaced it on both systems, as Triton
  3.7.1 does in the release image.
- **Code:** main as of `2f6e7e831` with the change of #7967.

## Results

| Check | Windows | Linux (WSL2) |
| --- | --- | --- |
| `add_rmsnorm` vs the eager norm, rows 1-32, 40, 48, 64, 128, 512, H 1024 and 2560, Qwen3 and Qwen3.5 norms | equal at every count | equal at every count |
| the same with the gfx942 (wave64) reduction order (control) | differs above 8 rows | differs at 2 to 11 counts per case |
| `-m gpu` on the four GPU test files below | 51 passed, 46 skipped | 51 passed, 46 skipped |
| d3-edge golden answers | 5/5 matched (`rocm`) in each arm | 5/5 matched (`rocm`) at every server start |
| d3-edge answers, fused vs FLA only, three requests | equal bit for bit | equal bit for bit |

The GPU tests are `tests/test_gpu_fast_path.py`, `test_gpu_encoder_kernels.py`,
`test_gpu_state_once.py` and `test_gpu_quantized.py`. The skips are the same
on both: the fused gated-delta prep with the default convolution (9, gfx942
only, see below), FP8 matrix units (7), NVFP4 (27), gfx942 only (1), CUDA
only (2).

Linux answers equal Windows answers on the path without FLA; with FLA they
differ within the golden tolerance, as FLA's Triton kernels compile with
another Triton build.

## d3-edge serve

`vllm-srun serve vllm-sr/d3-edge --device rocm:0`, arms in the order main,
FLA, fused, fused, FLA, main. main is the path without FLA and fused kernels
(main's ROCm accelerator does not register them on gfx1201); FLA turns the
fused kernels off with FLA installed. Sequential times are medians of 30
requests averaged over an arm's runs; throughput is 96 requests from 16
clients.

| System | Arm | Short request | ~200 tokens | ~1k tokens | ~1k tokens, 16 clients |
| --- | --- | ---: | ---: | ---: | ---: |
| Windows | main | 8.8 ms | 14.8 ms | 39.3 ms | 26.6 req/s |
| Windows | FLA | 6.7 ms | 9.7 ms | 24.0 ms | 46.1 req/s |
| Windows | FLA + fused | 5.7 ms | 8.6 ms | 19.4 ms | 58.3 req/s |
| Linux (WSL2) | main | 13.0 ms | 20.1 ms | 42.8 ms | 25.8 req/s |
| Linux (WSL2) | FLA | 9.3 ms | 12.6 ms | 27.8 ms | 41.8 req/s |
| Linux (WSL2) | FLA + fused | 7.8 ms | 10.8 ms | 22.2 ms | 55.5 req/s |

WSL2 adds about 2 to 5 ms per request on this GPU. The fused kernels take
11% to 20% off the FLA arm's sequential times on both systems.

## Static regions normalize per region

On Linux, `test_the_segmented_prep_and_the_shared_stages_compute_bit_for_bit`
first failed: `chunk_gated_delta_rule_static.regions` differed from the
per-region calls in 68 of 69 rows (largest difference 0.047 in the final
hidden state). Each path repeated exactly. Stage by stage, the cumulative
gate sum and the intra-chunk solve were equal, and the key's L2 norm was not:
FLA's `l2norm_fwd` autotunes per `NB = cdiv(T, 65536)`, so the call over both
regions (130,048 rows, NB 2) took another configuration than the first
region's own call (39,936 rows, NB 1), and its row sums another order. On
Windows the autotuner happened to pick the same configuration for both.
`regions` now normalizes the query and key per region, as the region's own
call does; the test passes on both systems, and nothing else changes.

## The default convolution's gated-delta prep stays on gfx942

The fused `gdn_prep` reproduces causal-conv1d's ROCm build, which rounds every
product and every sum of the convolution. causal-conv1d 1.7.0 was built on
Linux for gfx1201 with the nightly's ROCm SDK (`rocm-sdk-devel`
10.3.0a20261201, HIP 7.18, AMD clang 24; its `setup.py` needs `-std=c++20`
for PyTorch 2.16):

| causal-conv1d build | Convolution, lengths 1-32 to 257, both layouts | GPU tests with the prep enabled |
| --- | --- | --- |
| default flags | fused multiply-adds (equal to an FMA reference from length 16 on) | 55 passed, 5 failed, 37 skipped |
| `-ffp-contract=off` | every product and sum rounded | 60 passed, 37 skipped |

The 5 failures are the fast-path and graph tests of the Qwen3.5 layers, the
fused prep against the eager convolution. With a build that rounds as the
released image's does, the prep is bit-exact on gfx1201 too, but a
default-flag build fuses, and whether the image's ROCm 7.2.3 compiler would
fuse for gfx1201 is not measured. The prep is therefore registered only on
`rocm.FUSED_GATED_DELTA_ARCHS = ("gfx942",)`. With either build installed,
gfx1201 then runs 51 passed and 46 skipped, the prep's 9 tests among the
skips; Decision 3.0's FP64 convolution variant keeps its own prep.

## Reproduce

```bash
# Linux: WSL2 Ubuntu 24.04 with librocdxg (https://github.com/ROCm/librocdxg)
python3 -m venv venv && . venv/bin/activate
pip install --index-url https://nightly.repo.amd.com/rocm/whl-next/ \
  "torch==2.16.0a0+rocm10.3.0a20261201" "amd-torch-device-gfx1201==2.16.0a0+rocm10.3.0a20261201" \
  "rocm-sdk-device-gfx1201==10.3.0a20261201"
pip install --index-url https://nightly.repo.amd.com/rocm/whl-next/ --no-deps \
  "amd-torch-device-gfx12-0==2.16.0a0+rocm10.3.0a20261201" "triton==3.8.0+gita3c5afb7.rocm10.3.0a20261027"
pip install -e "src/model-runtime[test,reference,multimodal]" && pip install --no-deps fla-core==0.5.2 einops
export HSA_ENABLE_DXG_DETECTION=1 HIP_VISIBLE_DEVICES=0
cd src/model-runtime
python -m pytest -m gpu tests/test_gpu_fast_path.py tests/test_gpu_encoder_kernels.py \
  tests/test_gpu_state_once.py tests/test_gpu_quantized.py
vllm-srun serve vllm-sr/d3-edge --device rocm:0
```
