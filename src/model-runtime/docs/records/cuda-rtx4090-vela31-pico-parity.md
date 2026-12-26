# vela3_pico family parity on NVIDIA GeForce RTX 4090

The `vela3_pico` family answers `/v1/decisions` on one NVIDIA GeForce RTX 4090
(`rtx_4090`, `sm_89`, 24 GB VRAM) the way each Vela 3.1 pico package's own
runtime (`vela3_encoder.Vela3Encoder.system_one`) does on the same GPU, on the
three panels of the CPU record [`vela31-pico-parity.md`](vela31-pico-parity.md)
and the NVIDIA H200 record
[`cuda-vela31-pico-parity.md`](cuda-vela31-pico-parity.md). Every Choice,
Noul, and Set decision matches within the GPU tolerance of 0.02 with zero
errors, NaNs, or OOMs; the eleven span sets that differ are the same
separator-edge trimming cases from
[#6559](https://github.com/vllm-project/semantic-router/pull/6559) documented
on the H200.

- **Date:** 2026-12-24.
- **Hardware:** one NVIDIA GeForce RTX 4090 (`rtx_4090`, `sm_89`, 24,564 MiB
  VRAM), driver 610.57.04 (CUDA 13.3).
- **Head:** `a537accd0c527aef1139cbfe49b985669dc9c3d8`.
- **Stack:** isolated Python 3.12.16 venvs inside a `vastai/pytorch` base
  container (not the published Router CUDA image), pinned to
  `Dockerfile.extproc`'s CUDA dependencies: PyTorch `2.10.0+cu128`, Triton
  `3.6.0`, `fla-core` `0.5.2`, `tokenizers` `0.23.2`, `safetensors` `0.8.0`,
  `numpy` `2.5.3`. The package reference side ran in a separate venv with
  Transformers `5.17.0` and Accelerate `1.16.0` (the runtime venv has no
  `transformers` installed).
- **Packages:**
  - `vllm-sr/vela3.1-pico-150m` at `dad77ad7a83c884b3e608a58c13cf25beba00803`
  - `vllm-sr/vela3.1-pico-380m` at `a79cbf66ee09245ef8f40f66afa9bcbd57ccf5a5`
- **Tool:** `tools/vela3_pico_parity.py --device cuda:0` on `--generate 64
  --seed 2`, `--long --generate 12 --seed 1`, and `--requests
  docs/records/vela3-parity-profile.jsonl` (GPU bar 0.02: the package computes
  decisions under BF16 autocast on a GPU while the family computes in FP32).

All six parity runs completed with 0 package errors and 0 non-span decision
differences.

## Parity results

| Model | Run | Requests (questions) | One pass / question by question | Requests passing | max \|dp\| | Span sets identical |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `vela3.1-pico-150m` | generated (seed 2) | 64 (320) | 24 / 40 | 61 | 0.0087 | 86 / 89 |
| `vela3.1-pico-150m` | 8K boundary (seed 1) | 12 (48) | 1 / 11 | 10 | 0.0008 | 22 / 24 |
| `vela3.1-pico-150m` | Router profile | 5 (20) | 5 / 0 | 5 | 0.0000 | 10 / 10 |
| `vela3.1-pico-380m` | generated (seed 2) | 64 (320) | 24 / 40 | 64 | 0.0106 | 89 / 89 |
| `vela3.1-pico-380m` | 8K boundary (seed 1) | 12 (48) | 1 / 11 | 7 | 0.0019 | 18 / 24 |
| `vela3.1-pico-380m` | Router profile | 5 (20) | 5 / 0 | 5 | 0.0000 | 10 / 10 |

Every Choice, Noul, and Set decision, input-token count, and one-pass routing
decision matches on both sides. The eleven differing span sets (five on
`vela3.1-pico-150m`: `p2-0015`, `p2-0037`, `p2-0063`, `w1-0000`, `w1-0002`; six
on `vela3.1-pico-380m`: `w1-0000`, `w1-0002`, `w1-0003`, `w1-0010`, `w1-0011`)
match the H200 record count for count and come from the runtime's intentional
separator-edge trimming since
[#6559](https://github.com/vllm-project/semantic-router/pull/6559).

## Golden answers and live serving

`cuda:sm_89` golden answers were recorded in
`vllm_srun/registry/golden_answers_vela3_pico.json` using
`tools/golden_answers.py --family vela3_pico --device cuda:0`. Before
recording, both models matched every recorded CPU, H200 (`cuda:sm_90`), and
MI300X (`rocm:gfx942`) answer within 1e-6. A fresh `vllm-srun serve <model>
--device cuda:0` process for each model reported `golden.status: matched` and
`golden.reference: cuda:sm_89` at `/v1/models` and answered `/v1/decisions`
with HTTP 200 and no errors.

| Model | Revision | CPU | CUDA `sm_90` | ROCm `gfx942` | `cuda:sm_89` reload | Max \|dp\| vs CPU / `sm_90` | Ready VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `vela3.1-pico-150m` | `dad77ad7` | 41/41 | 41/41 | 41/41 | 41/41 | 0.000000 / 0.000001 | 1,122 MiB |
| `vela3.1-pico-380m` | `a79cbf66` | 41/41 | 41/41 | 41/41 | 41/41 | 0.000000 / 0.000000 | 2,022 MiB |

## Scope

This record covers one NVIDIA GeForce RTX 4090 (24 GB VRAM, `sm_89`) only and
makes no claim for other NVIDIA architectures or memory sizes.

## Reproduce

From `src/model-runtime`:

```bash
python3 tools/golden_answers.py --family vela3_pico --device cuda:0 \
  --record vllm_srun/registry/golden_answers_vela3_pico.json
vllm-srun serve vllm-sr/vela3.1-pico-150m --device cuda:0 --host 127.0.0.1 --port 8100
vllm-srun serve vllm-sr/vela3.1-pico-380m --device cuda:0 --host 127.0.0.1 --port 8100
python3 tools/vela3_pico_parity.py --package PACKAGE_DIR --device cuda:0 \
  --generate 64 --seed 2 --output OUT.json
python3 tools/vela3_pico_parity.py --package PACKAGE_DIR --device cuda:0 \
  --long --generate 12 --seed 1 --output OUT.json
python3 tools/vela3_pico_parity.py --package PACKAGE_DIR --device cuda:0 \
  --requests docs/records/vela3-parity-profile.jsonl --output OUT.json
```
