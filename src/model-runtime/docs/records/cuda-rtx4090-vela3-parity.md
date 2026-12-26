# vela3 family parity on NVIDIA GeForce RTX 4090

The `vela3` family (`vela3-fast`, `vela3.1-fast`, and `vela3-fast-vision`)
answers `/v1/decisions` on one NVIDIA GeForce RTX 4090 (`rtx_4090`, `sm_89`,
24 GB VRAM) the way the packages' own runtimes do, matching the NVIDIA H200
record [`cuda-vela3-parity.md`](cuda-vela3-parity.md) on every panel with no
errors, NaNs, or OOMs. On `vela3-fast` and `vela3.1-fast`, every decision,
Set selection, and span set is identical except for the three known seed-2
requests documented in [`vela3-parity.md`](vela3-parity.md), and no
probability differs by more than 0.0110 (GPU bar 0.02).

- **Date:** 2026-12-24.
- **Hardware:** one NVIDIA GeForce RTX 4090 (`rtx_4090`, `sm_89`, 24,564 MiB
  VRAM), driver 610.57.04 (CUDA 13.3).
- **Head:** `a537accd0c527aef1139cbfe49b985669dc9c3d8`.
- **Stack (`vela3-fast`, `vela3.1-fast`):** isolated Python 3.12.16 venvs
  inside a `vastai/pytorch` base container (not the published Router CUDA
  image), pinned to `Dockerfile.extproc`'s CUDA dependencies: PyTorch
  `2.10.0+cu128`, Triton `3.6.0`, `fla-core` `0.5.2`, `tokenizers` `0.23.2`,
  `safetensors` `0.8.0`, `numpy` `2.5.3`. The package reference side ran in a
  separate venv with Transformers `5.17.0` and Accelerate `1.16.0`.
- **Stack (`vela3-fast-vision`):** separate Python 3.12.16 venv with PyTorch
  `2.14.1+cu130`, Triton `3.8.0`, `fla-core` `0.5.2`, Pillow `13.0.0` (image
  resizing uses PyTorch Lanczos interpolation, which requires PyTorch 2.12 or
  newer, as in [`cuda-vela3-parity.md`](cuda-vela3-parity.md)).
- **Packages:**
  - `vllm-sr/vela3-fast` at `7cbefd4b92b57234bd0ffb9872451e81abcdac79`
  - `vllm-sr/vela3.1-fast` at `0ed6ed301fbbf0c312f11a13ad17e3a6f8887262`
  - `vllm-sr/vela3-fast-vision` at `1e13154c1c2137654c79c4a08b912f0085bf9fe8`
- **Tool:** `tools/vela3_parity.py --device cuda:0` on `--generate 8 --seed 1`,
  `--generate 60 --seed 2` (up to 80,596 input tokens), and `--requests
  docs/records/vela3-parity-profile.jsonl`. (`tools/vela3v_parity.py` runs on
  CPU only, so `vela3-fast-vision` is verified on GPU via golden-answer
  agreement against CPU and H200 plus live inline-image serving, matching
  [`cuda-vela3-parity.md`](cuda-vela3-parity.md) and
  [`rocm-vela3-golden-answers.md`](rocm-vela3-golden-answers.md).)

## Parity results (`vela3-fast` and `vela3.1-fast`)

A request is identical when every decision and input-token count matches and
no probability differs by more than 0.02.

| Package | Run | Requests (questions) | Identical | max \|dp\| |
| --- | --- | ---: | ---: | ---: |
| `vela3-fast` | seed 1 | 8 (35) | 8 | 0.0070 |
| `vela3-fast` | seed 2 | 60 (268) | 57 | 0.0108 |
| `vela3-fast` | Router profile | 5 (20) | 5 | 0.0009 |
| `vela3.1-fast` | seed 1 | 8 (35) | 8 | 0.0110 |
| `vela3.1-fast` | seed 2 | 60 (268) | 57 | 0.0060 |
| `vela3.1-fast` | Router profile | 5 (20) | 5 | 0.0014 |

The three seed-2 requests that differ are the same three documented in
[`vela3-parity.md`](vela3-parity.md) and
[`cuda-vela3-parity.md`](cuda-vela3-parity.md) for both packages: `g2-0017`
and `g2-0029` (a router question whose row does not fit) and `g2-0035` (a Set
question with its own request threshold).

## Golden answers and live serving

`cuda:sm_89` golden answers were recorded in
`vllm_srun/registry/golden_answers_vela3.json` for `vela3-fast`,
`vela3.1-fast`, and `vela3-fast-vision` (including the inline-image golden
request). Before recording, every model matched all recorded CPU, H200
(`cuda:sm_90`), and MI300X (`rocm:gfx942`) answers within the GPU tolerance of
0.02. A fresh `vllm-srun serve <model> --device cuda:0` process for each model
reported `golden.status: matched` and `golden.reference: cuda:sm_89` at
`/v1/models` and answered live `/v1/decisions` requests (including inline PNG
image input on `vela3-fast-vision`) with HTTP 200 and no errors.

| Model | Revision | PyTorch | CPU | CUDA `sm_90` | ROCm `gfx942` | `cuda:sm_89` reload | Max \|dp\| vs CPU / `sm_90` | Ready VRAM |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `vela3-fast` | `7cbefd4b` | `2.10.0+cu128` | 8/8 | 8/8 | 8/8 | 8/8 | 0.000000 / 0.000000 | 6,308 MiB |
| `vela3.1-fast` | `0ed6ed30` | `2.10.0+cu128` | 8/8 | 8/8 | 8/8 | 8/8 | 0.000001 / 0.000000 | 7,868 MiB |
| `vela3-fast-vision` | `1e13154c` | `2.14.1+cu130` | 4/4 | 4/4 | 4/4 | 4/4 | 0.000001 / 0.000107 | 1,680 MiB |

## Scope

This record covers one NVIDIA GeForce RTX 4090 (24 GB VRAM, `sm_89`) only and
makes no claim for other NVIDIA architectures or memory sizes.

## Reproduce

From `src/model-runtime`:

```bash
python3 tools/golden_answers.py vllm-sr/vela3-fast --device cuda:0 \
  --record vllm_srun/registry/golden_answers_vela3.json
python3 tools/golden_answers.py vllm-sr/vela3.1-fast --device cuda:0 \
  --record vllm_srun/registry/golden_answers_vela3.json
# In a PyTorch >= 2.12 venv (e.g. torch 2.14.1+cu130):
python3 tools/golden_answers.py vllm-sr/vela3-fast-vision --device cuda:0 \
  --record vllm_srun/registry/golden_answers_vela3.json
python3 tools/vela3_parity.py --package PACKAGE_DIR --device cuda:0 \
  --generate 8 --seed 1 --output OUT_SEED1.json
python3 tools/vela3_parity.py --package PACKAGE_DIR --device cuda:0 \
  --generate 60 --seed 2 --output OUT_SEED2.json
python3 tools/vela3_parity.py --package PACKAGE_DIR --device cuda:0 \
  --requests docs/records/vela3-parity-profile.jsonl --output OUT_PROFILE.json
```
