# vela3 family parity on NVIDIA H200

The `vela3` family answers `/v1/decisions` the way vela3-fast's and
vela3.1-fast's own runtime (`vela3_encoder.Vela3Encoder.system_one`) does, on
one NVIDIA H200 (`sm_90`). Every decision, Set selection and span set is
identical, apart from the three requests the CPU record documents, and no
probability differs by more than 0.0128 (the tool's GPU bar is 0.02). The CPU
record is [`vela3-parity.md`](vela3-parity.md). Machine readable summary:
[`cuda-vela3-parity.json`](cuda-vela3-parity.json).

- **Date:** 2026-12-11.
- **Hardware:** NVIDIA H200 (`sm_90`, 143771 MiB), driver 580.196.11.
- **Head:** `71f256b25940b647a2044d4b9f7b74eb8134fa3f`.
- **Stack:** a venv, not the published image: Python 3.12.16, torch
  2.10.0+cu128 (the version `Dockerfile.extproc` pins for CUDA), Triton 3.6.0,
  fla-core 0.5.2. The package side ran Transformers 5.17.0, the release's pin.
- **Packages:** vela3-fast `7cbefd4b`, vela3.1-fast `0ed6ed30` (the pins in
  `registry/tables/vela3.py`).
- **Reference:** the package's runtime, imported from the package directory by
  the tool only (the runtime never imports package code), on `cuda`.
- **Runtime side:** the family through `NativeEngine` and the CUDA
  accelerator, each request alone in its released forwards.
- **Tool:** `tools/vela3_parity.py --device cuda:0` on the CPU record's panels:
  `--generate 8 --seed 1`, `--generate 60 --seed 2` (up to 80,596 input
  tokens) and `--requests vela3-parity-profile.jsonl`.

## Results

A request is identical when every decision and the input-token counts match and
no probability differs by more than 0.02.

| Package | Run | Requests | Identical | max \|dp\| |
| --- | --- | ---: | ---: | ---: |
| vela3-fast | seed 1 | 8 (35 questions) | 8 | 0.0050 |
| vela3-fast | seed 2 | 60 (268 questions) | 57 | 0.0128 |
| vela3-fast | E2E profile | 5 (20 questions) | 5 | 0.0010 |
| vela3.1-fast | seed 1 | 8 (35 questions) | 8 | 0.0086 |
| vela3.1-fast | seed 2 | 60 (268 questions) | 57 | 0.0058 |
| vela3.1-fast | E2E profile | 5 (20 questions) | 5 | 0.0009 |

The three seed 2 requests that differ are the CPU record's, for both packages:
`g2-0017` and `g2-0029` ask a router question whose row does not fit
([A row that does not fit](vela3-parity.md#a-row-that-does-not-fit)), and
`g2-0035` asks a Set question at its own threshold
([A Set question's own threshold](vela3-parity.md#a-set-questions-own-threshold)).

On CPU every probability is equal. On the GPU the largest differences are on
the custom Choice and Noul questions answered on the backbone (`help`,
`polite`); none changes a decision.

## Golden answers

`registry/golden_answers_vela3.json` gains a `cuda:sm_90` reference for
vela3-fast, vela3.1-fast and vela3-fast-vision, recorded with
`tools/golden_answers.py`. Before the recording, each package's answers on the
H200 matched its CPU reference within the GPU tolerance (8 of 8, 8 of 8 and 4
of 4). A second load matches the new references 8 of 8, 8 of 8 and 4 of 4.

vela3-fast-vision resizes images with PyTorch's Lanczos interpolation, which
needs PyTorch 2.12 or newer, so torch 2.10.0 does not load it. Its reference
was recorded with torch 2.14.1+cu130 (Triton 3.8.0), the version the file keeps
beside the key.

## Reproduce

With the package directory on disk and `transformers` 5.17 available for the
package side:

```bash
python3 tools/golden_answers.py vllm-sr/vela3-fast --device cuda:0 \
  --record vllm_srun/registry/golden_answers_vela3.json
python3 tools/vela3_parity.py --package PACKAGE_DIR --device cuda:0 \
  --generate 60 --seed 2 --output OUT.json
```
