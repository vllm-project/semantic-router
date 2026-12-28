# vela3_pico family parity on NVIDIA H200

The vela3_pico family answers `/v1/decisions` on one NVIDIA H200 (`sm_90`)
the way each Vela 3.1 pico package's own runtime
(`vela3_encoder.Vela3Encoder.system_one`) does on the same GPU, on the panels
of the CPU record [`vela31-pico-parity.md`](vela31-pico-parity.md). Every
decision is the same; the span sets that differ keep a separator at one edge
on the package side only, by design. Machine readable summary:
[`cuda-vela31-pico-parity.json`](cuda-vela31-pico-parity.json).

- **Date:** 2026-12-11.
- **Hardware:** NVIDIA H200 (`sm_90`, 143771 MiB), driver 580.196.11.
- **Head:** `71f256b25940b647a2044d4b9f7b74eb8134fa3f`.
- **Stack:** a venv, not the published CUDA image, at the image's pins:
  Python 3.12.16, torch 2.10.0+cu128, Triton 3.6.0, fla-core 0.5.2. The
  package side ran Transformers 5.17.0, the release's pin.
- **Packages:** `vllm-sr/vela3.1-pico-380m` at `a79cbf66` and
  `vllm-sr/vela3.1-pico-150m` at `dad77ad7` (the pins in
  `registry/tables/vela3_pico.py`).
- **Tool:** `tools/vela3_pico_parity.py --device cuda:0` with the CPU
  record's three panels: `--generate 64 --seed 2`, `--long --generate 12
  --seed 1` and `--requests vela3-parity-profile.jsonl`. The bar on a GPU is
  0.02: the package computes its decisions under BF16 autocast there, the
  family in FP32.

All runs had 0 package errors.

## Results

| Model | Run | Requests (questions) | One pass / question by question | Requests passing | max \|dp\| | Span sets identical |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| pico-380m | generated | 64 (320) | 24 / 40 | 64 | 0.0151 | 89 / 89 |
| pico-380m | 8K boundary | 12 (48) | 1 / 11 | 7 | 0.0025 | 18 / 24 |
| pico-380m | Router profile | 5 (20) | 5 / 0 | 5 | 0 | 10 / 10 |
| pico-150m | generated | 64 (320) | 24 / 40 | 61 | 0.0075 | 86 / 89 |
| pico-150m | 8K boundary | 12 (48) | 1 / 11 | 10 | 0.0007 | 22 / 24 |
| pico-150m | Router profile | 5 (20) | 5 / 0 | 5 | 0 | 10 / 10 |

Every Choice, Noul and Set decision is the same on both sides, within the
bar. Both sides read a request in one pass exactly when the other does, and
count the same input tokens. As on the CPU, nine questions per model are
compared after the package is asked again without the row that does not fit,
and nineteen fail on both sides.

## Span sets that differ

Eleven span sets differ (six on pico-380m, five on pico-150m), each by one
span. That span has the same label and the same probability on both sides;
the package's keeps a comma, or a comma and a space, at one edge, for example
`,000 mAh` against `000 mAh` and `12 Oak Street, Springfield,` against
`12 Oak Street, Springfield`. The runtime leaves the separators `,;=|` and
white space out of span edges since
[#6559](https://github.com/vllm-project/semantic-router/pull/6559), after
the CPU record was taken. Six of them, on both models, were asked again on
the CPU: the family gives the same spans on the CPU as on the H200, and so
does the package, so the GPU does not cause these differences. The tool
counts them as failures and exits 1 on those runs.

## Golden answers

`cuda:sm_90` golden answers are recorded in
`registry/golden_answers_vela3_pico.json`. A second load of each model
matches all 41 recorded `cuda:sm_90` answers, and all 41 CPU answers within
the GPU tolerance 0.02; the largest difference from the CPU answers is
4.0e-7, and no Choice changes.

## Reproduce

With each package directory on disk and Transformers 5.17 available for the
package runtime:

```bash
python3 tools/golden_answers.py --family vela3_pico --device cuda:0 --offline \
  --record vllm_srun/registry/golden_answers_vela3_pico.json
python3 tools/vela3_pico_parity.py --package PACKAGE_DIR --device cuda:0 \
  --generate 64 --seed 2 --output OUT.json
python3 tools/vela3_pico_parity.py --package PACKAGE_DIR --device cuda:0 \
  --long --generate 12 --seed 1 --output OUT.json
python3 tools/vela3_pico_parity.py --package PACKAGE_DIR --device cuda:0 \
  --requests docs/records/vela3-parity-profile.jsonl --output OUT.json
```
