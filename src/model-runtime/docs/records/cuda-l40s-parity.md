# Decision models parity and golden answers on NVIDIA L40S (l40s)

All 14 decision models verified on one NVIDIA L40S (`l40s`, `cuda:sm_89`, 46,068 MiB VRAM) serve `/v1/decisions` and `/v1/systemone` with zero errors, NaNs, or OOMs.

- **Date:** 2026-12-25.
- **Hardware:** 1× NVIDIA L40S, 46068 MiB, 620.70.10, 8.9 (`l40s`, `cuda:sm_89`, arch `x86_64`).
- **Head:** `f0dcb7fc1919d11779fd0efe6189d160023b774e`.
- **Stack:** Python 3.12.16, PyTorch `2.10.0+cu128`, Triton `3.6.0`, `fla-core` `0.5.2` (and PyTorch `2.14.1+cu130`, Triton `3.8.0` for `vela3-fast-vision` and `mobius-1`); isolated reference venv with Transformers `5.17.0` and Accelerate `1.16.0`.

## Results

| Model | Revision | PyTorch | Golden | Ready VRAM | Parity / Repeatability |
| --- | --- | --- | --- | ---: | --- |
| `d3-edge` | `18d61df7` | `2.10.0+cu128` | 5/5 (`cuda:sm_89`) | 2629 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0078); restart 19/19 (`0.0000`) |
| `d3-flash` | `521525ef` | `2.10.0+cu128` | 5/5 (`cuda:sm_89`) | 17345 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0051); restart 17/19 (`0.0226`) |
| `d3-lite` | `a8d25a91` | `2.10.0+cu128` | 5/5 (`cuda:sm_89`) | 3133 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0115); restart 19/19 (`0.0000`) |
| `d3-mini` | `a475367d` | `2.10.0+cu128` | 5/5 (`cuda:sm_89`) | 10989 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0260); restart 19/19 (`0.0000`) |
| `d3-nano` | `3aeb1c22` | `2.10.0+cu128` | 5/5 (`cuda:sm_89`) | 5823 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0055); restart 19/19 (`0.0000`) |
| `d3.1-nano` | `2235850e` | `2.10.0+cu128` | 5/5 (`cuda:sm_89`) | 5585 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0243); restart 19/19 (`0.0000`) |
| `vela3-fast-vision` | `1e13154c` | `2.14.1+cu130` | 4/4 (`cuda:sm_89`) | 1727 MiB | Live text + inline-image `/v1/decisions` passed |
| `vela3-fast` | `7cbefd4b` | `2.10.0+cu128` | 8/8 (`cuda:sm_89`) | 6355 MiB | seed1 8/8 (0.0060), seed2 57/60 (0.0079), profile 5/5 (0.0011) |
| `vela3-flash` | `af48828d` | `2.10.0+cu128` | 4/4 (`cuda:sm_89`) | 22385 MiB | 40 req (290 q): 0 non-span changed, 0 token mismatches |
| `vela3-lite` | `c789afd6` | `2.10.0+cu128` | 4/4 (`cuda:sm_89`) | 3105 MiB | 40 req (310 q): 0 non-span changed, 0 token mismatches |
| `vela3-mini` | `bbc0206e` | `2.10.0+cu128` | 4/4 (`cuda:sm_89`) | 12215 MiB | 40 req (290 q): 0 non-span changed, 0 token mismatches |
| `vela3.1-fast` | `0ed6ed30` | `2.10.0+cu128` | 8/8 (`cuda:sm_89`) | 7915 MiB | seed1 8/8 (0.0135), seed2 57/60 (0.0185), profile 5/5 (0.0006) |
| `vela3.1-pico-150m` | `dad77ad7` | `2.10.0+cu128` | 41/41 (`cuda:sm_89`) | 1167 MiB | gen64 61/64 (0.0156), long12 10/12 (0.0009), profile 5/5 (0.0000) |
| `vela3.1-pico-380m` | `a79cbf66` | `2.10.0+cu128` | 41/41 (`cuda:sm_89`) | 2069 MiB | gen64 64/64 (0.0079), long12 7/12 (0.0026), profile 5/5 (0.0000) |

## Scope

This record covers one NVIDIA L40S (`l40s`, `cuda:sm_89`) only and makes no claim for other hardware or memory sizes.
