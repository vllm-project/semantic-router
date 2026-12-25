# Decision models parity and golden answers on NVIDIA H200 (h200)

All 14 decision models verified on one NVIDIA H200 (`h200`, `cuda:sm_90`, 143,771 MiB VRAM) serve `/v1/decisions` and `/v1/systemone` with zero errors, NaNs, or OOMs.

- **Date:** 2026-12-25.
- **Hardware:** 1× NVIDIA H200, 143771 MiB, 620.70.10, 9.0 (`h200`, `cuda:sm_90`, arch `x86_64`).
- **Head:** `f0dcb7fc1919d11779fd0efe6189d160023b774e`.
- **Stack:** Python 3.12.16, PyTorch `2.10.0+cu128`, Triton `3.6.0`, `fla-core` `0.5.2` (and PyTorch `2.14.1+cu130`, Triton `3.8.0` for `vela3-fast-vision` and `mobius-1`); isolated reference venv with Transformers `5.17.0` and Accelerate `1.16.0`.

## Results

| Model | Revision | PyTorch | Golden | Ready VRAM | Parity / Repeatability |
| --- | --- | --- | --- | ---: | --- |
| `d3-edge` | `18d61df7` | `2.10.0+cu128` | 5/5 (`cuda:sm_90`) | 3517 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0009); restart 19/19 (`0.0000`) |
| `d3-flash` | `521525ef` | `2.10.0+cu128` | 5/5 (`cuda:sm_90`) | 19971 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0278); restart 18/19 (`0.0278`) |
| `d3-lite` | `a8d25a91` | `2.10.0+cu128` | 5/5 (`cuda:sm_90`) | 4031 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0007); restart 19/19 (`0.0000`) |
| `d3-mini` | `a475367d` | `2.10.0+cu128` | 5/5 (`cuda:sm_90`) | 12387 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0000); restart 19/19 (`0.0000`) |
| `d3-nano` | `3aeb1c22` | `2.10.0+cu128` | 5/5 (`cuda:sm_90`) | 6759 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0000); restart 19/19 (`0.0000`) |
| `d3-turbo` | `689b3af1` | `2.10.0+cu128` | 5/5 (`cuda:sm_90`) | 51625 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0113); restart 19/19 (`0.0000`) |
| `d3-ultra` | `52ba9e7a` | `2.10.0+cu128` | 5/5 (`cuda:sm_90`) | 51627 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0336); restart 19/19 (`0.0000`) |
| `d3.1-nano` | `2235850e` | `2.10.0+cu128` | 5/5 (`cuda:sm_90`) | 6581 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0094); restart 19/19 (`0.0000`) |
| `d3` | `cbff3a3c` | `2.10.0+cu128` | 5/5 (`cuda:sm_90`) | 51681 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0098); restart 19/19 (`0.0000`) |
| `mobius-1` | `e17c4ecd` | `2.14.1+cu130` | 3/3 (`cuda:sm_90`) | 58349 MiB | Live Choice/Noul/Score + Span `/v1/decisions` passed; restart_exact=True |
| `vela3-flash` | `af48828d` | `2.10.0+cu128` | 4/4 (`cuda:sm_90`) | 24387 MiB | 40 req (290 q): 0 non-span changed, 0 token mismatches |
| `vela3-lite` | `c789afd6` | `2.10.0+cu128` | 4/4 (`cuda:sm_90`) | 3945 MiB | 40 req (310 q): 0 non-span changed, 0 token mismatches |
| `vela3-mini` | `bbc0206e` | `2.10.0+cu128` | 4/4 (`cuda:sm_90`) | 13555 MiB | 40 req (290 q): 0 non-span changed, 0 token mismatches |
| `vela3-turbo` | `ce95e6d9` | `2.10.0+cu128` | 4/4 (`cuda:sm_90`) | 63307 MiB | 40 req (290 q): 0 non-span changed, 0 token mismatches |

## Scope

This record covers one NVIDIA H200 (`h200`, `cuda:sm_90`) only and makes no claim for other hardware or memory sizes.
