# Decision models parity and golden answers on NVIDIA B300 SXM6 AC (b300)

All 19 decision models verified on one NVIDIA B300 SXM6 AC (`b300`, `cuda:sm_103`, 275,040 MiB VRAM) serve `/v1/decisions` and `/v1/systemone` with zero errors, NaNs, or OOMs.

- **Date:** 2026-12-25.
- **Hardware:** 1× NVIDIA B300 SXM6 AC, 275040 MiB, 620.70.10, 10.3 (`b300`, `cuda:sm_103`, arch `x86_64`).
- **Head:** `f0dcb7fc1919d11779fd0efe6189d160023b774e`.
- **Stack:** Python 3.12.16, PyTorch `2.14.1+cu130`, Triton `3.8.0`, `fla-core` `0.5.2` (and PyTorch `2.14.1+cu130`, Triton `3.8.0` for `vela3-fast-vision` and `mobius-1`); isolated reference venv with Transformers `5.17.0` and Accelerate `1.16.0`.

## Results

| Model | Revision | PyTorch | Golden | Ready VRAM | Parity / Repeatability |
| --- | --- | --- | --- | ---: | --- |
| `d3-edge` | `18d61df7` | `2.14.1+cu130` | 5/5 (`cuda:sm_103`) | 4780 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0147); restart 18/19 (`0.0085`) |
| `d3-flash` | `521525ef` | `2.14.1+cu130` | 5/5 (`cuda:sm_103`) | 20068 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0148); restart 19/19 (`0.0000`) |
| `d3-lite` | `a8d25a91` | `2.14.1+cu130` | 5/5 (`cuda:sm_103`) | 5224 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0178); restart 18/19 (`0.0052`) |
| `d3-mini` | `a475367d` | `2.14.1+cu130` | 5/5 (`cuda:sm_103`) | 14644 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0209); restart 19/19 (`0.0000`) |
| `d3-nano` | `3aeb1c22` | `2.14.1+cu130` | 5/5 (`cuda:sm_103`) | 8074 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0092); restart 19/19 (`0.0000`) |
| `d3-turbo` | `689b3af1` | `2.14.1+cu130` | 5/5 (`cuda:sm_103`) | 53430 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0201); restart 19/19 (`0.0000`) |
| `d3-ultra` | `52ba9e7a` | `2.14.1+cu130` | 5/5 (`cuda:sm_103`) | 53430 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0379); restart 19/19 (`0.0000`) |
| `d3.1-nano` | `2235850e` | `2.14.1+cu130` | 5/5 (`cuda:sm_103`) | 9310 MiB | 19/19 vs `d3_server.py` (1 changed, max \|dp\| 0.0164); restart 19/19 (`0.0000`) |
| `d3` | `cbff3a3c` | `2.14.1+cu130` | 5/5 (`cuda:sm_103`) | 53372 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0217); restart 19/19 (`0.0000`) |
| `mobius-1` | `e17c4ecd` | `2.14.1+cu130` | 3/3 (`cuda:sm_103`) | 58528 MiB | Live Choice/Noul/Score + Span `/v1/decisions` passed; restart_exact=True |
| `vela3-fast-vision` | `1e13154c` | `2.14.1+cu130` | 4/4 (`cuda:sm_103`) | 2124 MiB | Live text + inline-image `/v1/decisions` passed |
| `vela3-fast` | `7cbefd4b` | `2.10.0+cu128` | 8/8 (`cuda:sm_103`) | 6726 MiB | seed1 8/8 (0.0055), seed2 57/60 (0.0128), profile 5/5 (0.0003) |
| `vela3-flash` | `af48828d` | `2.10.0+cu128` | 4/4 (`cuda:sm_103`) | 24566 MiB | 40 req (290 q): 0 non-span changed, 0 token mismatches |
| `vela3-lite` | `c789afd6` | `2.10.0+cu128` | 4/4 (`cuda:sm_103`) | 5206 MiB | 40 req (310 q): 0 non-span changed, 0 token mismatches |
| `vela3-mini` | `bbc0206e` | `2.10.0+cu128` | 4/4 (`cuda:sm_103`) | 15854 MiB | 40 req (290 q): 0 non-span changed, 0 token mismatches |
| `vela3-turbo` | `ce95e6d9` | `2.10.0+cu128` | 4/4 (`cuda:sm_103`) | 64288 MiB | 40 req (290 q): 0 non-span changed, 0 token mismatches |
| `vela3.1-fast` | `0ed6ed30` | `2.10.0+cu128` | 8/8 (`cuda:sm_103`) | 8286 MiB | seed1 8/8 (0.0086), seed2 57/60 (0.0063), profile 5/5 (0.0010) |
| `vela3.1-pico-150m` | `dad77ad7` | `2.10.0+cu128` | 41/41 (`cuda:sm_103`) | 1568 MiB | gen64 61/64 (0.0075), long12 10/12 (0.0007), profile 5/5 (0.0000) |
| `vela3.1-pico-380m` | `a79cbf66` | `2.10.0+cu128` | 41/41 (`cuda:sm_103`) | 2440 MiB | gen64 64/64 (0.0151), long12 7/12 (0.0025), profile 5/5 (0.0000) |

## Scope

This record covers one NVIDIA B300 SXM6 AC (`b300`, `cuda:sm_103`) only and makes no claim for other hardware or memory sizes.
