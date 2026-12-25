# Decision models parity and golden answers on NVIDIA GB200 NVL4 (gb200)

All 19 decision models verified on one NVIDIA GB200 NVL4 (`gb200`, `cuda:sm_100`, 189,471 MiB VRAM) serve `/v1/decisions` and `/v1/systemone` with zero errors, NaNs, or OOMs.

- **Date:** 2026-12-25.
- **Hardware:** 1× NVIDIA GB200, 189471 MiB, 595.91.07, 10.0 (`gb200`, `cuda:sm_100`, arch `aarch64`).
- **Head:** `9f5b5bc24466c3b56ad4b60bc37ded3f3e8963ec`.
- **Stack:** Python 3.12.16, PyTorch `2.10.0+cu128`, Triton `3.6.0`, `fla-core` `0.5.2` (and PyTorch `2.14.1+cu130`, Triton `3.8.0` for `vela3-fast-vision` and `mobius-1`); isolated reference venv with Transformers `5.17.0` and Accelerate `1.16.0`.

## Results

| Model | Revision | PyTorch | Golden | Ready VRAM | Parity / Repeatability |
| --- | --- | --- | --- | ---: | --- |
| `d3-edge` | `18d61df7` | `2.10.0+cu128` | 5/5 (`cuda:sm_100`) | 4715 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0000); restart 19/19 (`0.0000`) |
| `d3-flash` | `521525ef` | `2.10.0+cu128` | 5/5 (`cuda:sm_100`) | 20045 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0000); restart 19/19 (`0.0000`) |
| `d3-lite` | `a8d25a91` | `2.10.0+cu128` | 5/5 (`cuda:sm_100`) | 5223 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0000); restart 19/19 (`0.0000`) |
| `d3-mini` | `a475367d` | `2.10.0+cu128` | 5/5 (`cuda:sm_100`) | 14601 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0000); restart 19/19 (`0.0000`) |
| `d3-nano` | `3aeb1c22` | `2.10.0+cu128` | 5/5 (`cuda:sm_100`) | 8011 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0062); restart 19/19 (`0.0000`) |
| `d3-turbo` | `689b3af1` | `2.10.0+cu128` | 5/5 (`cuda:sm_100`) | 53319 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0325); restart 19/19 (`0.0000`) |
| `d3-ultra` | `52ba9e7a` | `2.10.0+cu128` | 5/5 (`cuda:sm_100`) | 53319 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0106); restart 19/19 (`0.0000`) |
| `d3.1-nano` | `2235850e` | `2.10.0+cu128` | 5/5 (`cuda:sm_100`) | 9277 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0084); restart 19/19 (`0.0000`) |
| `d3` | `cbff3a3c` | `2.10.0+cu128` | 5/5 (`cuda:sm_100`) | 53311 MiB | 19/19 vs `d3_server.py` (0 changed, max \|dp\| 0.0049); restart 15/19 (`0.0043`) |
| `mobius-1` | `e17c4ecd` | `2.14.1+cu130` | 3/3 (`cuda:sm_100`) | 58525 MiB | Live Choice/Noul/Score + Span `/v1/decisions` passed; restart_exact=True |
| `vela3-fast-vision` | `1e13154c` | `2.14.1+cu130` | 4/4 (`cuda:sm_100`) | 2103 MiB | Live text + inline-image `/v1/decisions` passed |
| `vela3-fast` | `7cbefd4b` | `2.10.0+cu128` | 8/8 (`cuda:sm_100`) | 6703 MiB | seed1 8/8 (0.0055), seed2 57/60 (0.0128), profile 5/5 (0.0003) |
| `vela3-flash` | `af48828d` | `2.10.0+cu128` | 4/4 (`cuda:sm_100`) | 24545 MiB | 40 req (290 q): 0 non-span changed, 0 token mismatches |
| `vela3-lite` | `c789afd6` | `2.10.0+cu128` | 4/4 (`cuda:sm_100`) | 5183 MiB | 40 req (310 q): 0 non-span changed, 0 token mismatches |
| `vela3-mini` | `bbc0206e` | `2.10.0+cu128` | 4/4 (`cuda:sm_100`) | 15833 MiB | 40 req (290 q): 0 non-span changed, 0 token mismatches |
| `vela3-turbo` | `ce95e6d9` | `2.10.0+cu128` | 4/4 (`cuda:sm_100`) | 64267 MiB | 40 req (290 q): 0 non-span changed, 0 token mismatches |
| `vela3.1-fast` | `0ed6ed30` | `2.10.0+cu128` | 8/8 (`cuda:sm_100`) | 8263 MiB | seed1 8/8 (0.0086), seed2 57/60 (0.0063), profile 5/5 (0.0010) |
| `vela3.1-pico-150m` | `dad77ad7` | `2.10.0+cu128` | 41/41 (`cuda:sm_100`) | 1517 MiB | gen64 61/64 (0.0075), long12 10/12 (0.0007), profile 5/5 (0.0000) |
| `vela3.1-pico-380m` | `a79cbf66` | `2.10.0+cu128` | 41/41 (`cuda:sm_100`) | 2419 MiB | gen64 64/64 (0.0151), long12 7/12 (0.0025), profile 5/5 (0.0000) |

## Scope

This record covers one NVIDIA GB200 NVL4 (`gb200`, `cuda:sm_100`) only and makes no claim for other hardware or memory sizes.
