# GPU: long vela3-fast rows without dense masks

vela3-fast's padded path passed two `[rows, 1, width, width]` float masks to
SDPA on every layer, as the package's modeling code does. On GPUs, rows of
2,048 tokens or more on CUDA and 4,096 on ROCm now skip them
(`ultrabert.BLOCKS_FROM`):
global layers read a `[rows, 1, 1, width]` key mask, or none when no row is
padded, and local layers attend in 128-query blocks over their ±128 keys. This
is a default that can move an answer in its last bits, so this record holds
what it was checked against.

The CPU is not affected. Blocked attention is not bit-identical there (hidden
states differ by up to 1.5e-3), and its padded path has its own key masks.

## Answers

| Check | Device | Result |
| --- | --- | --- |
| `tools/vela3_parity.py --generate 68`, 311 questions, before and after | MI300X | the same four requests fail on both sides; largest probability difference from the package 5.85e-3 on both |
| the same | RTX 4070 Ti SUPER | four requests fail on both sides; 9.93e-3 on both |
| The 21 parity requests that take the blocks | MI300X | moved by at most 5e-6 |
| Golden answers, 2026-12-28 | MI300X | 8 of 8 match `rocm:gfx942`; no answer moved by more than 4e-7 |
| Blocks against dense masks, widths 4,095 to 8,192 | RTX 4070 Ti SUPER | identical |
| Dense and blocks on the same requests, `vela3-fast` | RTX PRO 4000 Blackwell | identical wherever both finished |
| the same, `vela3.1-pico-150m`, `vela3.1-pico-380m`, `vela3-fast-vision` (text) | RTX PRO 4000 Blackwell | identical |
| 216 decision and span requests, rows of about 860 to 4,000 tokens, with the blocks forced at every width, `vela3-fast`, `vela3.1-pico-150m`, `vela3.1-pico-380m` | H100 SXM, RTX 4090 | identical |

The GPU parity bar is 0.02.

## Time and memory

One AMD Instinct MI300X, PyTorch 2.13.0+rocm10.0.0, HIP 7.15, 2026-12-28:
three questions over a customer paragraph repeated to each length, median of
four requests, with peak allocated memory.

| Tokens | Dense masks | Blocks |
| ---: | --- | --- |
| 2,469 | 41 ms, 5.9 GiB | 41 ms, 5.9 GiB |
| 9,765 | 216 ms, 6.6 GiB | 145 ms, 6.4 GiB |
| 19,503 | 558 ms, 8.6 GiB | 324 ms, 7.1 GiB |
| 38,959 | 1,942 ms, 10.7 GiB | 821 ms, 6.7 GiB |

One NVIDIA RTX PRO 4000 Blackwell (24 GB), PyTorch 2.10.0+cu128, 2026-12-31,
measured by koladefaj in the review of #5551: one customer message repeated to
each length, two decision questions and a span question, after one warm-up run.
The longest rows are a single timed run.

| Row width | Dense masks | Blocks |
| ---: | --- | --- |
| 4,465 | 722 ms, 6.4 GiB | 563 ms, 6.3 GiB |
| 11,861 | 3,311 ms, 9.6 GiB | 1,983 ms, 7.2 GiB |
| 23,697 | 10,598 ms, 19.7 GiB | 5,036 ms, 8.7 GiB |
| 32,275 | out of memory | 8,141 ms, 9.8 GiB |

## The threshold

ROCm reports its device as `cuda` too, so `ultrabert.blocks_threshold` tells the
two apart by `torch.version.hip`.

ROCm's 4,096 comes from the MI300X, where one row of 3,072 tokens is still
faster with the dense masks (66 against 70 ms).

CUDA's 2,048 was measured by koladefaj on 2027-01-01 with PyTorch 2.14.1+cu130
and driver 595.112.13: the released `vela3-fast` backbone, median of 11
alternating passes after a warm-up, dense masks → blocks.

| Row width | H100 SXM, 1 row | H100 SXM, 8 rows | RTX 4090, 1 row | RTX 4090, 8 rows |
| ---: | --- | --- | --- | --- |
| 1,024 | 24.4 → 24.6 ms | 147 → 143 ms | 26.6 → 25.8 ms | 195 → 187 ms |
| 1,536 | 39.3 → 36.5 ms | 236 → 217 ms | 49.0 → 43.3 ms | 330 → 302 ms |
| 2,048 | 47.7 → 43.2 ms | 334 → 293 ms | 61.7 → 52.6 ms | 479 → 421 ms |
| 3,072 | 84.3 → 70.4 ms | 559 → 453 ms | 109 → 86.4 ms | 814 → 653 ms |
| 4,095 | 109 → 80.0 ms | 840 → 632 ms | 158 → 113 ms | 1,295 → 933 ms |

Padded rows and batches of 4 gain about as much, and `vela3.1-pico-150m` gains
more (17% to 25% at 2,048). Hidden states were identical at every width. The RTX
PRO 4000 Blackwell agrees: one row through the `vela3.1-pico-380m` backbone went
from 127 to 113 ms at 2,048 tokens and from 224 to 187 ms at 3,072. The blocks
already win at 1,536 tokens, by 3 to 6 ms for one row; 2,048 keeps a margin for
cards not measured here.

The block mask is built on the host. With more PyTorch threads than the
container has CPUs (80 against 17 on the H100), passes stalled by 50 to 70 ms.
The server caps its threads at startup unless `--threads` or `OMP_NUM_THREADS`
sets them (`accel.cpu.cap_threads`); a script that loads the engine itself has to
do the same.
