# GPU: long vela3-fast rows without dense masks

vela3-fast's padded path passed two `[rows, 1, width, width]` float masks to
SDPA on every layer, as the package's modeling code does. On CUDA and ROCm
GPUs, rows of 4,096 tokens or more now skip them (`ultrabert.BLOCKS_FROM`):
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

4,096 comes from the MI300X, where one row of 3,072 tokens is still faster with
the dense masks (66 against 70 ms). On the RTX PRO 4000 Blackwell the blocks
are faster below it as well: one row through the `vela3.1-pico-380m` backbone
took 113 against 127 ms at 2,048 tokens and 187 against 224 ms at 3,072. A
lower threshold would have to be for NVIDIA alone, since ROCm reports its
device as `cuda` too.
