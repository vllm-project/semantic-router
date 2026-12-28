# MOBIUS-1 (30B) in FP8 and INT4 on AMD Instinct MI325X

`vllm-sr/mobius-1-FP8` and `vllm-sr/mobius-1-INT4` against `vllm-sr/mobius-1`
in BF16, all three served by the runtime. On 21,675 questions FP8 gives BF16's
answer on 99.4% and INT4 on 98.8%. Accuracy moves by -0.02 ± 0.05 and -0.12 ±
0.06 points. Machine readable summary:
[`rocm-mobius-1-formats.json`](rocm-mobius-1-formats.json).

- **Date:** 2026-12-28.
- **Hardware:** one AMD Instinct MI325X (gfx942) per read.
- **Stack:** Python 3.12.16, PyTorch 2.12.0 for ROCm, Triton 3.7.0.
- **Packages:** `vllm-sr/mobius-1` at `e17c4ecd`, `vllm-sr/mobius-1-FP8` at
  `ef854a44`, `vllm-sr/mobius-1-INT4` at `29f11307`. FP8 has one scale per
  output channel and quantizes activations per token; INT4 has groups of 128
  and is unpacked as each layer runs.
- **Requests:** 19,922 of our own, text only, 64 in flight. They are not
  published.

## Answers against BF16

| Format | Same answer as BF16 | Accuracy | Change, points (SE) | Mean change of a probability | 99th percentile |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 |  | 92.47 |  |  |  |
| FP8 | 99.45% | 92.45 | -0.02 (0.05) | 0.0052 | 0.050 |
| INT4 | 98.82% | 92.36 | -0.12 (0.06) | 0.0100 | 0.094 |

## Speed

One request at a time, request in to answers out, a state of 2,000 tokens that
no request shares, p50 in milliseconds.

| Questions | BF16 | FP8 | INT4 |
| --- | ---: | ---: | ---: |
| 1 | 183 | 128 | 235 |
| 8 | 219 | 149 | 276 |
| 64 | 509 | 330 | 568 |

## The extension types against BF16

| Type | Questions | FP8 | INT4 |
| --- | ---: | ---: | ---: |
| Span: the same marks, of all marks (F1) | 192 | 94.7% | 89.6% |
| Verify: the same verdict | 192 | 100.0% | 100.0% |
| Verify: the same words marked | 192 | 84.9% | 76.6% |
| Relation: the same relation | 1152 | 99.1% | 98.2% |
| Box: an overlap of 0.9 or more | 131 | 96.9% | 90.1% |

## Memory

| Format | Loaded, with the six extension types | Smallest card that passes | Longest text there, tokens |
| --- | ---: | ---: | ---: |
| FP8 | 34.2 GiB | 48 GiB | 40,183 |
| INT4 | 23.9 GiB | 32 GiB | 20,223 |

The server was held to the memory of such a card on the MI325X and answered 250
mixed requests from 4 clients: texts, images and clips, all six extension
types. FP8 does not pass at 40 GiB. INT4 does not pass at 24 GiB.

## At every load

Golden answers are recorded for gfx942 at both pins. Two starts of each package
give the same bits on 60 of 60 requests in FP8 and 60 of 60 in INT4. Every
question type of the family, the six extension types included, answers over
HTTP in both.
