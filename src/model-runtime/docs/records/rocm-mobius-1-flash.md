# MOBIUS-1 Flash parity and speed on AMD Instinct MI325X

The mobius family answers `/v1/decisions` with `vllm-sr/mobius-1-flash` as
Transformers' own Qwen3.5 layers answer on the same weights. On 1,085 questions
from 606 requests every decision is the same with FP32 products, and no
probability differs by more than 0.000018. In BF16, the serving precision, the
mean difference is 0.0011; Transformers' own BF16 differs from its FP32 by
0.0011. Machine readable summary: [`rocm-mobius-1-flash.json`](rocm-mobius-1-flash.json).

- **Date:** 2026-12-27.
- **Hardware:** one AMD Instinct MI325X (gfx942) per read.
- **Stack:** Python 3.12.16, PyTorch 2.12.0 for ROCm, Triton 3.7.0, FLA 0.5.2,
  causal-conv1d 1.7.0.
- **Reference:** each question alone as the row of its state and its own block,
  through Transformers' own Qwen3.5 layers and its PyTorch delta rule, on the
  package's weights and layout, in FP32 and in BF16.
- **Requests:** 606 of our own, with states of up to 9,727 tokens and up to 64
  questions. They are not published.
- **Runtime:** `Runtime.call("decisions", ...)` in process.

## Parity

A question's difference is the largest one over its options' probabilities,
against the reference in FP32. The FP32 read needs `TRITON_F32_DEFAULT=ieee`:
without it the delta rule's kernels multiply at a lower precision on this GPU.

| Read | Questions | Same decisions, FP32 | Largest difference, FP32 | Same decisions, BF16 | Mean difference, BF16 | Largest difference, BF16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One request at a time, state read once | 1,085 | 1,085 | 0.000009 | 1,083 | 0.00114 | 0.084 |
| Merged into shared forwards | 745 | 745 | 0.000018 | 745 | 0.00112 | 0.027 |
| Every question alone as its full row | 1,085 | 1,085 | 0.000013 | 1,085 | 0.00108 | 0.037 |
| Transformers' own BF16 | 1,085 |  |  | 1,085 | 0.00112 | 0.067 |

Asked again in the opposite order, every answer has the same bits.

Under load, requests share forwards. In FP32 that moves no answer by more than
0.000026 (800 mixed requests from 8 clients, 1,959 answers asked again alone).
FP8 rounds differently in a shared forward: 856 such answers moved by 0.011 on
average, 99% of them by less than 0.12, one by 0.34; the worst of an earlier
run was 0.45.

## The formats

The same 49,971 questions of our own, 64 requests in flight, each format
against BF16.

| Format | Accuracy | Change, points (SE) | Mean change of a probability | Weights on disk, GiB |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 93.57 |  |  | 14.8 |
| FP8 | 93.55 | -0.02 (0.03) | 0.0059 | 8.4 |
| INT4 | 93.48 | -0.10 (0.04) | 0.0110 | 5.5 |

## The extensions

Each type's answers against its reference code, on requests of our own with
core questions beside them. The FP32 column is the largest difference of any
branch or word. The others are mean differences of a branch or word from FP32:
served, and the reference code's own in the same format. No core answer moves
by a bit when extension questions join a request.

| Type | Requests | BF16: served / reference code | FP8: served / reference code | INT4: served / reference code | FP32, largest |
| --- | ---: | ---: | ---: | ---: | ---: |
| Extract | 192 | 0.000000 / 0.000000 | 0.000000 / 0.000000 | 0.000000 / 0.000000 | 0.000000 |
| Extract, by word | 192 | 0.000034 / 0.000035 | 0.000196 / 0.000198 | 0.000508 / 0.000506 | 0.000002 |
| Span | 192 | 0.000277 / 0.000267 | 0.0015 / 0.0016 | 0.0029 / 0.0029 | 0.000005 |
| Span, by word | 192 | 0.000163 / 0.000167 | 0.000916 / 0.000933 | 0.0017 / 0.0016 | 0.000009 |
| Verify | 192 | 0.000769 / 0.000768 | 0.0057 / 0.0053 | 0.0087 / 0.0089 | 0.000008 |
| Verify, by word | 192 | 0.000839 / 0.000849 | 0.0067 / 0.0060 | 0.0100 / 0.0101 | 0.000003 |
| Relation | 192 | 0.0012 / 0.0012 | 0.0078 / 0.0082 | 0.0141 / 0.0141 | 0.000006 |
| Box | 48 | 0.0128 / 0.0130 | 0.0307 / 0.0317 | 0.0483 / 0.0479 | 0.000057 |
| Track | 12 | 0.0055 / 0.0055 | 0.0103 / 0.0103 | 0.0141 / 0.0140 | 0.000072 |

## Speed

One request at a time, request in to answers out, a state of 2,000 tokens that
no request shares, p50 in milliseconds. The state is read once a request.

| Questions | BF16 | FP8 | INT4 |
| --- | ---: | ---: | ---: |
| 1 | 102 | 70 | 103 |
| 8 | 128 | 92 | 129 |
| 64 | 309 | 222 | 309 |

FP8 with 64 questions is the median of seven calls from the run with long lists
below, the number the model card gives. This table's own bench, forty calls,
reads 226.

With extension questions, images and videos:

| Request | BF16 | FP8 | INT4 |
| --- | ---: | ---: | ---: |
| core 1 | 102 | 71 | 104 |
| core 8 | 126 | 92 | 129 |
| core 64 | 305 | 223 | 308 |
| core 8 + verify | 157 | 119 | 166 |
| core 8 + 1 relation pair | 191 | 144 | 200 |
| core 8 + 1 extract | 251 | 185 | 254 |
| core 8 + 16 relation pairs | 233 | 174 | 238 |
| core 8 + 4 extracts | 258 | 191 | 262 |
| core 8 + a span of 4 labels | 259 | 192 | 263 |
| core 8 + all of these | 365 | 273 | 368 |
| verify alone | 131 | 96 | 138 |
| image, core 1 | 163 | 138 | 166 |
| image, core 1 + 1 box | 195 | 166 | 204 |
| image, core 1 + 4 boxes | 208 | 176 | 217 |
| video 16 s, 1 track | 408 | 354 | 410 |
| video 16 s, 4 tracks | 466 | 401 | 469 |
| core 128 | 430 | 314 | 433 |
| core 1024 | 2991 | 2173 | 2993 |

## Long lists

FP8, the same text of 2,000 tokens, one request at a time, the median of seven
calls. A forward holds up to 256 questions here, so a longer list reads the
text again. All 4,096 questions are answered.

| Questions | Time, ms | The text is read |
| ---: | ---: | ---: |
| 64 | 222 | once |
| 256 | 556 | once |
| 1,024 | 2,092 | 4 times |
| 4,096 | 8,307 | 15 times |

## Many questions in one request

A question's accuracy among others of its kind, on the same questions. Up to 64
are listed in front of the state, more are not.

| Questions in the request | BF16 | FP8 |
| --- | ---: | ---: |
| 1 | 93.52 | 93.53 |
| 8 | 93.47 | 93.43 |
| 64 | 93.38 | 93.37 |
