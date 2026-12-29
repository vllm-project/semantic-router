# mobius family: thousands of questions a request on AMD Instinct MI300X and MI325X

A MOBIUS-1 request took at most 128 questions, so asking 1,024 about one input meant eight requests that each read
it again. A request now takes 4,096. On one MI300X, 1,024 questions about a 2,000-token text take 5.0 seconds
instead of 19.3 seconds in BF16 and 3.1 seconds instead of 15.7 seconds in FP8, and a request of a few
questions is 1.3 to 1.6 times as fast as it was.

Raising the limit was not enough: before these changes one request of 1,024 questions, with the limit lifted, took
43 s, more than eight requests of 128 (19.3 s). It spent 31.5 s tokenizing on the CPU and 11.4 s on the GPU.

What changed:

1. **The state is tokenized once** (`families/mobius/prompt.py`, `PromptEncoder.rows`). Every question's row was
   rendered and tokenized whole, its state included, so planning grew with questions times state: 1.1 s for a request
   of 128 questions, while the GPU waited. Planning 1,024 questions now takes 25 ms.
2. **A long request runs in several forwards that encode its state once** (`LoadedModel.context_split`,
   `engines/native/contexts.py`). The first forward keeps the state's keys and values, and the others branch their
   questions from them. A forward stays within `max_num_batched_tokens`, and other requests run in between.
3. **Attention reads a state's keys in place** (`accel/triton_branch_attention.py`). The variable-length kernel needs
   one run of keys per question, so each layer copied the state once per question. The new kernel takes a work list,
   and a layer's attention is one launch.
4. **Less work per token on gfx942:** the norms between two blocks in one kernel (`accel/triton_sandwich.py`), FP8
   inputs quantized as they are written, wide BF16 products with their weights transposed
   (`accel/transposed_linear.py`), and a last layer that computes only the rows that are read.
5. **A request of more than 128 questions does not list them in front of its state** (below).

- **Date:** 2026-12-24 and 25.
- **Hardware:** one GPU per worker. MI300X (gfx942, 192 GB): single-GPU machines with nothing else on the GPU. MI325X
  (gfx942, 256 GB): one GPU of a node whose other GPUs and CPUs other jobs were using.
- **Stack:** Python 3.12.14, PyTorch 2.13.0 for ROCm, Triton 3.8.0, tokenizers 0.23.2.
- **Packages:** `vllm-sr/mobius-1` at `e17c4ecd` (BF16) and `vllm-sr/mobius-1-FP8` at `0e5daa35` (FP8).
- **Before:** `main` at `5efacb3b`, `max_num_seqs` 64. **After:** this change, `max_num_seqs` 1,024. Both with
  `max_num_batched_tokens` 16,384 and no result cache.
- **Load:** over HTTP on the same machine. One ask is a new text of about 2,000 tokens and N questions of about 51
  tokens each: 46% Noul, 45% Choice of 3 options, 10% Score of 4 levels. No user data. Before, an ask of more than 128
  questions is sent as requests of 128, all at once, and ends with the last answer.

## One ask at a time

### MI300X, BF16

| Questions | p50 before | p50 after | Faster | Questions/s before | Questions/s after |
| --- | --- | --- | --- | --- | --- |
| 1 | 240 ms | 185 ms | 1.3x | 4 | 5 |
| 8 | 330 ms | 232 ms | 1.4x | 24 | 35 |
| 32 | 695 ms | 388 ms | 1.8x | 46 | 83 |
| 64 | 1.2 s | 593 ms | 2.1x | 51 | 108 |
| 128 | 2.4 s | 967 ms | 2.5x | 52 | 132 |
| 256 | 4.9 s | 1.4 s | 3.5x | 52 | 184 |
| 512 | 9.7 s | 2.6 s | 3.8x | 53 | 199 |
| 1,024 | 19.3 s | 5.0 s | 3.9x | 53 | 204 |
| 2,048 | 38.3 s | 9.9 s | 3.9x | 53 | 206 |
| 4,096 | — | 19.8 s | — | — | 207 |

### MI300X, FP8

| Questions | p50 before | p50 after | Faster | Questions/s before | Questions/s after |
| --- | --- | --- | --- | --- | --- |
| 1 | 171 ms | 123 ms | 1.4x | 6 | 8 |
| 8 | 240 ms | 150 ms | 1.6x | 33 | 53 |
| 32 | 541 ms | 243 ms | 2.2x | 59 | 132 |
| 64 | 997 ms | 371 ms | 2.7x | 64 | 172 |
| 128 | 2.0 s | 619 ms | 3.3x | 63 | 207 |
| 256 | 4.0 s | 850 ms | 4.7x | 64 | 301 |
| 512 | 7.9 s | 1.6 s | 5.0x | 64 | 321 |
| 1,024 | 15.7 s | 3.1 s | 5.1x | 65 | 330 |
| 2,048 | 31.7 s | 6.1 s | 5.2x | 65 | 335 |
| 4,096 | — | 12.2 s | — | — | 336 |

### MI325X, BF16

| Questions | p50 before | p50 after | Faster | Questions/s before | Questions/s after |
| --- | --- | --- | --- | --- | --- |
| 1 | 211 ms | 157 ms | 1.3x | 5 | 6 |
| 8 | 282 ms | 195 ms | 1.4x | 28 | 41 |
| 64 | 971 ms | 497 ms | 2.0x | 66 | 129 |
| 128 | 1.9 s | 808 ms | 2.4x | 67 | 158 |
| 1,024 | 14.8 s | 4.1 s | 3.6x | 69 | 247 |
| 2,048 | 30.2 s | 8.2 s | 3.7x | 68 | 249 |

### MI325X, FP8

| Questions | p50 before | p50 after | Faster | Questions/s before | Questions/s after |
| --- | --- | --- | --- | --- | --- |
| 1 | 145 ms | 107 ms | 1.4x | 7 | 9 |
| 8 | 197 ms | 132 ms | 1.5x | 40 | 60 |
| 64 | 771 ms | 322 ms | 2.4x | 82 | 198 |
| 128 | 1.5 s | 542 ms | 2.8x | 85 | 236 |
| 1,024 | 11.8 s | 2.7 s | 4.4x | 86 | 379 |
| 2,048 | 24.2 s | 5.3 s | 4.5x | 84 | 384 |

## Four asks at a time

### MI300X, BF16

| Questions | p50 before | p50 after | Questions/s before | Questions/s after | Throughput |
| --- | --- | --- | --- | --- | --- |
| 5 | 1.1 s | 809 ms | 18 | 25 | 1.3x |
| 128 | 9.7 s | 3.9 s | 49 | 132 | 2.7x |
| 1,024 | 73.4 s | 19.9 s | 47 | 205 | 4.4x |

### MI300X, FP8

| Questions | p50 before | p50 after | Questions/s before | Questions/s after | Throughput |
| --- | --- | --- | --- | --- | --- |
| 5 | 758 ms | 517 ms | 26 | 39 | 1.5x |
| 128 | 8.6 s | 2.5 s | 58 | 207 | 3.6x |
| 1,024 | 62.4 s | 12.2 s | 53 | 324 | 6.1x |

### MI325X, BF16

| Questions | p50 before | p50 after | Questions/s before | Questions/s after | Throughput |
| --- | --- | --- | --- | --- | --- |
| 5 | 904 ms | 679 ms | 22 | 29 | 1.3x |
| 1,024 | 59.0 s | 16.6 s | 61 | 227 | 3.7x |

### MI325X, FP8

| Questions | p50 before | p50 after | Questions/s before | Questions/s after | Throughput |
| --- | --- | --- | --- | --- | --- |
| 5 | 629 ms | 444 ms | 32 | 45 | 1.4x |
| 1,024 | 45.9 s | 10.6 s | 75 | 386 | 5.1x |

## Where the time went

An ask of 1,024 questions on one MI300X, BF16, from the family's own timings:

| | Before: 8 requests of 128 | After: one request |
| --- | --- | --- |
| Tokens the GPU reads | 83,400 | 54,400 |
| Planning on the CPU | 8.9 s | 0.03 s |
| Forwards on the GPU | 10.9 s | 4.8 s |
| Tokens a second in the forwards | 7,600 | 11,300 |
| GPU busy during the ask | 48% | 99% |

Before, the state was read eight times, each time with a list of 128 questions in front of it. In FP8 the GPU was busy
38% of an ask of 1,024 questions and is now busy 98%.

By kernel, one request of 1,024 questions in BF16, from the PyTorch profiler (before: with the limit lifted, one
forward of 70,700 tokens; after: four forwards, 54,500 tokens, before the sandwich and transposed products):

| Kernels | Before | After |
| --- | --- | --- |
| Matrix products | 6.0 s | 4.5 s |
| Attention | 2.7 s | 0.27 s |
| Copies and gathers | 0.46 s | 0.01 s |
| Norms, gates and the rest | 0.67 s | 0.39 s |

Matrix products are now 87% of the GPU's time. The projections run at about 640 TFLOP/s in BF16 and 1,100 in FP8 at
these sizes, with the GPU at its 750 W power limit.

## Short requests beside a long one

One request of 1,024 questions always running, and beside it one request of five questions at a time, MI300X:

| | Short request p50 / p90 / longest | Long request p50 |
| --- | --- | --- |
| Before, BF16 | 1.6 s / 12.4 s / 16.8 s | 20.3 s |
| After, BF16 | 1.6 s / 1.7 s / 1.7 s | 5.8 s |
| Before, FP8 | 1.1 s / 10.7 s / 12.7 s | 16.4 s |
| After, FP8 | 997 ms / 1.0 s / 1.0 s | 3.6 s |

A short request waits for the forward in flight, so the token budget sets its latency. After, BF16:

| `max_num_batched_tokens` | Short request p50 / p90 | Long request p50 |
| --- | --- | --- |
| 4,096 | 543 ms / 551 ms | 7.3 s |
| 8,192 | 894 ms / 906 ms | 6.4 s |
| 16,384 | 1.6 s / 1.7 s | 5.8 s |
| 32,768 | 3.1 s / 3.1 s | 5.3 s |

## A realistic mix of small requests

The capacity benchmark of [`rocm-mobius-1-throughput.md`](rocm-mobius-1-throughput.md) (its synthetic mix, about five
questions a request, unchanged), one MI300X, BF16, 100 s steps:

| | Requests/s at 1 / 2 / 4 / 8 in flight | p50 / p90 / p99 at 8 |
| --- | --- | --- |
| Before | 3.61 / 3.16 / 3.31 / 3.58 | 2.0 / 3.2 / 3.8 s |
| After | 4.83 / 4.12 / 4.42 / 5.19 | 1.4 / 2.2 / 3.3 s |

## Accuracy

**The question list.** The model was trained to read a list of the request's questions in front of the state. In a
request of 1,024 questions the list is a quarter of the tokens, so it was measured on labelled tasks: 480 EU laws tagged with EuroVoc concepts (MultiEURLEX, yes/no), 103 long stories with
their four-option questions (QuALITY), and 300 items each of ten short-text sets (AG News, Banking77, BoolQ, CLINC150,
Emotion, LEDGAR, MMLU, 20 Newsgroups, SST-2, ToxicChat). BF16, the same questions in each row:

| Task | Questions | Asked alone | No list | A list of 1,024 | No list minus alone | No list minus the list |
| --- | --- | --- | --- | --- | --- | --- |
| EuroVoc tagging, yes/no | 7,380 | 84.4% | 84.6% | 77.6% | +0.1 ± 0.2 | +6.9 ± 0.3 |
| QuALITY, long stories | 1,877 | 92.7% | 92.5% | 91.4% | -0.2 ± 0.4 | +1.1 ± 0.5 |
| Ten short-text sets | 3,000 | 88.0% | 87.6% | 86.5% | -0.4 ± 0.3 | +1.1 ± 0.4 |

- **No list is as accurate as asking each question alone**, and more accurate than a list of 1,024. Of the ten short
  sets one differs from asking alone: Emotion, 66.0% against 71.3%. A list of 1,024 reads it at 67.3%.
- **Lists hurt yes/no tagging at every length measured, from 16 questions.** On a smaller sample of the EuroVoc task
  (2,474 questions), lists of 16, 32, 64, 128, 512, 1,024 and 2,048 questions read 78.7 to 79.4%, against 84.8% alone
  and 85.1% with none. The ranking of the answers holds (AUROC 0.96 to 0.98 throughout): with a list the model says yes
  less often, so fewer true labels pass 0.5. A list of 128, the longest a request
  still has, reads the three groups of the table at 78.5%, 92.5% and 86.8%. Requests of up to 128 questions keep their
  list, as released.

Two workloads that ask hundreds of questions of one state, with no list: the emotion of each message in a batch of
1,024 (69.3% right, against 68.1% one message a request) and 100 passages ranked for a claim (SciFact, 100 claims: nDCG@10
0.743, against 0.652 for BM25's order).

**The new kernels** round otherwise than the ones they replace. Against the release's own code, one request at a time, on
the 962 requests of the throughput record's set that load without a PDF reader, decisions that agree:

| Build | One request at a time | Eight in flight |
| --- | --- | --- |
| Before, BF16 | 3,107 / 3,117 | 3,110 / 3,117 |
| After, BF16 | 3,111 / 3,117 | 3,111 / 3,117 |
| Before, FP8 | 3,088 / 3,117 | 3,087 / 3,117 |
| After, FP8 | 3,091 / 3,117 | 3,092 / 3,117 |

FP8 differs from the BF16 release by its quantization, before and after alike. On the 12,257 labelled questions above,
without a list, old and new kernels read:

| Task | Precision | Before | After | Difference |
| --- | --- | --- | --- | --- |
| EuroVoc tagging, yes/no | BF16 | 84.58% | 84.58% | +0.00 ± 0.04 |
| EuroVoc tagging, yes/no | FP8 | 84.39% | 84.47% | +0.08 ± 0.07 |
| QuALITY, long stories | BF16 | 92.38% | 92.49% | +0.11 ± 0.08 |
| QuALITY, long stories | FP8 | 92.38% | 92.33% | -0.05 ± 0.26 |
| Ten short-text sets | BF16 | 87.63% | 87.60% | -0.03 ± 0.07 |
| Ten short-text sets | FP8 | 87.60% | 87.70% | +0.10 ± 0.12 |

**Extensions.** 200 texts with six relation, three extract and one span question each, 200 verify requests, and 60 drawn
pictures with three boxes each. Answers equal to the release's own code, an extract's text and every span to the
character:

| | Relation | Extract | Span | Verify | Box: IoU with the drawn box |
| --- | --- | --- | --- | --- | --- |
| Before, one at a time, BF16 | 1,197 / 1,200 | 559 / 600 | 167 / 200 | 200 / 200 | 0.984 |
| Before, eight in flight, BF16 | 1,199 / 1,200 | 562 / 600 | 169 / 200 | 200 / 200 | 0.984 |
| After, one at a time, BF16 | 1,198 / 1,200 | 566 / 600 | 159 / 200 | 200 / 200 | 0.984 |
| After, eight in flight, BF16 | 1,197 / 1,200 | 563 / 600 | 165 / 200 | 200 / 200 | 0.984 |
| Before, one at a time, FP8 | 1,192 / 1,200 | 462 / 600 | 105 / 200 | 199 / 200 | 0.983 |
| Before, eight in flight, FP8 | 1,188 / 1,200 | 458 / 600 | 97 / 200 | 199 / 200 | 0.983 |
| After, one at a time, FP8 | 1,191 / 1,200 | 474 / 600 | 103 / 200 | 199 / 200 | 0.983 |
| After, eight in flight, FP8 | 1,190 / 1,200 | 469 / 600 | 111 / 200 | 197 / 200 | 0.983 |

Extracted text and spans move by a word or a token with any rounding, before as after: the build before agrees with
itself on 571 of 600 extracts and 176 of 200 span answers when requests share forwards. So spans were also scored against
labels, on 1,500 sentences of Few-NERD's test set with its coarse types as labels (exact spans, micro F1):

| | Before | After | Difference, 95% interval |
| --- | --- | --- | --- |
| BF16 | 73.7 | 73.7 | -0.04 [-0.17, +0.08] |
| FP8 | 73.6 | 73.5 | -0.16 [-0.49, +0.15] |

## Memory

A kept state takes 53 KB a token. The engine keeps states up to a quarter of the free device memory and 8 GiB, and drops
the least recently used first. A request of 4,096 questions peaks at 64 GB of device memory in BF16, the same as one of
1,024, and one of 2,048 at 41 GB in FP8. Before, with the limit lifted, 1,024 questions peaked at 78 GB in BF16 and
55 GB in FP8.
