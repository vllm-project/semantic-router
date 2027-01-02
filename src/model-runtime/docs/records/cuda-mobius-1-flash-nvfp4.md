# MOBIUS-1 Flash in NVFP4 on DGX Spark (GB10)

`vllm-sr/mobius-1-flash-NVFP4` against mobius-1-flash in BF16, with the INT4 and
FP8 packages beside it. It answers 96.3% of 14,031 text questions as BF16 does
(INT4 97.3%) at nearly the same accuracy (82.32% against 82.42%), and is the
fastest of the four on this GPU: 1.2 to 1.6 times INT4 from 2,000 tokens on. Its
one clear loss is Span on names, 0.012 of F1.

- **Date:** 2026-12-30.
- **Hardware:** one DGX Spark (GB10), compute capability 12.1.
- **Runtime:** `main` at `74479388c`, PyTorch 2.14.1 (CUDA 13.0), Triton 3.8.0,
  FLA 0.5.2, default engine options.
- **Packages:** NVFP4 `48bf3e571d46`, BF16 `4b60ab29d4ad`, FP8 `1605cd405eba`,
  INT4 `b361f50b757a`. The accuracy, speed and memory numbers were measured on
  the weights of `2bdc07bd5de8`; `48bf3e571d46` changes only `README.md`,
  `PARITY.json`, `MODEL_MANIFEST.json` and the `member` name in
  `decision_config.json`, and its weights are the same.
- **Recipe:** 200 projections of the language model with FP4 weights and inputs
  (`nvfp4-pack-quantized`), rounded with GPTQ on 512 text requests of
  tasksource's train split, only rows marked for commercial use. 62 more
  requests (long texts, 200 questions, extensions, an image, a PDF, a video)
  only help to set the largest input a layer accepts: twice the largest one
  seen. The embedding, the norms, the readout, the linear attention's
  `in_proj_a` and `in_proj_b`, the vision modules and the six extensions are as
  published.

## Core questions

Changed counts the answers whose top choice is not BF16's.

| | NVFP4 | INT4 | BF16 |
| --- | ---: | ---: | ---: |
| Accuracy, 14,031 requests of the [tasksource test split](https://huggingface.co/datasets/tasksource/tasksource-jev-typed-decisions) | 82.32% | 82.35% | 82.42% |
| Same answer as BF16 on them | 96.27% | 97.26% | |
| Changed | 524 | 385 | |
| Same answer as BF16, mean of 44 datasets, 870 requests (95% interval) | 94.1% (92.6 to 95.6) | 97.1% (95.9 to 98.1) | |
| Same answer as BF16, mean of 43 datasets, 860 other requests, asked once, after the recipe was final | 95.3% (94.0 to 96.5) | 96.9% (95.8 to 97.9) | |
| [Decision Bench](https://decisionbench.ai) bench-v4, right of 1,071 | 990 | | 996 |

Decision Bench ran with its own harness against a local server. The difference
is -0.56 points (95% interval -1.31 to +0.19); all 122 questions with an image
are right in both.

## The extensions

Development sets, not the model card's test sets. An empty cell was not measured.

| | NVFP4 | INT4 | BF16 |
| --- | ---: | ---: | ---: |
| Extract, value exactly right, 1,018 generated documents | 1.000 | | 1.000 |
| Extract, the same, 87 excerpts of real financial reports, averaged by excerpt | 0.956 | | 0.971 |
| Span, F1 with label and both ends exact, names | 0.751 | 0.764 | 0.763 |
| Span, the same, personal data | 0.820 | 0.828 | 0.828 |
| Verify, F1 at finding unsupported answers | 0.901 | | 0.901 |
| Verify, F1 at marking the unsupported sentences | 0.781 | | 0.785 |
| Relation, micro-F1 over pairs, 96 relations | 0.787 | | 0.791 |
| Box, share with IoU 0.5 or more, 3,000 requests | 0.939 | | 0.941 |
| Track, the same, one moment a second, 96 clips | 0.872 | | 0.867 |
| Track, two moments a second | 0.866 | | 0.867 |

## Speed

Median ms of seven calls, one request at a time, the mean of two rounds.

| Request | NVFP4 | INT4 | FP8 | BF16 |
| --- | ---: | ---: | ---: | ---: |
| 1 question, 300 tokens | 112 | 319 | 210 | 205 |
| 1 question, 2,000 tokens | 696 | 1,118 | 1,205 | 1,022 |
| 8 questions, 2,000 tokens | 926 | 1,450 | 1,599 | 1,357 |
| 64 questions, 2,000 tokens | 2,660 | 3,706 | 4,393 | 3,635 |
| 256 questions, 2,000 tokens | 7,749 | 9,852 | 11,845 | 9,682 |
| 1 question, 6,000 tokens | 2,002 | 2,940 | 3,435 | 2,928 |
| 1 question, 25,000 tokens | 10,381 | 12,781 | 15,471 | 12,664 |

The runtime runs FP8 in another way on compute capability 12.1 than on other
GPUs, so the order can differ there.

## Device memory

GiB, with the vision modules and all six extensions loaded.

| | NVFP4 | INT4 | FP8 | BF16 |
| --- | ---: | ---: | ---: | ---: |
| Loaded | 7.3 | 7.7 | 10.1 | 16.6 |
| Peak, 256 questions about 2,000 tokens | 12.4 | 12.8 | 15.4 | 21.6 |

## Under load

200 requests from 8 clients, none failed. Against the same requests asked alone,
NVFP4's probabilities move by 0.019 on average (0.25 at most) and 4 answers
change their top choice; BF16's move by 0.0015 and none changes. A
request of 300 questions is answered whole.

## Reference answers

None are recorded, so the self-check reports `unverified` and the model serves.
The answers move more between software stacks than the check allows (0.02).
Against PyTorch 2.14.1 (CUDA 13.0, Triton 3.8.0), one of the three reference
questions moves from 0.599 to 0.544 in the CUDA image (PyTorch 2.10.0, CUDA 12.8,
Triton 3.6.0), where BF16 answers 0.501. With a reference from either stack, the
other would refuse to load. INT4 moves by 0.006 on the same question. The FP4
product is not the cause: 24 products of four layers have the same bits in both.

1,500 of the 14,031 tasksource requests, drawn at random, in both:

| | PyTorch 2.10.0 (CUDA image) | PyTorch 2.14.1 | BF16, 2.14.1 |
| --- | ---: | ---: | ---: |
| Accuracy | 83.13% | 83.33% | 83.13% |
| Same answer as BF16 | 95.87% | 96.20% | |

The two stacks give the same answer to 97.2%; a probability moves by more than
0.02 in 32% of the requests. This run used the image's build of 2026-12-22 with
this runtime's code mounted.

`registry/kernel_choices.json` holds the FLA kernel choices for `cuda:sm_121`,
recorded over 129 requests of every kind on `main` at `f8a595d1a`.

## Not measured

Any GPU other than GB10, and core questions on videos and PDFs.
