# CPU encoder accuracy

## Summary

The default encoder path closely tracks FP32 eager overall: **13,504/13,516
primary predictions agree (99.91%)** across four models. Of the 12 changed
predictions, seven improve, four regress and one remains incorrect. Most task
accuracies are unchanged; the largest decrease is 0.234 percentage points and
the largest increase is 0.571 percentage points on the sampled cohorts.

## Scope and method

Measured on 2026-11-25 on **AArch64 Neoverse V2 only**, with PyTorch
**2.14.1+cpu**.

Only two configurations were evaluated:

- **Original FP32 eager:** the reference forward using the original FP32 weights.
- **Default:** omitted encoder options, resolving to BF16 encoder autocast and
  chunk-region Inductor compilation with freezing.

Both paths used the same weights, with alternating execution order per example
and result caching disabled. This was direct-model evaluation of the default
encoder path against FP32 eager, not an HTTP/Router or latency test.
Automatic compilation is restricted to compatible native AArch64 CPU encoders
with a CPU-only torch build and the required compiler features. These results
do not qualify other compatible custom checkpoints or AArch64 CUDA builds.

All model names below are under `vllm-sr/`; `pico-380m` and `pico-150m` abbreviate
the corresponding `vela3.1-pico-*` names in the results tables.

| Model | Pinned revision |
| --- | --- |
| vela3-fast | `7cbefd4b92b57234bd0ffb9872451e81abcdac79` |
| vela3.1-fast | `0ed6ed301fbbf0c312f11a13ad17e3a6f8887262` |
| vela3.1-pico-380m | `a79cbf66ee09245ef8f40f66afa9bcbd57ccf5a5` |
| vela3.1-pico-150m | `dad77ad7a83c884b3e608a58c13cf25beba00803` |

Dataset: `vllm-sr/router-signal-suite`, revision
`fa08b2a642df30955ad2ad2206d74050c7f12b5c`. Each model received the same **3,379
examples** (13,516 paired examples / 27,032 mode evaluations in total):

No thresholds were fitted or changed. Domain uses threshold 0.41 with `other`
fallback; jailbreak uses 0.88 and PII presence 0.18. Other primary task metrics
use exact-label argmax.

## Primary task accuracy

Values are percentages, **FP32 eager → default BF16 compiled**.

| Task | Rows/model | vela3-fast | vela3.1-fast | pico-380m | pico-150m |
| --- | ---: | ---: | ---: | ---: | ---: |
| Domain | 715 | 60.140 → 60.140 | 58.462 → 58.322 | 66.434 → 66.434 | 66.853 → 66.713 |
| Jailbreak | 857 | 73.862 → 73.862 | 75.029 → 75.029 | 83.664 → 83.781 | 78.763 → 78.763 |
| PII presence, held-out | 428 | 86.215 → 85.981 | 87.383 → 87.150 | 92.056 → 92.056 | 90.654 → 90.654 |
| Safety | 350 | 78.571 → 79.143 | 79.429 → 79.429 | 78.286 → 78.286 | 78.857 → 79.429 |
| Fact check | 200 | 69.000 → 69.000 | 72.000 → 72.000 | 83.000 → 83.000 | 84.500 → 84.500 |
| Modality, raw argmax | 250 | 89.200 → 89.200 | 86.400 → 86.400 | 76.400 → 76.400 | 81.200 → 81.200 |
| Feedback | 50 | 42.000 → 42.000 | 42.000 → 42.000 | 40.000 → 40.000 | 36.000 → 36.000 |
| PII presence, span-test cohort | 529 | 83.932 → 84.121 | 86.200 → 86.200 | 87.146 → 87.335 | 89.414 → 89.414 |

| Model | Changed predictions / 3,379 | Improved | Regressed | Both incorrect |
| --- | ---: | ---: | ---: | ---: |
| vela3-fast | 5 | 3 | 1 | 1 |
| vela3.1-fast | 2 | 0 | 2 | 0 |
| pico-380m | 2 | 2 | 0 | 0 |
| pico-150m | 3 | 2 | 1 | 0 |

## Sensitive spans and score-based metrics

The span cohort contains 569 annotated sensitive entities and 7,724 sensitive
characters. Exact span F1 matches type/start/end for the existing nine sensitive
types; character recall measures coverage by any sensitive-labelled span.
Annotation completeness and type conventions limit absolute cross-source scores.

| Model | Exact span F1, FP32 → default | Sensitive character recall | Fully covered gold entities | Changed span rows |
| --- | ---: | ---: | ---: | ---: |
| vela3-fast | 0.398940 → 0.399471 | 0.890212 → 0.891119 | 442 → 443 | 18 |
| vela3.1-fast | 0.454545 → 0.451522 | 0.917271 → 0.914940 | 477 → 476 | 11 |
| pico-380m | 0.480499 → 0.479313 | 0.880891 → 0.880761 | 458 → 457 | 6 |
| pico-150m | 0.511811 → 0.513790 | 0.875842 → 0.878949 | 473 → 474 | 3 |

The unchanged upstream scorer also evaluated all selected predictions, with
zero missing-row intersections and 2,000 paired group-bootstrap draws. Its
score-based metrics are distinct from fixed-threshold accuracy. Mean PII AUC
over the two mixed-label held-out sources (Kaggle Essays and PII Prompts) is:

| Model | FP32 | Default | Paired delta [95% bootstrap CI] |
| --- | ---: | ---: | ---: |
| vela3-fast | 0.9696 | 0.9667 | -0.0029 [-0.0103, +0.0005] |
| vela3.1-fast | 0.9834 | 0.9680 | -0.0154 [-0.0496, +0.0003] |
| pico-380m | 0.9585 | 0.9586 | +0.0001 [0.0000, +0.0006] |
| pico-150m | 0.9654 | 0.9654 | 0.0000 [0.0000, 0.0000] |
