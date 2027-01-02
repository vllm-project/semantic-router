---
title: vLLM engine
sidebar_label: vLLM engine
sidebar_position: 7
description: Run a Decision 2.0 backbone through vLLM's pooling runner on a CUDA or ROCm gfx942 GPU.
---

# vLLM engine

The optional `vllm` engine runs a Decision 2.0 model's decoder backbone through
vLLM's pooling runner, inside the model runtime's process. The family's readout
stays the runtime's own, so requests and answers keep the same shape. Router
images don't include vLLM, and `--engine auto` never picks it, so you choose it
by name.

## When to use it

Choose it for a busy GPU deployment whose requests carry few questions each. On
one NVIDIA H200, with one question per request and 16 or 64 concurrent clients,
it answered 1.1 to 2.9 times as many requests per second as `native` on
Decision 2.0. Its throughput on ROCm has no record yet.

Keep `native` for one request at a time, for requests with many questions
(`native` shares their context), and where answers must match `native` exactly.
On a 400-question MMLU-Pro panel the vllm engine changed 1 to 5 choices per
model, and the probabilities differ even where the choice agrees. Batch
invariance was not measured.

## Supported models

| Model | Backbone |
| --- | --- |
| [Kai-0.6B](../supported-models/decision-2/kai-0-6b.md) | Qwen3 |
| [Eos-0.8B](../supported-models/decision-2/eos-0-8b.md), [Sol-2B](../supported-models/decision-2/sol-2b.md), [Nox-4B](../supported-models/decision-2/nox-4b.md), [Lux-9B](../supported-models/decision-2/lux-9b.md) | Qwen3.5 |
| [Vega-27B](../supported-models/decision-2/vega-27b.md) | Qwen3.5 with LoRA |

The engine refuses every other model at load: encoders, image towers, gated
adapters and quantized checkpoints.

It runs on one CUDA GPU or one ROCm gfx942 GPU (AMD Instinct MI300X, MI325X) and
refuses other devices. On ROCm, Kai-0.6B and Eos-0.8B were checked on one MI300X,
where each matched its three golden answers.

## Install and serve

vLLM pins its own PyTorch, so install the `vllm` extra in its own environment:

```bash
pip install "./src/model-runtime[vllm]"
vllm-srun serve vllm-sr/Decision-2.0-Kai-0.6B --engine vllm --device cuda:0 --port 8100
```

On ROCm gfx942, first install the ROCm build of vLLM and its matching PyTorch
build in that environment, because the extra alone installs vLLM's default CUDA
build. Then install the extra and serve with `--device rocm:0`. The MI300X check
used vLLM 0.35.0+rocm101 and PyTorch 2.13.0+rocm10.1.0. Eos-0.8B also needs FLA
0.5.2 for its recorded kernel choices.

- **Memory:** the engine takes the memory that placement estimates for the model,
  about 4.2 GiB for Kai-0.6B, for the weights and vLLM's cache. The rest of the
  GPU stays free for other models.
- **First start:** vLLM compiles the backbone and caches the result per GPU
  under `VLLM_CACHE_ROOT` (default `~/.cache/vllm`); later starts reuse it.
- **Shared context:** off. The engine runs padded rows only, and
  `--enable-shared-context` fails at startup.

## MOBIUS-1 with `vllm serve`

`vllm serve` can also run [MOBIUS-1](../supported-models/mobius/mobius-1.md) and
[MOBIUS-1 Flash](../supported-models/mobius/mobius-1-flash.md) themselves, without
the model runtime's server. Install this package in the environment of vLLM
0.36.0. vLLM finds the plugin in it and answers on its own `/v1/systemone` and
`/v1/decisions`:

```bash
pip install ./src/model-runtime
vllm serve vllm-sr/mobius-1-flash
```

| | MOBIUS-1 | MOBIUS-1 Flash |
| --- | --- | --- |
| Packages | BF16 | BF16, FP8 and INT4 |
| vLLM | 0.36.0 | 0.36 or later |
| Checked on | one NVIDIA GB10 and one MI300X, with vLLM's Triton attention | one MI300X, and BF16 and FP8 on one NVIDIA GB10 |

- **Questions:** `choice`, `noul` and `score`. `/v1/systemone` takes up to 4,096 a
  request, as the model runtime does, and `/v1/decisions` up to 200, vLLM's own
  limit; a [long list can cost accuracy](../supported-models/mobius/many-questions.md).
  It has no images, videos or extension types such as `box` and `span`; ask the model
  runtime for those. One question that is not valid refuses the whole request.
- **Confidence:** an answer's `confidence` is the chosen option's probability, vLLM's
  rule for its decision models. The model runtime rescales it so that an even split is
  0, so a threshold does not carry over.
- **Length:** up to 65,536 tokens, one of them for the answer. vLLM reserves memory
  for the longest prompt, so set `--max-model-len` no higher than you need; MOBIUS-1's
  weights alone take 50 GiB. If a request has at most 128 questions
  (MOBIUS-1) or 64 (Flash), the prompt also lists them. A list that would not fit is
  left out, so with a low limit the answers to a long request can differ from the
  runtime's.
- **GPU:** one.
- **Speed:** vLLM 0.36.0 turns its prefix cache off for MOBIUS-1 Flash without
  FlashInfer's kernels, so on AMD GPUs every question reads the state again. The model
  runtime shares one reading among many questions and was faster on one MI300X. A Flash
  request of 4,096 questions behind about 7,000 tokens took 10 minutes on one NVIDIA
  GB10. It would take longer on an MI300X, so use the model runtime for long lists on AMD
  GPUs.

## Records

- [Answers against native](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/cuda-decision2-vllm-parity.md): on one
  H200, 1 to 5 of 400 MMLU-Pro choices change, and a rerun is identical.
- [Speed against native](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/cuda-decision2-vllm-performance.md): on
  one H200, one request, many questions per request, and 1 to 64 concurrent clients.
- [MOBIUS-1 Flash with `vllm serve`](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/rocm-mobius-1-flash-vllm.md):
  answers and speed against the model runtime on one MI300X, and [answers on one NVIDIA GB10](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/cuda-mobius-1-flash-vllm.md).
- [MOBIUS-1 with `vllm serve`](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/cuda-mobius-1-vllm.md):
  answers and speed against the model runtime on one NVIDIA GB10.
