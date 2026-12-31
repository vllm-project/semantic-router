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

[Vega-27B](../supported-models/decision-2/vega-27b.md) has the same backbone
type but no record yet. The engine refuses every other model at load: encoders,
image towers, adapters, LoRA and quantized checkpoints.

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

## MOBIUS-1 Flash with `vllm serve`

`vllm serve` can also run
[MOBIUS-1 Flash](../supported-models/mobius/mobius-1-flash.md) itself, without
the model runtime's server. Install this package in the environment of vLLM 0.36
or later. vLLM finds the plugin in it and answers on its own `/v1/systemone`:

```bash
pip install ./src/model-runtime
vllm serve vllm-sr/mobius-1-flash
```

The FP8 and INT4 packages are served the same way.

- **Questions:** `choice`, `noul` and `score`, up to 64 a request. It has no
  images, videos or extension types such as `box` and `span`; ask the model
  runtime for those.
- **GPU:** one. Its record is from one MI300X.
- **Speed:** on AMD GPUs vLLM keeps no prefix cache for this model, so every
  question reads the state again. The model runtime reads it once a request and
  was faster on one MI300X.

## Records

- [Answers against native](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/cuda-decision2-vllm-parity.md): on one
  H200, 1 to 5 of 400 MMLU-Pro choices change, and a rerun is identical.
- [Speed against native](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/cuda-decision2-vllm-performance.md): on
  one H200, one request, many questions per request, and 1 to 64 concurrent clients.
- [MOBIUS-1 Flash with `vllm serve`](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/rocm-mobius-1-flash-vllm.md):
  answers and speed against the model runtime on one MI300X.
