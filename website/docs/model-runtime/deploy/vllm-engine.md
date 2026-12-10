---
title: vLLM engine
sidebar_label: vLLM engine
sidebar_position: 7
description: Run a Decision 2.0 backbone through vLLM's pooling runner on a CUDA GPU.
---

# vLLM engine

The optional `vllm` engine runs a Decision 2.0 model's decoder backbone through
vLLM's pooling runner, inside the model runtime's process. The family's readout
stays the runtime's own, so requests and answers keep the same shape. Router
images don't include vLLM, and `--engine auto` tries it only after `native`, so
you choose it by name.

## When to use it

Choose it for a busy CUDA deployment whose requests carry few questions each.
At 16 and 64 concurrent requests it answered 1.1 to 2.9 times as many
requests per second as `native` on Decision 2.0. Keep `native` for one
request at a time, for requests with many questions (`native` shares their
context), and where answers must match `native` exactly: the vllm engine
changes 1 to 5 of 400 choices.

## Supported models

| Model | Backbone |
| --- | --- |
| [Kai-0.6B](../supported-models/decision-2/kai-0-6b.md) | Qwen3 |
| [Eos-0.8B](../supported-models/decision-2/eos-0-8b.md), [Sol-2B](../supported-models/decision-2/sol-2b.md), [Nox-4B](../supported-models/decision-2/nox-4b.md), [Lux-9B](../supported-models/decision-2/lux-9b.md) | Qwen3.5 |

[Vega-27B](../supported-models/decision-2/vega-27b.md) has the same backbone
type but no record yet. The engine refuses every other model at load: encoders,
image towers, adapters, LoRA, quantized checkpoints and devices other than CUDA.

## Install and serve

vLLM pins its own PyTorch, so install the `vllm` extra in its own environment:

```bash
pip install "./src/model-runtime[vllm]"
vllm-srun serve vllm-sr/Decision-2.0-Kai-0.6B --engine vllm --device cuda:0 --port 8100
```

- **Memory:** the engine reserves half of the GPU's memory for the weights and
  vLLM's cache.
- **First start:** vLLM compiles the backbone and caches the result per GPU
  under `VLLM_CACHE_ROOT` (default `~/.cache/vllm`); later starts reuse it.
- **Shared context:** off. The engine runs padded rows only, and
  `--enable-shared-context` fails at startup.

## Records

- [Answers against native](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/cuda-decision2-vllm-parity.md): 1 to 5 of
  400 choices change, and a rerun is identical.
- [Speed against native](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/cuda-decision2-vllm-performance.md): one
  request, many questions per request, and 1 to 64 concurrent clients.
