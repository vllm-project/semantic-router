---
title: Next steps
sidebar_label: Next steps
sidebar_position: 5
description: Where to go after the quickstarts, by goal, from shaping routing policy to deploying, securing and operating vLLM Semantic Router.
---

# Next steps

You have a Router serving `vllm-sr/auto`, and maybe a decision model of your
own. Pick the next step by what you want to do.

## Shape how requests are routed

- [Entrypoints and recipes](../tutorials/global/entrypoints-and-recipes.md):
  publish model names and the policy behind each one.
- [Signals](../tutorials/signal/overview.md), [decisions](../tutorials/decision/overview.md)
  and [algorithms](../tutorials/algorithm/overview.md): what a recipe reads,
  how it decides, and how it picks or combines models.
- [Plugins](../tutorials/plugin/overview.md): prompts, retrieval, caching,
  masking and safety checks on a route.
- [System One](../system-one/get-started/overview.md): ask the decision model
  questions of your own.

## Configure models and the Router

- [Configuration](configuration.md): the configuration file, section by
  section.
- [Models](model-configuration.md): providers, backends, limits, timeouts and
  fallback.
- [Choose a decision model](../model-runtime/get-started/choose-a-model.md):
  sizes, hardware and accuracy.

## Deploy

- [Choose a deployment](deployment-options.md): Docker, Kubernetes, and
  gateway modes.
- [Kubernetes operator](k8s/operator.md) and [gateways](k8s/gateways.md).
- Hardware: [AMD ROCm](amd-rocm.md), [NVIDIA CUDA](nvidia-cuda.md),
  [AMD AI PC](amd-ai-pc.md) and [Ascend NPU](ascend-npu.md).

## Operate

- [Security hardening](security-hardening.md): keys, identities and what
  each client may see.
- [API and observability](../tutorials/global/api-and-observability.md):
  metrics, traces, Router Replay and spend budgets.
- [Upgrade and rollback](upgrade-rollback.md).
- [Troubleshooting](../troubleshooting/common-errors.md) and the
  [FAQ](../faq.md).

## Connect agents

- [Router settings for agent harnesses](agent-harness-router.md) and the
  [`vllm-sr connect` reference](agent-harness-connect.md).
- [Install with an agent](agent.md): let a coding agent install and operate
  the Router.

## Measure and improve

- [Benchmarking](../benchmarking/overview.md): measure quality, latency and
  cost before you change a recipe.

Questions and ideas are welcome in
[GitHub Discussions](https://github.com/vllm-project/semantic-router/discussions).
