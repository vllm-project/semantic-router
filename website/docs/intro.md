---
title: What is vLLM Semantic Router?
sidebar_label: What is vLLM-SR?
sidebar_position: 1
description: vLLM Semantic Router is an open, programmable decision layer that puts one stable model API in front of many models and routes each call by policy.
---

import ThemedImage from '@theme/ThemedImage';

# What is vLLM Semantic Router?

<div className="docs-intro-brand">
  <ThemedImage
    className="docs-intro-brand__logo"
    alt="vLLM Semantic Router"
    sources={{
      light: '/img/vllm-sr-logo.light.png',
      dark: '/img/vllm-sr-logo.white.png',
    }}
  />
  <p className="docs-intro-brand__tagline">An open, programmable <strong>decision layer</strong> for models and compute.</p>
</div>

vLLM Semantic Router (vLLM-SR) gives your agents and applications one stable
model API, OpenAI- or Anthropic-compatible, and decides which model answers
each call. You change models and routing policy in one place, without
rewriting each harness or app.

- **Route each call:** a fast local model for one call, a specialist, a longer
  context or a stronger model for the next.
- **Decide with a model:** a small decision model answers the policy's
  questions about each request, such as how hard it is or what it is about.
- **Serve decisions directly:** applications can ask the decision model
  themselves, through the [System One](./system-one/get-started/overview.md) API.

## Two ways to run it

| Mode | What it does | Start with |
| --- | --- | --- |
| **Router mode** | Serves the model API, routes every request to the models you connect, and runs the Dashboard. | `vllm-sr serve --recipe <recipe>` |
| **Engine mode** | Serves a decision model on its own, for applications that ask it typed questions. | `vllm-sr serve <model> --engine` |

## How a request is routed

An **entrypoint**, such as `vllm-sr/auto`, selects a **recipe**. The recipe's
**signals** read the request: its intent, difficulty, context, modality,
identity and risk. A **decision** matches those signals and picks the models;
an **algorithm** chooses among them or runs a bounded multi-model workflow;
**plugins** add prompts, retrieval, caching or safety checks to the route.
[Concepts](./overview/semantic-router-overview.md) explains each part.

| Part | Owns |
| --- | --- |
| **Agent harness** | The agent loop, tool execution and task state |
| **Semantic Router** | Per-call policy and bounded model collaboration |
| **Model runtime** | The Router's own decision and embedding models |
| **Inference platforms** | Chat backends, with their placement, batching and capacity |

## Get started

1. [Install](./installation/installation.md) the `vllm-sr` CLI.
2. [Quickstart: Router mode](./installation/quickstart.md): start from a
   routing recipe and send a routed request.
3. [Connect your agent](./installation/agent-harness.md): Claude Code, Codex
   and five more harnesses, one command each.
4. [Quickstart: Engine mode](./model-runtime/get-started/quickstart.md): serve
   a decision model and ask it a question.
5. [Next steps](./installation/next-steps.md): configure, deploy and operate.

vLLM Semantic Router is open source under the Apache 2.0 license. See the
[contributing guide](https://github.com/vllm-project/semantic-router/blob/main/CONTRIBUTING.md)
to propose a change or join the community.
