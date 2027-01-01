---
title: 什么是 vLLM Semantic Router？
is_mtpe: false
sidebar_position: 1
sidebar_label: 什么是 vLLM-SR？
description: vLLM Semantic Router 是一个开放、可编程的决策层：在多个模型前提供一个稳定的模型 API，并按策略为每次调用选择模型。
translation:
  source_commit: "0638639a4a6eeb7241d2d0ebfffe9a221aef169c"
  source_file: "docs/intro.md"
  outdated: false
---

import ThemedImage from '@theme/ThemedImage';

# 什么是 vLLM Semantic Router？ {#what-is-vllm-semantic-router}

<div className="docs-intro-brand">
  <ThemedImage
    className="docs-intro-brand__logo"
    alt="vLLM Semantic Router"
    sources={{
      light: '/img/vllm-sr-logo.light.png',
      dark: '/img/vllm-sr-logo.white.png',
    }}
  />
  <p className="docs-intro-brand__tagline">面向模型与算力的开放、可编程<strong>决策层</strong>。</p>
</div>

vLLM Semantic Router（vLLM-SR）为你的 agent 和应用提供一个稳定的模型 API，兼容 OpenAI 或 Anthropic 协议，并决定每次调用由哪个模型来回答。模型和路由策略都在一处修改，不必逐个改写 harness 或应用。

- **为每次调用选模型：** 这次用快速的本地模型，下次换成专项模型、更长上下文的模型或更强的模型。
- **用模型来做决策：** 一个小型决策模型回答策略针对每个请求提出的问题，比如它有多难、讲的是什么。
- **直接提供决策：** 应用也可以通过 [System One](./system-one/get-started/overview.md) API 直接向决策模型提问。

## 两种运行方式 {#two-ways-to-run-it}

| 模式 | 作用 | 启动方式 |
| --- | --- | --- |
| **Router 模式** | 提供模型 API，把每个请求路由到你接入的模型，并运行 Dashboard。 | `vllm-sr serve --recipe <recipe>` |
| **Engine 模式** | 单独运行一个决策模型，供应用向它提出类型化的问题。 | `vllm-sr serve <model> --engine` |

## 请求如何被路由 {#how-a-request-is-routed}

**入口**（例如 `vllm-sr/auto`）选择一个**配方**。配方中的**信号**读取请求的意图、难度、上下文、模态、身份和风险；**决策**根据这些信号匹配并选出候选模型；**算法**在候选中挑选一个，或运行有界的多模型工作流；**插件**为这条路由加上提示词、检索、缓存或安全检查。各部分的说明见[概念](./overview/semantic-router-overview.md)。

| 部分 | 负责 |
| --- | --- |
| **Agent harness** | Agent 循环、工具执行和任务状态 |
| **Semantic Router** | 每次调用的策略和有界的模型协作 |
| **模型运行时** | Router 自己的决策模型和嵌入模型 |
| **推理平台** | 对话后端，以及它们的放置、批处理和容量 |

## 开始使用 {#get-started}

1. [安装](./installation/installation.md) `vllm-sr` CLI。
2. [快速开始：Router 模式](./installation/quickstart.md)：从路由配方启动，发出第一个经过路由的请求。
3. [接入你的 agent](./installation/agent-harness.md)：Claude Code、Codex 以及另外五个 harness，各一条命令。
4. [快速开始：Engine 模式](./model-runtime/get-started/quickstart.md)：运行一个决策模型并向它提问。
5. [下一步](./installation/next-steps.md)：配置、部署与运维。

vLLM Semantic Router 以 Apache 2.0 许可证开源。参与贡献或加入社区，请阅读[贡献指南](https://github.com/vllm-project/semantic-router/blob/main/CONTRIBUTING.md)。
