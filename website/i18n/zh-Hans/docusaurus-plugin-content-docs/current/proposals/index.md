---
is_mtpe: false
title: 提案
description: vLLM Semantic Router 的设计提案、概念验证探索、实现记录和架构决策。
translation:
  source_commit: "9156d5bc1ed9edff626b95a2b8260a77cb1712c5"
  source_file: "docs/proposals/index.md"
  outdated: false
---

本集合记录需要比功能指南更多上下文的想法和设计决策。各页上的状态区分了拟议工作、实验、已实现契约，以及有意限制产品范围的决策。

## 路由与选择 {#routing--selection}

路由器如何理解请求、约束模型选择，并在不接管服务层调度的前提下改进选择。

| 提案 | 创建日期 | 状态 | 范围 |
| --- | --- | --- | --- |
| [决策模型作为一等模型](proposals/decision-model-first-class.md) | 2026-11-05 | 已实现 | 一族决策模型通过 System One 回答每个路由判断，信号、算法、插件、v0.5 配置和响应头都围绕它重建（[#5886](https://github.com/vllm-project/semantic-router/pull/5886)）。 |
| [路由范围：逐查询与容量感知路由](./batch-and-capacity-aware-routing.md) | 2026-07-14 | 决策记录 | 保持语义路由逐查询，容量处理留在服务层。 |
| [路由学习](./router-learning-memory-and-adaptations.md) | 2026-06-20 | 已实现 | 在线适配、路由保护和离线配方改进。 |
| [提示词分类路由](./prompt-classification-routing.md) | 2025-10-08 | 提案 | 关键词、正则、嵌入和分类器信号融合。 |

## 工作流、记忆与工具 {#workflows-memory--tools}

围绕已路由请求协调模型、检索、记忆和工具的多步执行与上下文能力。

| 提案 | 创建日期 | 状态 | 范围 |
| --- | --- | --- | --- |
| [Router Flow 工作流](./router-flow-workflows.md) | 2026-06-30 | 已实现 | 有界的静态和动态多模型工作流。 |
| [智能体感知的 Router 契约](./agent-based-routing.md) | 2026-08-29 | 提案 | Router 接缝上的有界智能体事实和外部运行时交接（[Epic #2994](https://github.com/vllm-project/semantic-router/issues/2994)）。 |
| [审议算法](./deliberation-algorithms.md) | 2026-06-17 | 提案 | 感知依据的多模型综合。 |
| [智能体记忆](./agentic-memory.md) | 2026-02-09 | 概念验证 | 跨会话记忆检索与持久化。 |
| [OpenAI RAG 集成](./agentic-rag.md) | 2026-01-23 | 已实现 | 通过 OpenAI Files 和 Vector Stores 检索。 |
| [高级工具过滤](./advanced-tool-filtering.md) | 2026-01-14 | 已取代 | 对工具候选做可解释的过滤和重排序。 |

## 安全与韧性 {#safety--resilience}

当模型不能或不应当处理请求时，使路由行为保持显式的失败、资格和响应质量边界。

| 提案 | 创建日期 | 状态 | 范围 |
| --- | --- | --- | --- |
| [模型执行回退](./model-execution-fallback.md) | 2026-08-10 | 已实现 | 跨模型回退的安全所有权边界。 |
| [PRISM](./Prism-153key.md) | 2026-03-20 | 提案 | 模型资格与合法性检查。 |
| [TruthLens](./hallucination-mitigation-milestone.md) | 2025-12-02 | 提案 | 网关级幻觉检测与缓解。 |

## 配置与协议 {#configuration--protocols}

编写路由器行为、以及从不同客户端和传输协议到达路由引擎的共享契约。

| 提案 | 创建日期 | 状态 | 范围 |
| --- | --- | --- | --- |
| [Open Intelligence Index 1.0 与 Unified Model Arena](./open-intelligence-index-and-model-arena.md) | 2026-09-09 | 已实现 | 定义六个开放核心基准、完整案例指数、物理/虚拟排名、运营方证据、路由目标和基准版本迁移。 |
| [统一模型目录与评估指数](./unified-model-catalog-and-evaluation-index.md) | 2026-09-04 | 已实现 | 统一提供商、协议、模型、推理、展示、Day-0 和基准比较元数据。 |
| [Standalone 模式](./standalone-mode.md) | 2026-10-06 | 已实现 | Router 自己提供 OpenAI 兼容接口并代理到后端，standalone 与 extproc 模式共用一个路由核心（[#4623](https://github.com/vllm-project/semantic-router/issues/4623)）。 |
| [System One API schema](./system-one-api-schemas.md) | 2026-11-11 | 已实现 | 每个决策模型 API 都有带版本的 schema（`systemone/0.2`、`vllm-sr/5.0`、`vllm-sr/4.0`），listener 和上游共用一个 API 注册表，并通过与 schema 无关的 IR 只用一层 codec（[#6143](https://github.com/vllm-project/semantic-router/issues/6143)）。 |
| [统一配置契约 v0.3](./unified-config-contract-v0-3.md) | 2026-03-17 | 已实现 | 跨编写和部署面的单一配置契约。 |
| [多协议适配器架构](./multi-protocol-adaptor.md) | 2026-02-18 | 已实现 | 与协议无关地访问路由引擎。 |
| [独立 HTTP Gateway](./standalone-http-gateway.md) | 2026-08-31 | 已取代 | 链接路由器包的独立网关二进制；已被 [Standalone 模式](./standalone-mode.md) 取代。 |

## 服务集成 {#serving-integrations}

将语义模型选择连接到基础设施所拥有的模型服务、副本选择和执行的分层契约。

| 提案 | 创建日期 | 状态 | 范围 |
| --- | --- | --- | --- |
| [vLLM Production Stack 集成](./production-stack-integration.md) | 2025-10-13 | 提案 | 分层的语义与基础设施路由。 |
| [NVIDIA Dynamo 集成](./nvidia-dynamo-integration.md) | 2025-10-09 | 提案 | 在 Dynamo 的 worker 级路由之上做语义路由。 |

状态描述文档当前角色：

- **提案**：尚未表述为已完整交付的设计。
- **概念验证**：带有明确生产限制的实验。
- **已实现**：当前仓库中已体现的契约。
- **决策记录**：架构选择，包括有意保持在路由器之外的工作。
- **已取代**：已被后来的提案取代，保留其历史与分析。
