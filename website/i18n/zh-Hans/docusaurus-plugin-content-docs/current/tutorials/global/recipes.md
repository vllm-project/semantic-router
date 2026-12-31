---
is_mtpe: false
title: 配方
description: 在同一 Semantic Router 部署中定义隔离的路由策略，同时共享提供商模型和平台服务。
translation:
  source_commit: "7f1b814c97035e96a3780a3b8780ea5d3b6a6b24"
  source_file: "docs/tutorials/global/recipes.md"
  outdated: false
---

# 配方

## 概览

如果想从使用场景出发，可以[浏览路由配方](https://recipes.vllm-sr.ai)，查看它们的模型、推荐风格和支持的 harness。`vllm-sr serve --recipe <id>` 启动一个配方，并由 Dashboard 设置它的模型；`vllm-sr recipe export <id>` 写出它的配置。

配方是完整的路由策略边界。它拥有一个目标所用的证据和控制流：信号、投影、决策、路由策略、选择或 looper 算法，以及路由局部插件。

## 解决什么问题？

配方为不同目标隔离策略和运行时状态，同时共享模型端点和服务。它控制路由与有界
多模型工作流；[Agent Harness](../../installation/agent-harness) 管理外层循环、工具和
任务状态。

## 何时使用

当消费者需要不同的延迟、质量、成本、隐私或安全策略时，添加配方。它们也适用于在当前策略旁边预演新策略，然后再把客户端迁移到其入口。

当单一策略服务全部流量时，保持一个配方即可：只有一个配方的文档不需要入口点，该配方服务 `vllm-sr/auto`。

## 配置

提供商模型及其事实放在 `providers` 中，由所有配方共享。有多个配方时，`entrypoints` 映射它们的公共名称并恰好标记一个默认入口点；这里空的 `default` 配方让 `vllm-sr/auto` 继续使用默认模型：

```yaml
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    default: true
  - model_names: [vllm-sr/privacy-v1]
    recipe: privacy
recipes:
  - name: default
  - name: privacy
    description: Keep prompts containing sensitive identifiers on the local model.
    strategy: priority
    signals:
      pii:
        - name: sensitive-input
          predicate: {gte: 0.5}
    decisions:
      - name: local-sensitive-route
        description: Keep detected PII on the local backend.
        priority: 200
        rules:
          operator: AND
          conditions:
            - type: pii
              name: sensitive-input
        modelRefs:
          - model: local-model
      - name: general-route
        description: Handle remaining requests with the general backend.
        priority: 100
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: general-model
providers:
  models:
    - name: local-model
    - name: general-model
```

名称在所属配方内解析。两个配方都可以定义名为 `sensitive-input` 的信号或决策；任何一方都不能引用对方配方中的定义。

## 隔离什么、共享什么 {#what-is-isolated-and-what-is-shared}

| 配方局部 | 部署共享 |
| --- | --- |
| 信号及其阈值 | 提供商模型和后端端点 |
| 投影和依赖图 | 顶层 `providers.models` |
| 决策、优先级和路由策略 | Router 的决策模型和嵌入模型 |
| 选择与 looper 策略 | API、身份、可观测性和传输设置 |
| 路由局部插件 | 外部存储和集成服务 |
| 缓存、回放、学习、会话和指标命名空间；同一配方的各个版本可以[共享会话](#keep-sessions-across-versions) | 模型文件和服务连接 |

共享基础设施不会让策略变成全局。例如，共享的 PII 模型可以为多个配方服务，而每个配方定义自己的 PII 信号、阈值和决策行为。

## 跨版本保持会话 {#keep-sessions-across-versions}

[路由学习防护](../learning/protection)让智能体的会话保持在它的模型上，并以配方的名称保存这些状态。如果配方的新版本有自己的名称，例如 `coding-v7` 之后的 `coding-v8`，转到新版本的会话就会从头开始：它的工具循环会在中途重新决策，可能更换模型。为各个版本设置同一个 `session_namespace`，会话就会从原处继续：

```yaml
recipes:
  - name: coding-v8
    session_namespace: coding
```

- **各版本共享什么：** 会话所保持的决策和模型、故障转移和交接记录，以及最近为它服务的模型。决策按名称延续：保持在 `implement` 上的循环，会继续使用下一版本的 `implement`；只要该决策仍列出循环的模型，模型也不变。如果不再列出，[循环会改用另一个模型继续](../learning/protection#guards)。
- **什么仍然分开：** Replay、指标、响应缓存以及 Router 对模型的学习结果仍按配方自己的名称记录，因此可以比较不同版本。
- **未设置时**，配方以自己的名称保存会话，其他配方也可以填写这个名称：在 `coding-v8` 上设置 `session_namespace: coding-v7`，就会延续没有命名空间的 `coding-v7` 的会话。
- **只用于同一配方的各个版本。** 互不相关的配方也可以共享命名空间，但客户端把对话从一个配方转到另一个时，该对话会被当作在延续：两个配方有同名决策时，它会保持在另一个配方做出的决策上，防护也会偏向它原来的模型。

## 安全地更新配方 {#update-recipes-safely}

管理 API 可以校验并更改一个配方，而无需替换文档的其余部分：

| 方法和路径 | 用途 |
| --- | --- |
| `GET /api/v1/config/recipes` | 列出配方及其入口；保留响应中的 `ETag`。 |
| `POST /api/v1/config/recipes/validate` | 校验提议的配方，不写入也不重载。 |
| `PUT /api/v1/config/recipes/{name}` | 创建或替换一个配方及其入口。 |
| `DELETE /api/v1/config/recipes/{name}` | 删除默认配方以外未被引用的配方。 |

变更需要在 `If-Match` 中提供当前 `ETag`。缺少前置条件返回 `428`；过期值返回 `412`。被接受的变更会校验完整配置，原子写入并备份，触发 Router 运行时激活，并返回新的 `ETag`。激活可能在 `202` 响应之后继续；在将新策略视为已激活之前，请轮询 `/api/v1/config/hash`。

`default` 配方不能删除。删除其他配方之前，请移除或迁移所有引用它的入口。端点详情见[管理 API 参考](../../api/apiserver)。

## 限制与安全边界 {#limits-and-security-boundaries}

- 配方不能声明提供商模型；所有配方共享 `providers.models` 及其上的事实。
- 信号、投影和决策引用必须在同一配方内解析。
- 若没有决策匹配，路由回退到部署已配置的默认提供商模型，而不是另一个配方。
- 配方隔离不会隔离 Router 进程、网络、提供商凭据或后台服务。当这些必须成为租户边界时，请使用单独部署。
- 路由插件和共享服务可能持久化提示词、响应和路由元数据。对每个已启用的存储应用保留、访问和加密策略。

浏览[路由配方及其 Model Cards](https://github.com/vllm-project/semantic-router/tree/main/recipes/routing)。目录、CLI、后端绑定和服务工作流请从[模型、入口与服务](models-entrypoints-serving)开始。
