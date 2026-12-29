---
title: 路由学习
is_mtpe: false
translation:
  source_commit: "1d0cf50836e65781e08bbb4c2c6c4d9ec5c83929"
  source_file: "docs/tutorials/learning/overview.md"
  outdated: false
description: 路由学习根据之前请求的表现调整决策提出的模型，例如会话保护和自适应。
---

# 路由学习

## 概览

路由学习是跨请求路由智能的路由器层。它调整语义决策提议的模型，而不把在线状态变成 `decision.algorithm` 的一部分。

公开概念是：

- `global.router.learning.adaptation`：在线模型选择学习。
- `global.router.learning.protection`：会话和对话稳定性。
- `recipes[].decisions[].adaptations`：按决策的应用、观察或绕过控制。
- 路由回放：可选诊断和结果，用于离线配方学习；持久化需要耐用的回放后端。

当决策应保持语义，但重复请求应考虑当前模型、工具循环状态、前缀缓存证据、交接成本、切换历史或运行时结果时，使用路由学习。

## 主要优势

- 让语义决策保持可读且请求局部。
- 为在线模型选择学习和稳定性防护提供一条共享运行时管道。
- 让硬策略决策在不更改路由规则的情况下绕过学习。
- 记录紧凑的响应头，并在启用回放时记录详细的路由回放诊断。
- 支持离线分析，可在部署前识别路由问题并评估配方变更。

## 解决什么问题？

语义决策擅长匹配当前请求，但它们不记得某个模型在类似智能体流程中是否过度配置、能力不足、不稳定或昂贵。路由学习增加有界在线状态和与回放关联的结果，使路由器可以改进模型选择，同时仍由配方掌控。

## 何时使用

- 你的配方有多个候选模型，且运行时证据应改进选择。
- 智能体会话需要在工具循环、前缀缓存或提供商状态之间保持稳定。
- 敏感决策需要显式绕过在线学习。
- 希望用显式配置的回放和结果驱动离线配方实验。

## 配置

配置省略相关设置时，默认值如下：

| 设置 | 默认值 |
| --- | --- |
| `global.router.learning.enabled` | `false`；需要显式开启总开关。 |
| `adaptation.enabled` 和 `protection.enabled` | `true`，但受总开关控制。 |
| `adaptation.candidate_set` | `decision` |
| `protection.scope` | `conversation` |
| 防护身份请求头 | `x-session-id` 和 `x-conversation-id` |

路由配方开启 conversation protection（scope 为 `conversation`，在工具轮次中保持决策），并关闭在线 adaptation。这些设置作用于整份配置，decision 级别的 `bypass` 仍然有效。

客户端需要提供稳定的 session 标识，防护才能保持模型；在 `scope: conversation` 下，没有 conversation 标识的请求会按对话开头命名并分别保持。缺少 session 标识时，路由不会获得会话防护，并会记录诊断。详见[会话标识](../../api/session-identification)。

参考配置 `config/config.yaml` 启用了两个组件。若还需要开启在线 adaptation，并在多个副本间共享防护状态，可以配置：

```yaml
global:
  router:
    learning:
      enabled: true
      adaptation:
        enabled: true
        strategy: routing_sampling
        candidate_set: decision
      protection:
        enabled: true
        scope: conversation
        identity:
          headers:
            session: x-session-id
            conversation: x-conversation-id
        tuning:
          idle_timeout_seconds: 300
          switch_margin: 0.05
          stability_weight: 1.0
      state_store:
        backend: redis
        ttl_seconds: 86400
        timeout_ms: 50
        redis:
          address: redis:6379
          database: 2
          key_prefix: "vsr:router-session:v1:"
```

### 共享状态 {#shared-state}

共享存储是可选的。请求时读取使用严格超时，并失败开放到有界本地存储。响应侧更新会把同一快照写入 Redis，以便另一副本恢复对话防护状态。

一个请求会多次访问共享存储，因此 Router 不会一直等待已经停止的存储：连续三次调用没有得到回答之后，Router 只使用自己的内存，并记录日志 `session_state_store_rests`。它每秒询问一次存储是否已经恢复，恢复时记录 `session_state_store_answers`。

共享存储还保存 Router 对交给会话客户端的回复所记住的内容：每个短工具调用 ID 背后的提供方 ID、每个工具调用的 `extra_content`、为每段推理签名的模型、每个工具调用所属的工具循环、被保持轮次的故障转移、最近一次服务每个 `prompt_cache_key` 的模型，以及被改写的开头所延续的对话。每个 Router 都会写入这些内容，并在本地未命中时读取其他 Router 写入的内容，因此会话的下一个请求可以到达任何副本。`address` 可以留给共享连接 [`global.stores.redis`](../global/stores-and-tools.md#shared-redis-connection)，它可以跟随 Sentinel 主节点。

工具可能运行几个小时，也可能整夜等待某个人批准。因此，Router 会把工具循环需要的内容在最后一次使用之后保留一天：循环所保持的决策和模型，以及上述记录；`idle_timeout_seconds` 更长时，这些记录按它保留。`prompt_cache_key` 对应的模型保留一小时。在共享存储中，决策和模型的保留时间由 `ttl_seconds` 设定，未设置时为一天。如果设得更短，工具运行时间超过它的循环，在下一轮由另一个 Router 服务时会重新决策。

决策局部控制应保持稀疏。大多数决策继承全局行为：

```yaml
adaptations:
  mode: bypass
```

对隐私、安全、仅本地、合规或其他硬策略路由使用 `bypass`。当某个组件应独立观察或绕过时，使用组件级控制：

```yaml
adaptations:
  adaptation:
    mode: observe
  protection:
    mode: apply
    stability_weight: 1.5
```

## 运行时流程 {#runtime-flow}

```text
base selector
  -> protection preflight
  -> adaptation
  -> protection switch guard
  -> final model
```

自适应回答根据经验哪个模型看起来更好。防护回答当前探索或切换是否安全。

## 请求头与回放 {#header-and-replay}

`x-vsr-trace` 的 `learning` 成员有意保持紧凑：每个方法带有它的 `action`、`scope` 和 `reason`。

```http
x-vsr-trace: learning=(adaptation;action=propose_switch;reason=sampled_win protection;action=allow_switch;scope=conversation;reason=switch_allowed)
```

启用路由回放时，基础模型、提案模型、最终模型、缓存热度、切换成本、候选分数、采样值和哈希身份诊断等详细字段会存储在那里，并以 `x-vsr-replay-id` 为键。

## 相关页面 {#related-pages}

- [自适应](./adaptations) 解释 `routing_sampling` 和候选集。
- [防护](./protection) 解释对话和会话稳定性。
- [决策自适应](./decision-adaptations) 解释决策局部控制。
- [记忆与回放](./memory-and-replay) 解释诊断和结果。

## 离线评估配方变更 {#evaluate-recipe-changes-offline}

路由学习不会在请求路径上改写已部署的配方。使用离线配方学习命令，将回放和结果转化为发现、指标、候选变体、实验估计、建议变更和经验种子包：

```bash
vllm-sr optimize recipe-learning \
  --endpoint http://localhost:8080 \
  --recipe-file config.yaml \
  --output-dir ./router-learning-report
```

`--endpoint` 指向 Router 管理 API，绝不是公开推理监听器。启用管理 bearer 认证时，请先导出 `VSR_MGMT_TOKEN`。

对于隔离或 CI 工作流，先导出回放 JSON，再用 `--replay-file` 传入。当评估用例包含预期决策或模型时，添加 `--cases-file`。
