---
title: 保留
description: 决策的 retention 属性为该决策添加有界的状态处理说明。
is_mtpe: false
translation:
  source_commit: "6b78274bb542be21ea909726e72689d8fc6f86ab"
  source_file: "docs/tutorials/decision/retention.md"
  outdated: false
---

# 保留

## 概览

决策的 `retention` 属性为该决策添加有界的状态处理说明。它可以跳过响应缓存写入、缩短该写入的存活时间、保持对话或会话的当前模型、从该模型出发沿模型阶梯上移或下移对话，或发出前缀保留提示。

保留是决策属性，不是信号、算法或插件。它取代了只有 retention 一种类型的 `emits` 列表；仍写 `emits` 的配置会加载失败，`vllm-sr config migrate` 会改写它。

## 主要优势

- 把状态处理意图放在产生它的路由旁边。
- 使用类型化、有界字段，而不是临时头。
- 让缓存和会话副作用在路由诊断中可见。

## 解决什么问题？

有些响应是私密的、短时的，或对持续会话有价值。把该策略放在决策旁边，使其可审查，并防止宽泛的缓存或亲和默认值被盲目应用。

## 何时使用

当匹配路由需要以下副作用之一时使用保留：

- 不要把该响应写入响应缓存
- 为该响应应用更短的缓存存活时间
- 当该轮次延续上一轮时保持当前模型
- 从当前模型上移或下移一级，例如在用户说上一个回答错误之后
- 告诉推理池优先做提示词前缀保留

不要用保留来匹配流量、授权调用方、脱敏内容或配置存储后端。

## 配置

```yaml
recipes:
  - name: default
    decisions:
      - name: sensitive-turn
        description: Drop retained state for sensitive turns.
        priority: 200
        rules:
          operator: AND
          conditions:
            - type: pii
              name: restricted_pii
        modelRefs:
          - model: private-model
        retention:
          drop: true
```

等价 DSL 是：

```dsl
ROUTE sensitive-turn {
  PRIORITY 200
  WHEN pii("restricted_pii")
  MODEL "private-model"
  RETENTION {
    drop: true
  }
}
```

## 字段与运行时效果

| 字段 | 效果 | 重要限制 |
|---|---|---|
| `drop: true` | 跳过匹配决策的响应缓存写入 | 它不会阻止同一请求更早的缓存读取 |
| `ttl_turns` | 用 Router 的回合到时间映射把响应缓存条目存活时间缩短到最多 `ttl_turns` 个回合；更短的 `ttl_seconds`（插件的，否则是存储的）或调用方 `ttl` 仍然生效，其中任一为 `0` 时仍不写入 | 它是缓存 TTL 提示，不是持久会话保留 |
| `keep_current_model: true` | [防护](../learning/protection)在任一范围下，以其持有的推理强度保持其键为对话或会话持有的模型，即使决策把另一个候选排在前面，或以另一推理强度列出该模型，在空闲超时或释放之后也是如此 | 需要 `apply` 模式下的防护身份，且被保持的模型是该决策的候选之一；合格的救援仍可移动它 |
| `prefer_prefix_retention: true` | 在 `x-vsr-trace` 的 `retention` 成员中报告为 `prefer_prefix` | Router 本身不管理提供商的 KV-cache 驱逐 |
| `move: up`、`down`、`keep` 或 `next_model` | 路由到决策阶梯上位于防护所保持的那一级之上、之下或就是该级的一级，或路由到下一个模型；见[沿阶梯移动](#move-along-a-ladder) | 需要阶梯上有被保持的模型，否则该决策不适用 |

`drop: true` 和正数 `ttl_turns` 不能同时设置，`move` 和 `keep_current_model: true` 也不能。一条决策只能发出一条保留指令。显式值记录在 `x-vsr-trace` 的 `retention` 成员和路由诊断中。

## 沿阶梯移动 {#move-along-a-ladder}

`modelRefs[].rung` 把决策的每一级放到一个阶梯上，最低的梯级在前。一级是某个推理设置下的模型：阶梯可以把同一个模型以不同的 `reasoning_effort` 列在多个梯级上，因此向上一级会先提高会话所持有模型的推理强度，之后的一级才更换模型。同一梯级上的各级算作一级：第一个是该级的主模型，其余模型按顺序作为它的故障转移。梯级上只有一级时，它改为故障转移到最近的、持有另一个模型的梯级：先是上一级，再是下一级。同一模型的另一推理强度永远不是故障转移。第二家厂商的顶级模型可以单独放在最高梯级之上的一级。由移动沿阶梯向上的请求在遇到服务器错误或响应体为空的错误回复时会进行故障转移，即使决策的 `fallback.retryable_status_codes` 没有列出该状态码：否则失败的升级会把更强模型的错误交给客户端。对调用方凭据（401、403）或速率（429）的拒绝仍按策略处理。被保持或移动的请求发生故障转移后，在其指令余下的部分中保持作答的模型，下一条指令则重新从其决策路由到的那一级开始。

```yaml
      - name: escalate
        description: The last answer failed, so move one step up.
        priority: 230
        rules:
          operator: AND
          conditions:
            - type: user_feedback
              name: wrong_answer
        modelRefs:
          - {model: fast, use_reasoning: true, reasoning_effort: medium, rung: 0}
          - {model: strong-a, use_reasoning: true, reasoning_effort: medium, rung: 1}
          - {model: strong-b, use_reasoning: true, reasoning_effort: medium, rung: 1}
          - {model: strong-a, use_reasoning: true, reasoning_effort: high, rung: 2}
          - {model: frontier, use_reasoning: true, reasoning_effort: high, rung: 3}
          - {model: frontier-b, use_reasoning: true, reasoning_effort: high, rung: 4}
        retention:
          move: up
```

等价的 DSL 为：

```dsl
ROUTE escalate {
  PRIORITY 230
  WHEN user_feedback("wrong_answer")
  MODEL "fast" (reasoning = true, effort = "medium", rung = 0),
        "strong-a" (reasoning = true, effort = "medium", rung = 1),
        "strong-b" (reasoning = true, effort = "medium", rung = 1),
        "strong-a" (reasoning = true, effort = "high", rung = 2),
        "frontier" (reasoning = true, effort = "high", rung = 3),
        "frontier-b" (reasoning = true, effort = "high", rung = 4)
  RETENTION {
    move: up
  }
}
```

移动从[防护](../learning/protection)为对话或会话保持的那一级开始，即其请求发送时所用的模型和推理强度：

| 移动 | 路由到 | 在阶梯尽头 |
| --- | --- | --- |
| `up` | 上方的下一个梯级：先是同一模型的下一个列出的推理强度，然后是下一个模型 | 越过最高梯级后，顶部模型升到其推理家族接受的下一个推理强度，直到最高；之后保持不动 |
| `down` | 下方的下一个梯级：先是同一模型的下一个更低的列出推理强度，然后是下方的模型 | 越过最低梯级后，底部模型降到它接受的下一个更低推理强度；推理永远不会被关闭 |
| `keep` | 被保持的那一级：被保持的模型以被保持的推理强度运行，其梯级上的其他模型作为它的故障转移 | |
| `next_model` | 上方最近的、持有另一个模型的梯级，取阶梯为该模型列出的第一级 | 在顶部时，取下方最近的、持有另一个模型的梯级，例如另一家厂商的顶级模型；没有这样的梯级时保持不动 |

- **阶梯未列出的级。** 阶梯没有为被保持模型列出的被保持推理强度（例如全新决策选择的 `low`）位于该模型低于它的最近一个列出推理强度之上，若下方没有列出的推理强度，则位于高于它的最近一个列出推理强度之下。`up` 和 `down` 去往该位置上方或下方最近的梯级：模型列出的最低推理强度为 `medium` 时，从 `low` 出发，`up` 去往该模型的 `medium`，`down` 去往 `medium` 之下的梯级。`keep` 和被保持的工具轮次保持这一级不变。
- **没有推理强度控制的模型是一级。** 没有推理家族的模型无论在阶梯上列出几次都是一级：`up` 越过它的最高梯级，`down` 越过它的最低梯级。
- **模型接受的推理强度。** 越过阶梯两端的移动只取模型推理家族列出、且模型的每个提供方绑定都接受的级别：由 `low`、`medium` 和 `xhigh` 组成的家族从 `medium` 直接到 `xhigh`。
- 当防护没有保持任何模型，或被保持的模型不在阶梯上时，该决策不适用：由同一组信号匹配的下一个决策路由该请求，且不会再调用决策模型。
- `up`、`down` 和 `next_model` 不适用于进行中的工具循环，也不适用于会把延续只有被保持模型才能读取的提供方状态（`previous_response_id`）的请求换到另一个模型的移动；`keep` 适用。
- 如果目标梯级上没有能服务该请求的模型（上下文窗口、能力或候选要求），该移动不适用。
- 没有阶梯的决策上设置 `keep_current_model: true` 时，同样保持被保持的推理强度：决策中被保持模型的条目代表被保持的那一级。

移动是防护的动作：在 Replay 和 `x-vsr-trace` 的 `learning` 成员中记录为 `move_up` 或 `move_down`，级不变时记录为 `hold_current`，原因均为 `retention_move`。防护的会话范围保持不会阻止移动离开它的那一级。`retention` 成员报告 `move=up|down|keep|next_model`。防护下的每个响应都在 `x-vsr-ladder-move` 中说明请求在阶梯上做了什么：`effort_up`、`effort_down`、`model_up`、`model_down`、`keep`、`end`（无法再继续的移动）、`hold`（被保持的工具轮次）、`handoff` 与 `return`（[计划交接](../learning/protection.md#hand-the-rest-of-a-tool-loop-over)及其返回）或 `fresh`；`x-vsr-selected-reasoning-effort` 说明请求发送时所用的推理强度，Router Replay 把两者记录为 `ladder_move` 和 `reasoning_effort`。

执行移动的决策须为其模型标注梯级，且不能有 `algorithm`、路由动作或快速响应；`up` 和 `down` 需要至少两个梯级，并且一个模型在阶梯上的每个推理设置只能出现一次。没有 `move` 的决策上设置 `rung` 会加载失败。只有一个模型的阶梯上设置 `next_model` 时，配置会加载并给出警告，但永远不会移动。

## 后端确认 {#backend-acknowledgement}

Router 在 Replay 诊断和遥测中记录一份带版本、与提供方无关的保留回执。该回执把请求的指令与适配器生命周期分开：`translated`、`acknowledged` 和 `observed` 表示相应的适配器步骤返回了该结果。没有带版本保留适配器的后端记录为 `unsupported`；Router 不会从一次成功的请求或响应推断指令已被执行。

第一版契约有意只针对适配器。它提供确定性的模拟适配器覆盖和显式的空操作结果，而各提供方的具体集成另行评估。

## 数据与安全

该指令携带策略元数据，而不是提示词或响应内容。它影响的缓存、会话、回放和提供商表面仍需要各自的认证、加密、租户隔离和保留设置。

部署前校验完整配方，让不兼容的保留设置在流量到达 Router 之前失败。
