---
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
| `keep_current_model: true` | [防护](../learning/protection)在任一范围下保持其键为对话或会话持有的模型，即使决策把另一个候选排在前面，在空闲超时或释放之后也是如此 | 需要 `apply` 模式下的防护身份，且被保持的模型是该决策的候选之一；合格的救援仍可移动它 |
| `prefer_prefix_retention: true` | 在 `x-vsr-trace` 的 `retention` 成员中报告为 `prefer_prefix` | Router 本身不管理提供商的 KV-cache 驱逐 |
| `move: up`、`down` 或 `keep` | 路由到决策阶梯上位于防护所保持模型之上、之下或同一级的梯级；见[沿阶梯移动](#move-along-a-ladder) | 需要阶梯上有被保持的模型，否则该决策不适用 |

`drop: true` 和正数 `ttl_turns` 不能同时设置，`move` 和 `keep_current_model: true` 也不能。一条决策只能发出一条保留指令。显式值记录在 `x-vsr-trace` 的 `retention` 成员和路由诊断中。

## 沿阶梯移动 {#move-along-a-ladder}

`modelRefs[].rung` 把决策的每个模型放到一个阶梯上，最低的梯级在前。同一梯级的模型是同一级：第一个是该级的主模型，其余模型按顺序作为它的故障转移。梯级上只有一个模型时，它改为故障转移到最近的梯级：先是上一级，再是下一级。第二家厂商的顶级模型可以单独放在最高梯级之上的一级。由移动沿阶梯向上的请求在遇到服务器错误或响应体为空的错误回复时会进行故障转移，即使决策的 `fallback.retryable_status_codes` 没有列出该状态码：否则失败的升级会把更强模型的错误交给客户端。对调用方凭据（401、403）或速率（429）的拒绝仍按策略处理。被保持或移动的请求发生故障转移后，在其指令余下的部分中保持作答的模型，下一条指令则重新从其决策路由到的那一级开始。

```yaml
      - name: escalate
        description: The last answer failed, so move one rung up.
        priority: 230
        rules:
          operator: AND
          conditions:
            - type: user_feedback
              name: wrong_answer
        modelRefs:
          - {model: fast-a, rung: 0}
          - {model: fast-b, rung: 0}
          - {model: strong-a, rung: 1}
          - {model: strong-b, rung: 1}
          - {model: frontier, rung: 2}
        retention:
          move: up
```

等价的 DSL 为：

```dsl
ROUTE escalate {
  PRIORITY 230
  WHEN user_feedback("wrong_answer")
  MODEL "fast-a" (rung = 0), "fast-b" (rung = 0), "strong-a" (rung = 1), "strong-b" (rung = 1), "frontier" (rung = 2)
  RETENTION {
    move: up
  }
}
```

移动从[防护](../learning/protection)为对话或会话保持的模型开始：

- `up` 路由到被保持模型所在梯级之上的下一级，`down` 路由到其下的下一级，`keep` 路由到它自己的梯级，并把被保持的模型排在最前。在阶梯的两端，`up` 和 `down` 停留在被保持的模型上。
- 当防护没有保持任何模型，或被保持的模型不在阶梯上时，该决策不适用：由同一组信号匹配的下一个决策路由该请求，且不会再调用决策模型。
- `up` 和 `down` 不适用于进行中的工具循环，也不适用于延续只有被保持模型才能读取的提供方状态（`previous_response_id`）的请求；`keep` 适用。
- 如果目标梯级上没有能服务该请求的模型（上下文窗口、能力或候选要求），该移动不适用。

移动是防护的动作：在 Replay 和 `x-vsr-trace` 的 `learning` 成员中记录为 `move_up` 或 `move_down`，梯级不变时记录为 `hold_current`，原因均为 `retention_move`。`retention` 成员报告 `move=up|down|keep`。

执行移动的决策须为其模型标注梯级，且不能有 `algorithm`、路由动作或快速响应；`up` 和 `down` 需要至少两个梯级，并且一个模型在阶梯上只能出现一次。没有 `move` 的决策上设置 `rung` 会加载失败。

## 后端确认 {#backend-acknowledgement}

Router 在 Replay 诊断和遥测中记录一份带版本、与提供方无关的保留回执。该回执把请求的指令与适配器生命周期分开：`translated`、`acknowledged` 和 `observed` 表示相应的适配器步骤返回了该结果。没有带版本保留适配器的后端记录为 `unsupported`；Router 不会从一次成功的请求或响应推断指令已被执行。

第一版契约有意只针对适配器。它提供确定性的模拟适配器覆盖和显式的空操作结果，而各提供方的具体集成另行评估。

## 数据与安全

该指令携带策略元数据，而不是提示词或响应内容。它影响的缓存、会话、回放和提供商表面仍需要各自的认证、加密、租户隔离和保留设置。

部署前校验完整配方，让不兼容的保留设置在流量到达 Router 之前失败。
