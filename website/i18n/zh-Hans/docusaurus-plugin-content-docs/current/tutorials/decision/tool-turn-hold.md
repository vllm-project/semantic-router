---
is_mtpe: false
translation:
  source_file: "docs/tutorials/decision/tool-turn-hold.md"
  outdated: false
---

# 工具轮次保持

## 概述

`tool_turn_hold` 允许一条决策在当前用户指令内，继续使用刚选中的模型处理有限次工具反馈。默认关闭。只有显式会话标识、历史分发状态和连续的工具调用记录都存在，才允许保持。请求 ID 和由消息推导的会话键不能开启窗口。

## 解决什么问题

模型收到重试失败的反馈后，可能还需要几次工具调用才能完成修复。只看最新一条失败信号，可能在过程中切回其他模型。

## 什么时候使用

客户端能提供连续的工具历史和可靠的会话标识时，可以选择短窗口。无状态请求或普通轮询建议保持关闭。

## 配置

下面的 recipe 片段在同一操作重试仍然失败后启用窗口。

```yaml
signals:
  conversation:
    - name: repeated_failure
      feature: {type: exists, source: {type: tool_repair_failure}}
decisions:
  - name: recover
    rules: {type: conversation, name: repeated_failure}
    modelRefs: [{model: expert}]
    tool_turn_hold: {steps: 2, exit: repair}
```

`steps` 取值 1 到 32，触发升级的请求不计入。保持期间仍执行工具结果防护和决策插件。诊断记录的选择方式为 `hold_decision`，原因为 `tool_turn_hold_window`。对应的 DSL 为 `TOOL_TURN_HOLD { steps: 2 exit: "repair" }`。

## 结束条件

默认 `failure_clear` 从开启窗口的那批工具结果开始，跟踪窗口内发生的问题。

- 操作失败需要该操作重试成功，测试失败还要看到相应检查通过。两条无关命令成功、错误移出最近记录都不能清除原失败。
- 只有超时时，后续换一种做法并得到明确成功结果，也可以退出。原操作的超时仍保留在证据中。
- 只有重复时，后续顺序完成的操作提供不同的非空反馈即可退出。后台启动确认、不完整结果或并行调用之间的差异不足以证明进展。

更严格的 `repair` 需要本次窗口内的失败操作明确恢复，且当前指令没有其他未解决的失败。达到上限、收到新用户指令或记录不再连续时，两种模式都会结束。此时重新按配方选模，其他规则仍可能选择相同模型。

重发同一批已处理的结果不会多扣一步。同一操作连续返回相同结果时，即便调用 ID 变化，也不会依靠原有证据反复开启同一窗口。新一段重复跨过阈值或出现独立超时后仍可触发。其他决策仍能读取原始计数。

单次预览缺少历史分发状态，只展示请求信号并标明无法确定选模结果。Recipe Lab 的无状态回放将依赖窗口的路由标为未知。评估实际接管占比需查看分发记录。

## 复核接管过程

启用回放并提供显式会话标识后，可查看存储记录的 `route_diagnostics.tool_window` 或完成日志中的 `tool_window`。该字段只保存会话和工具历史前缀的摘要，不含工具参数和结果。

- 按 `session` 分组，依照 `sequence` 排列已分发请求。结合实际决策和模型，查看 `action`、`step`、`limit`。
- 开启窗口时，`triggers` 列出决策引擎命中的规则。保持期间，`origin` 指向开窗前缀，`previous` 指向上次服务的前缀。重发相同的 `batch` 不多扣一步。
- `exit` 给出退出原因。`suppressed` 列出此前接管的决策已经处理过的条件和各自的过滤原因。窗口关闭后仍可能过滤这些旧条件。

用 Recipe Lab 的 `audit-tool-windows` 和采集时的配方，可按实际分发顺序复核选模。顺序有歧义或记录有缺口时，相关请求可能无法判定。
