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

- 默认 `failure_clear` 在至少保持一次后，观察到当前失败信号消退即可退出。相同操作明确恢复时可提前退出。
- `repair` 需要同一失败操作在后续重试中明确成功。执行编辑、输出为空或其他命令成功都不能证明该操作已恢复。
- 达到次数上限、收到新用户指令或记录不再连续时，两种模式都会结束。旧失败不会挡住新出现的独立超时。

单次预览缺少历史分发状态，只展示请求信号并标明无法确定选模结果。Recipe Lab 的无状态回放将依赖窗口的路由标为未知。评估实际接管占比需查看分发记录。
