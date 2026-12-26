---
title: 性能记录
sidebar_label: 性能记录
description: System One 性能指引背后的实测数字：每个请求阶段的调用次数、超时与预算、视图与窗口设置、验证输入长度以及实测延迟。
is_mtpe: false
translation:
  source_commit: "fbe9ff5ed2c3ffa030d19fcac2d8d1920b726913"
  source_file: "docs/system-one/reference/performance-records.md"
  outdated: false
---

# 性能记录 {#performance-records}

这些是[性能与成本](../deploy/performance.md)背后的数字，集中放在这里，使那一页保持为指引。

## 每个请求的调用 {#calls-per-request}

| 阶段 | 调用 | 何时询问 |
| --- | --- | --- |
| 请求信号 | 每个部署一次，包含针对每个状态的所有问题 | 决策、投影或请求插件读取某条规则时 |
| `systemone` 选择器 | 一次 | 匹配的决策使用该选择器时 |
| 评审（`same_request`、`relevance`、`tool_need` + `tool_rank`） | 每个功能一次，每个被评判的候选一个条目 | 功能运行且有候选时 |
| `masking` | 一次，针对请求阶段尚未回答的文本 | 决策进行脱敏时 |
| 响应信号 | 每个部署一次 | `response_guard` 规则读取它们时 |
| `escalate` 检查 | 每个被评判的回答一次 | `accept.systemone` 或 `accept.refusal` |

## 预算与截止时间 {#budgets-and-deadlines}

| 设置 | 限定 |
| --- | --- |
| 规则或评审的 `timeout_ms` | 它的答案，最多 60,000 ms；否则使用部署的值，再否则 1,000 ms |
| 部署的 `timeout_ms` | 对附加或远程部署的一次调用尝试，以及 Router 启动的 worker 上的每次故障转移尝试 |
| `global.model_catalog.signal_timeout_ms` | 一个请求的全部信号；0（默认）表示从请求自身的截止时间推导 |
| 执行器的 `budget` | `escalate` 的截止时间和调用次数，其 `answer_check` 调用计入截止时间 |

## 视图与窗口 {#views-and-windows}

| 设置 | 默认值 | 范围 |
| --- | --- | --- |
| `routing_view.max_tokens` | 8,192；`provider: systemone` 为 1,024 | 256 到 1,048,576 |
| `routing_view.head_share` | 0.25 | 0 到 1 |
| `scan_window.tokens` | 8,192；`provider: systemone` 为 4,096 | 256 到 1,048,576 |
| `scan_window.overlap` | 512；`provider: systemone` 为 256 | 0 到小于半个窗口 |
| `scan_window.max_parallel` | 4 | 1 到 64 |
| `scan_window.max_tokens` | 模型的验证长度减去 1,024 | `scan_window.tokens` 到 1,048,576 |
| `scan_window.reread_margin` | 3（低于规则阈值的对数几率） | 0 到 20（为 0 时不重读任何窗口） |

## 验证输入长度 {#validated-input-lengths}

| 模型 | 每个问题的验证长度 | 最大长度 |
| --- | --- | --- |
| vela3-fast | 32,768 个 token；路由和 span 问题使用其自身 8,192 token 的窗口 | 32,768 |
| vela3-lite、-mini、-flash | 262,144 个 token；每个 span 目标 32,768 个 | 262,144 |
| vela3-turbo、d3-turbo | 32,768 个 token | 长上下文时 262,144 |
| d3-ultra | 131,072 个 token | 长上下文时 262,144 |

## 实测延迟 {#observed-latencies}

- 在一个部署中（窗口 2,048 个 token，每次 4 个并行），新的 80K token 轮次路由约需 5.5 秒，300K token 的轮次约需 20 秒；同一个 Router 再次读到这个轮次时约需 1 秒。
- 实测某个决策模型回答一个短状态约需 0.9 秒，回答 1,700 个 token 的日志视图需要 3.7 秒，因此 `provider: systemone` 的视图默认为 1,024 个 token。
