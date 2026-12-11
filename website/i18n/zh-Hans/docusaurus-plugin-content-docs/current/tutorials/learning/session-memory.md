---
is_mtpe: false
translation:
  source_commit: "588a18598de17d0ae446c10c65bc5ba283cf10ec"
  source_file: "docs/tutorials/learning/session-memory.md"
  outdated: false
---

# 会话路由记忆 {#session-routing-memory}

## 概览 {#overview}

保护（protection）的会话策略为每个智能体会话保留一份路由记忆：会话处理过的任务、每条指令及其回答结果的记录，以及提示缓存仍然温热的模型。决策模型通过 `systemone` 规则的 `input.session_memory` 读取它的摘要，因此 `continuity` 之类的问题可以看到前一条指令之前的任务，以及上一条指令的结果。

在 `mode: observe`（目前唯一的模式）下，记忆不改变任何路由。它记录每条指令的问题给出的答案，供读取它的规则使用，也供之后分析。

记忆只保存标签、计数和哈希，从不保存用户写下的内容。

## 解决什么问题？ {#what-problem-does-it-solve}

一条指令按其请求所呈现的内容路由：这条指令本身，至多再加上它之前的那条指令和回答。决策模型看不到会话三条指令之前处理的任务，所以 "Back to the cache module" 会被当作新任务；除非用户说出来，它也看不到上一个工具循环的测试失败了。记忆在固定上限内把这些事实从一条指令带到下一条，而不保存用户写下的内容。

## 何时使用 {#when-to-use}

- 在任务之间切换、之后又回到原任务的智能体会话，例如 Claude Code、Codex 或 OpenCode。
- 在有任何路由依据它之前：observe 模式让你先对照会话的实际结果，检查问题在有记忆时的回答，以及记忆记录的内容。
- 不适用于单个请求。没有客户端重复发送的会话，就没有可记的内容；而对于本身不提问的 recipe，这些问题会让每条指令多一次决策模型调用。

## 配置 {#configuration}

```yaml
recipes:
  - name: default
    signals:
      systemone:
        - name: continuity
          question:
            type: choice
            instructions: How does the current instruction relate to the task the previous instruction asked for?
            choices: [{key: continues}, {key: related}, {key: returns}, {key: new}]
          input: {history_turns: 1, render: text, max_state_bytes: 8000, session_memory: segment}
        - name: feedback
          question:
            type: choice
            instructions: What does the current instruction say about the assistant's previous answer?
            choices: [{key: negative-explicit}, {key: negative-implicit}, {key: neutral}, {key: positive}]
          input: {history_turns: 1, render: text, max_state_bytes: 8000, session_memory: segment}
    decisions:
      - name: work
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: worker}]
global:
  router:
    learning:
      enabled: true
      protection:
        enabled: true
        hold_decision_on_tool_turns: true
        session_policy:
          enabled: true
          mode: observe
          memory: {ttl_seconds: 7200, max_bytes: 4096, opener_excerpt_bytes: 120}
          questions: {continuity: continuity, feedback: feedback}
```

完整的问题见 [`config/fragments/signal/systemone/continuity.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/systemone/continuity.yaml) 和 [`feedback.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/systemone/feedback.yaml)。

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `enabled` | `false` | 保留记忆。 |
| `mode` | `observe` | 只记录，不改变路由。 |
| `memory.ttl_seconds` | `7200` | 空闲会话的记忆保留多久，每次读取都会续期。 |
| `memory.max_bytes` | `4096` | 编码后记忆的大小上限；最旧的记录最先丢弃。 |
| `memory.opener_excerpt_bytes` | `120` | 摘要为一次调用引用任务开头指令的最大字节数。 |
| `questions.continuity`、`feedback`、`pace` | 同名规则 | 记忆记录其答案的 `systemone` 规则。 |
| `questions.role` | 无 | 另外记录的角色问题。 |

无论是否有决策读取这些问题，策略都会在 recipe 路由的每条指令上提出它们。与该指令其他问题读取相同输入的问题，会共享它们的那次调用。以下情况配置会被拒绝：

- 有规则读取 `input.session_memory`，但会话策略未启用；
- 启用了会话策略，但没有启用 `global.router.learning` 及其保护——记忆保存在保护键之下；
- `input.session_memory` 用在响应阶段的规则或 span 问题上。

策略是全局的，而它的问题属于路由智能体会话的 recipe，所以没有任何 recipe 声明的 `questions` 条目不会记录任何内容；Router 在加载配置时会记录一条警告。

## 决策模型读到什么 {#what-the-decision-model-reads}

使用 `input.session_memory: segment` 和 `render: text` 时，状态以 `Session tasks:` 段开头。在会话的第四条指令（前面有一个旁支问题）时，它读到：

```text
Session tasks:
Active task (task 2, 1 instruction): decision=work model=worker
  opened with: "Unrelated quick question: what does HTTP 429 mean?"
Earlier tasks:
  [1] decision=work model=worker; opened with: "Plan a TTL cache module."

Previous instruction:
Unrelated quick question: what does HTTP 429 mean?

Previous answer:
Too many requests.

Current instruction:
Back to the cache module: add eviction.
```

- 先是打开的任务，然后是最多三个更早的任务，最近的在前。每行给出其第一条指令匹配的决策、策略记录的角色答案（如有），以及其最后一个回答所用的模型。
- `last outcome` 说明当前指令之前的那条指令目前的结果：它的工具结果及其中失败的数量、最后一次测试运行、用户是否打断了它或再次发送了它，以及它得到的反馈。
- Router 还没有任何记忆的会话（例如它的第一条指令）没有 `Session tasks:` 段。

## 记忆中没有用户文本 {#no-user-text-in-the-memory}

任务指向它的开头指令，而不是复制它：

- `from_end` 是该指令在会话指令中从末尾数起的位置。指令是路由输入视图中不随工具结果发送、且不只是打断标记的用户消息。
- `hash` 是该指令的 HMAC-SHA256，截断到 64 位，其密钥由 `USER_SCOPE_NAMESPACE_SECRET` 和会话的保护键派生。哈希只用于证明匹配，无法反推，也不能跨会话比较。没有该密钥时，密钥是会话键的普通哈希：仍然不保存文本，但知道会话键的人可以验证猜测的指令。生产环境请设置该密钥。

提出一条指令的问题时，Router 在请求携带的对话中查找每个指针。哈希匹配时，该指令的第一句话（截断到 `opener_excerpt_bytes`）只进入这次调用的摘要，不会出现在其他任何地方。对于记忆漏掉的指令，Router 还会在指针位置前后各两个位置查找，并把指针移到匹配的位置。开头指令已不在对话中（因为 harness 压缩了它）的任务，只得到一行标签。

## 如何维护 {#how-it-is-kept}

| 事件 | 记忆记录什么 |
| --- | --- |
| 一条用户指令，在其决策之后 | 新记录：匹配的决策和各个答案。上一条记录以这条指令的反馈答案、打断和重复结束。指令被放到一个任务上：`continues` 和 `related` 保留打开的任务，`returns` 重新打开最近的更早任务，`new` 打开一个新任务，没有答案时保留打开的任务。 |
| 其工具循环的一轮 | 这一轮到目前为止的工具结果和失败数，以及最后一次测试运行（见[了解本轮进展](../signal/heuristic/conversation#read-how-the-turn-is-going)）。不提出任何问题。 |
| 每个响应 | 它的模型、effort、token 和成本，以及该模型温热的提示缓存：最近使用时间、持有的前缀和从缓存读取的比例。 |

- **上限。** 最多 16 条记录、8 个任务和 8 个温热模型。编码超过 `max_bytes` 时，先丢弃最旧的记录，再丢弃最久未用的已关闭任务。没有任何更新会随会话增长。
- **键。** 记忆保存在会话的保护键之下，所以被保护单独区分的子智能体或旁路请求有自己的记忆。没有客户端重复发送的会话的请求不保留记忆。
- **副本。** 记忆是一个会话 memo。使用 `global.router.learning.state_store.backend: redis` 或 `global.stores.redis` 时，每个 Router 都能读到另一个 Router 写下的记忆，其键是会话键的哈希。
- **存储流量。** 每个请求读一次，每条指令和每个响应各写一次。

## 限制 {#limitations}

- 只发送 `previous_response_id` 的 Responses 链不携带更早的指令。只有当 Router 从其响应存储中展开历史时，它的指针才能被解析；否则它的任务只得到标签行。
- `returns` 重新打开最近的更早任务；答案并不说明指的是哪个更早的任务。
- observe 模式只记录，不路由。记忆的摘要会改变读取它的规则的答案，所以只在希望这些规则的答案看到会话任务的地方给它们加上 `session_memory`。
