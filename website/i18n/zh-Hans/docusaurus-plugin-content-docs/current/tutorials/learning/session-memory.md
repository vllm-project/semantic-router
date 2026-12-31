---
title: 会话路由记忆
description: 保护（protection）的会话策略为每个智能体会话保留一份路由记忆：会话处理过的任务、每条指令及其回答结果的记录，以及提示缓存仍然温热的模型。
is_mtpe: false
translation:
  source_commit: "588a18598de17d0ae446c10c65bc5ba283cf10ec"
  source_file: "docs/tutorials/learning/session-memory.md"
  outdated: false
---

# 会话路由记忆 {#session-routing-memory}

## 概览 {#overview}

保护（protection）的会话策略为每个智能体会话保留一份路由记忆：会话处理过的任务、每条指令及其回答结果的记录，以及提示缓存仍然温热的模型。决策模型通过 `systemone` 规则的 `input.session_memory` 读取它的摘要，因此 `continuity` 之类的问题可以看到前一条指令之前的任务，以及上一条指令的结果。

在 `mode: observe`（目前唯一的模式）下，策略不改变任何路由。它记录每条指令的问题给出的答案，从会话持有的步骤出发为可选动作打分，并把它的选择记录到 Replay 中，供读取记忆的规则使用，也供之后分析。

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
            choices: [{key: continues}, {key: related}, {key: "returns:1"}, {key: "returns:2"}, {key: "returns:3"}, {key: new}]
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
| `mode` | `observe` | `observe` 记录策略的选择，不改变路由；`apply` 还会把每条指令路由到策略选择的步骤；见 [apply 模式](#apply-mode)。 |
| `memory.ttl_seconds` | `7200` | 空闲会话的记忆保留多久，每次读取都会续期。 |
| `memory.max_bytes` | `4096` | 编码后记忆的大小上限；最旧的记录最先丢弃。 |
| `memory.opener_excerpt_bytes` | `120` | 摘要为一次调用引用任务开头指令的最大字节数。 |
| `memory.max_instructions` | `16` | 记忆为会话最近多少条指令保留记录（4–64）。 |
| `memory.max_segments` | `8` | 记忆保留多少个任务（2–32）。 |
| `memory.max_warm_models` | `8` | 记忆记住多少个提示缓存温热的模型（1–16）。 |
| `questions.continuity`、`feedback`、`pace` | 同名规则 | 记忆记录其答案的 `systemone` 规则。 |
| `questions.role` | 无 | 另外记录的角色问题。 |
| `questions.complexity` | 无 | 策略用来打分的 `easy`、`medium` 或 `hard` 选择题；没有它时每条指令都按 `medium` 处理。 |
| `questions.task_type` | 同名规则 | `code`、`knowledge`、`writing` 或 `other` 的选择题，即指令要求的工作类型；策略的记录以 `task_type` 记下它的各项概率。 |
| `cues.another_approach` | `approach_cue` | 其匹配表示明确要求换一种方法的关键词规则。 |
| `cues.satisfied`、`side`、`back`、`wrong`、`reask`、`faster`、`deeper` | `satisfied_cue`、`side_cue`、`back_cue`、`wrong_cue`、`reask_cue`、`faster_cue`、`deeper_cue` | 在决策模型漏掉连续性、反馈或节奏答案时代替该答案的关键词规则；见[决策模型没有给出答案时](#when-the-decision-model-gives-no-answer)。 |
| `calibration_id`、`priors_file` | 占位比率 | 策略为每个步骤打分所用的基础成功率，以及文件必须声明的校准。 |
| `priors` | 无 | 不用文件、直接写在配置里的同一组比率，由 `calibration_id` 命名。 |
| `value_usd` | `1` | 一条指令一次解决的价值，用来权衡质量与花费。 |
| `decisions[].session_policy.value_usd` | `value_usd` | 某个决策匹配的指令的同一价值，例如代码比闲聊更高。 |
| `margin_usd` | `0.02` | 其他动作的得分必须比 keep 高出多少。 |
| `failover.enabled`、`failover.cooldown_seconds` | `false`、`600` | 服务端错误后先对路由到的模型重试一次，再让会话切换到其他厂商；十分钟内第二次出错后在这段时间内避开该厂商（首次出错后避开一分钟）；见[服务端错误后的故障转移](#failover-after-a-server-error)。 |
| `fresh_gate.calibration_id`、`score_threshold`、`type_threshold`、`code_harnesses` | 无、无、`0.5`、无 | 起步门槛的标定：让编码工作从门槛模型起步的最低分数、任务类型答案判为 `code` 所需的把握，以及其指令算作编码工作的 harness；见[新任务的起步门槛](#the-fresh-gate)。 |
| `decisions[].session_policy.mode` | `mode` | 某个决策所匹配指令的策略模式，例如只在一个 A/B 组的决策上用 `apply`，其余决策仍为 observe。 |
| `decisions[].session_policy.fresh_gate` | 无 | 为某个决策开启起步门槛：它的 `mode`（`observe` 或 `apply`）、门槛通过的新任务起步的 `model`，以及其余新任务起步的 `otherwise` 模型。 |

无论是否有决策读取这些问题，策略都会在 recipe 路由的每条指令上提出它们。与该指令其他问题读取相同输入的问题，会共享它们的那次调用。以下情况配置会被拒绝：

- 有规则读取 `input.session_memory`，但会话策略未启用；
- 启用了会话策略，但没有启用 `global.router.learning` 及其保护——记忆保存在保护键之下；
- `input.session_memory` 用在响应阶段的规则或 span 问题上。

策略是全局的，而它的问题属于路由智能体会话的 recipe，所以没有任何 recipe 声明的 `questions` 条目不会记录任何内容，没有任何 recipe 声明的 `cues` 条目也永远不会匹配；Router 在加载配置时会记录一条警告。

## 决策模型读到什么 {#what-the-decision-model-reads}

使用 `input.session_memory: segment` 和 `render: text` 时，状态以 `Session tasks:` 段开头。在会话的第四条指令（前面有一个旁支问题）时，它读到：

```text
Session tasks:
Active task (1 instruction): decision=work model=worker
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

- 先是打开的任务，然后是最多三个更早的任务，最近的在前，编号 1 到 3：continuity 答案用编号 `returns:1` 到 `returns:3` 指出它回到的任务。每行给出其第一条指令匹配的决策、策略记录的角色答案（如有），以及其最后一个回答所用的模型。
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
| 一条用户指令，在其决策之后 | 新记录：匹配的决策和各个答案。上一条记录以这条指令的反馈答案、打断和重复结束。指令被放到一个任务上：`continues` 和 `related` 保留打开的任务，`returns:1` 到 `returns:3` 重新打开摘要列表中该编号的更早任务，不带编号的 `returns` 重新打开最近的更早任务，`new` 打开一个新任务，没有答案时保留打开的任务。 |
| 其工具循环的一轮 | 这一轮到目前为止的工具结果和失败数，以及最后一次测试运行（见[了解本轮进展](../signal/heuristic/conversation#read-how-the-turn-is-going)）。不提出任何问题。 |
| 开启 `failover` 时，某个厂商上游返回的服务端错误 | 该厂商，在冷却期结束前一直避开。 |
| 每个响应 | 它的模型、effort、token 和成本，以及该模型温热的提示缓存：最近使用时间、持有的前缀和从缓存读取的比例。 |

- **上限。** 最多 16 条记录、8 个任务和 8 个温热模型，或者 `max_instructions`、`max_segments` 和 `max_warm_models` 设定的数量。编码超过 `max_bytes` 时，先丢弃最旧的记录，再丢弃最久未用的已关闭任务。没有任何更新会随会话增长。
  - 一条带工具结果的指令记录约占 290 字节，因此在任务和温热模型都满时，4096 字节大约能放 8 条这样的记录。
  - 设定保留更多的记忆也必须给足字节：校验要求 `max_bytes` 至少为 256 × `max_instructions`、512 × `max_segments` 和 512 × `max_warm_models` 三者中的最大值，默认值对应 4096。
- **键。** 记忆保存在会话的保护键之下，所以被保护单独区分的子智能体或旁路请求有自己的记忆。没有客户端重复发送的会话的请求不保留记忆。
- **副本。** 记忆是一个会话 memo。使用 `global.router.learning.state_store.backend: redis` 或 `global.stores.redis` 时，每个 Router 都能读到另一个 Router 写下的记忆，其键是会话键的哈希。
- **存储流量。** 每个请求读一次，每条指令和每个响应各写一次。

## observe 模式下的策略 {#the-policy-in-observe-mode}

在持有某个步骤的会话的每条指令上，策略为它在匹配决策的阶梯（`modelRefs` 带 rung 的决策）上从该步骤出发能做的事打分。它记录自己的选择，但不执行其中任何一个。

| 动作 | 步骤 |
| --- | --- |
| `keep` | 持有的步骤。 |
| `effort_up` | 同一模型在阶梯上的下一个 effort。 |
| `model_up` | 阶梯上往上的下一个模型。 |
| `next_model` | 最近的另一个模型。 |
| `down` | 往下一步。 |
| `fresh` | 决策为这条指令选择的模型。 |
| `return` | 上一次服务该指令所回到任务的步骤。 |

每个动作的效用（以美元计）为 `value_usd · P − tokens − cache − latency − friction − hysteresis`，若匹配的决策设置了 `session_policy.value_usd` 则用它：

- `P` 是这条指令在该步骤上一次成功的概率：先验中对应该步骤在阶梯上的位置（bottom、middle 或 top）和指令复杂度的比率。对于 `keep`，持有步骤的比率会随不利证据变化：否定的回答（完全置信时似然比为 4.7，低于 0.6 时更小）、任务中更早的否定、上一条指令失败的工具结果（一次为 1.6，两次及以上为 3.4）、失败的测试运行、打断和重复。continuity 答案在 `continues` 和 `related` 上的权重把这个比率与基础比率混合。
- `tokens` 是这条指令按该步骤价格的预期请求成本，会话的提示从缓存读取。
- `cache` 是在缓存冷的模型上写入提示的一次性成本，相对于 `keep`。harness 的静态前缀（其系统提示和工具）视为温热：Claude Code 约 21,800 个 token，OpenClaw 约 10,000 个。
- `latency` 是冷的部分带来的首字节成本。
- `friction` 对同一 API 格式的另一个模型为 $0.02，对另一种格式为 $0.05。
- `hysteresis` 对回到会话在最近四条指令内离开的模型为 $0.02。

之后按以下规则选择：

- 明确的要求优先：`faster` 在 `down` 和 `fresh` 之间选择，`deeper` 在 `effort_up` 和 `model_up` 之间选择，换一种方法则选 `next_model`。只有当这些都不在阶梯上时，会话才保持其步骤。
- `down` 需要新任务或对速度的要求，`fresh` 需要新任务。
- 切换之后，步骤保持一条指令，除非出现新的否定回答、工具失败或失败的测试。四条指令内最多切换两次。
- 其他动作必须比 `keep` 高出 `margin_usd`。

### 决策模型没有给出答案时 {#when-the-decision-model-gives-no-answer}

策略在每条指令上读取 [`config/fragments/signal/keyword/session-cues.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/keyword/session-cues.yaml) 中的会话提示语。当决策模型漏掉连续性、反馈或节奏（`pace`）答案时，匹配到的提示语代替该答案，策略和记忆都这样读取：连续性和反馈以 0.8 的概率代替，节奏则直接作为节奏本身：

| 提示语 | 连续性 | 反馈 | 节奏 |
| --- | --- | --- | --- |
| `back` | `returns` | | |
| `side` | `related` | | |
| `satisfied` | `continues` | `positive` | |
| `wrong` | | `negative-explicit` | |
| `reask` | | `negative-implicit` | |
| `faster` | | | `faster` |
| `deeper` | | | `deeper` |

back 或 side 提示语优先于常常一起出现在开头的 satisfied 提示语，所以 "OK, back to the cache module" 读作 returns。re-ask 提示语，即以再要一次上一个回答开头的指令（如 "Can you go through that once more, carefully?"），无论决策模型怎么回答都算作重复，所以被读作 neutral 的再问一遍仍算作对持有步骤不利的证据。节奏提示语就是用户的明确要求，所以选择只限于满足它的动作；同时匹配 faster 和 deeper 提示语的指令两者都不算。没有提示语时答案保持为空：指令延续当前任务，只有工具和测试结果、打断和重复算作证据。无论哪种情况，记忆中该指令的记录都写 `source: fallback`，trace 写 `fallback: true`。策略不读取的问题没有可漏掉的答案。

当每次决策调用都失败或超时时也是如此；在一个不提出策略任何问题的 recipe 上（例如决策模型宕机时网关转发到的 recipe）同样如此：recipe 声明的提示语仍会代替答案，代替了答案的提示语算作回退，工具循环的结果和测试运行仍会结束每条指令并算作证据。

Replay 在 `session_policy.utility` 下记录这个决定，只有标签和数字。有记忆的会话的每条指令都有一条：策略无可打分的指令（例如会话的第一条）只记录其答案和证据，没有动作。对于一个持有阶梯最便宜步骤、第一个回答没有从缓存读取任何内容的会话中的 "That's wrong: the entry never expires."，它记录：

```json
{"version": 1, "mode": "observe", "calibration_id": "placeholder@0", "value_usd": 1, "instr": 2,
 "held": {"model": "fast", "rung": 0},
 "evidence": {"negatives": 0, "negative": 0.9, "tool_results": 0, "tool_failures": 0, "gap_odds": 1.443333, "continuing": 0.9, "p_warm": 0, "prefix_tokens": 30200},
 "actions": {"keep": {"p": 0.443349, "quality": 0.443349, "tokens": 0.02256, "cache": 0, "latency": 0.00302, "friction": 0, "hysteresis": 0, "u": 0.417769},
             "model_up": {"p": 0.88, "quality": 0.88, "tokens": 0.06768, "cache": 0.06946, "latency": 0.00302, "friction": 0.02, "hysteresis": 0, "u": 0.71984}},
 "steps": {"keep": {"model": "fast", "rung": 0}, "model_up": {"model": "sonnet", "rung": 1}},
 "chosen": "model_up", "runner_up": "keep", "margin": 0.302071}
```

记忆中这条指令的记录以 `chosen` 保存所选动作。先验文件是 JSON，包含它声明的校准，以及每个位置和复杂度的比率：

```json
{"calibration_id": "bench@2026-12",
 "success": {"bottom": {"easy": 0.95, "medium": 0.75, "hard": 0.45},
             "middle": {"easy": 0.96, "medium": 0.88, "hard": 0.70},
             "top": {"easy": 0.97, "medium": 0.93, "hard": 0.85}}}
```

同一组比率也可以写成内联的 `priors`，适用于渲染自身配置、不挂载其他文件的部署：

```yaml
global:
  router:
    learning:
      protection:
        session_policy:
          calibration_id: bench@2026-12
          priors:
            bottom: {easy: 0.95, medium: 0.75, hard: 0.45}
            middle: {easy: 0.96, medium: 0.88, hard: 0.70}
            top: {easy: 0.97, medium: 0.93, hard: 0.85}
```

没有 `priors_file` 或 `priors` 时，策略读取按此顺序排列的占位比率 `placeholder@0`。在基准测试的文件替换它们之前，它的选择仅供分析。

## 路由记忆 API {#routing-memory-api}

管理 API 按 Router Replay 记录的内容提供每个会话的路由记忆，需要 `replay.read` 权限，只有标签和数字：

| 端点 | 返回 |
| --- | --- |
| `GET /api/v1/observability/routing-memory/sessions` | 一页会话摘要，最近活动在前：轮次、请求、任务、花费以及一直保持第一个步骤的成本、缓存读写、切换、升级和来回切换。由 `since`、`recipe`、`harness`、`min_turns`、`sort`（`last_at`、`turns`、`cost`）、`limit`（最多 200）和 `cursor` 选择。 |
| `GET /api/v1/observability/routing-memory/sessions/{ref}` | 一个会话：每条用户指令一个轮次，包含其答案、策略的决定和每个动作的效用、其循环的工具与测试结果、按部分划分的成本和结果；它的任务以及任务之间的返回；以及步骤之间的移动。最多 500 个轮次，取最近的。 |
| `GET /api/v1/observability/routing-memory/fleet` | 时间窗口内的会话：按会话长度划分的缓存节省、每个 harness（使用 `group_by=recipe` 时为每个 recipe）的切换率，以及按概率分箱的反馈答案与被评判轮次的工具所显示结果的对照。 |
| `GET /api/v1/observability/routing-memory/mock` | 形状相同的确定性合成列表、会话和全局视图，用于构建和测试客户端。 |

- `since` 是从现在往回的时间窗口（`24h`、`90m`、`7d`）或一个 RFC 3339 时间；会话列表和全局视图默认读取最近 24 小时，在存储中按记录时间过滤，最长可到保留期。单个会话的视图在该会话于窗口内活跃过时显示其全部轮次。
- 会话列表和全局视图使用其窗口最近一次完成的扫描作答；读取发现该扫描已超过 30 秒时会在后台启动一次刷新，并仍用它作答，因此读取从不等待扫描。`refreshed_at` 表示该扫描完成的时间，`since` 表示其窗口的起点。某个窗口的第一次读取最多等待其扫描 2 秒，否则返回 503，稍后重试即可。
- `ref` 是会话 ID 在 `USER_SCOPE_NAMESPACE_SECRET` 下的 HMAC，16 个十六进制字符；任何响应都不携带会话 ID、指令的哈希或对话中的文本。
- `live` 表示会话的最近活动在记忆的 TTL 之内。
- 一个轮次的工具与测试结果是下一条指令的决定所读取的结果，所以会话的最后一个轮次不显示它们。在有策略执行动作之前，`always_best` 重复实际成本。
- 决策模型作答时轮次的 `source` 为 `system_one`，由确定性回退代替时为 `fallback`。回退的 `fallback_cause` 为 `unavailable`（决策调用超时、被拒绝或遇到断开的熔断器）、`unanswered`（recipe 提出的问题没有得到答案）或 `cue`（在没有提问的地方由提示语代替）。会话策略没有记录任何内容的轮次（例如策略开启之前的轮次）为 `unrecorded`，不算回退。
- 全局视图的 `fallbacks_rate` 和 `unavailable_rate` 是占其 `recorded_turns` 的比例；`unrecorded_turns` 统计其余轮次。
- 会话的 `client_protocol` 是其客户端调用 Router 所用的线格式：`openai.chat.v1`、`openai.responses.v1` 或 `anthropic.messages.v1`。每条 Replay 记录都会写明；Router 开始写明之前的记录取其工具轨迹第一步写明的格式，或在它接续之前的响应时取 Responses，否则不出现该字段。
- 会话的轮次是其主 agent 的用户轮次。子代理的调用、旁路请求（标题、上下文压缩或探测请求）和 Looper 跳转计入它们运行时所在的轮次，计入其 `requests` 和花费，不改变步骤，因此不会增加切换或来回切换。只有在窗口内没有任何主 agent 调用时，它们才各自显示为轮次。
- 轮次的 `held_requests` 统计其中被保护机制沿用其指令决策的工具请求数。
- 轮次的 `failover` 只在有故障转移时出现：
  - `moved` 是会话故障转移把选择从被避开的厂商移走的记录，含该 `vendor`、`from` 和 `to`；
  - `fallback_requests` 统计由回退在另一个模型上回答的请求数，`served_by` 是回答其中最后一个请求的模型；
  - `retried_same_model` 表示先重试了路由到的模型，`anchor` 是厂商冷却期结束后会话回到的步骤。
- 轮次的 `unscored_reason` 说明会话策略为何没有为它的任何动作打分。已打分的轮次以及记录无法说明原因时不出现该字段：
  - 策略记录的 `first_instruction`、`no_held_step`（会话没有可据以打分的步骤）或 `no_decision`（匹配的决策没有列出模型）。Router 开始记录原因之前的记录只会根据指令序号显示 `first_instruction`。
  - 轮次的第一条记录没有策略轨迹时：`tool_turn`（保护机制让该请求沿用其指令的决策）、`subagent` 或 `side_request`（标题、上下文压缩或探测请求；出现在没有主 agent 调用的窗口中）或 `policy_off`（记录时没有会话策略）。
- Agent 运行 API（`GET /api/v1/observability/replays/runs` 和 `/replays/run`）为每个会话给出 `routing_memory_ref`，即它在此处的 `ref`，使一次运行可以链接到它的路由记忆。

## 服务端错误后的故障转移 {#failover-after-a-server-error}

网关某条路由后面的一个模型返回空的 500 时，同一请求在这条路由的其他模型上往往也会这样失败。开启 `session_policy.failover.enabled` 后，Router 会为它记住的会话据此处理：

- **先对路由到的模型重试一次。** 路由到的模型的调用若在任何回答字节之前失败，会在请求的预算之内，对同一模型和同一发布方再发一次，然后才会回退。这适用于 `500`、`502`、`503` 或 `529`（无论响应体说了什么），也适用于后端拒绝或重置的连接。Router 在重试前等待 250 毫秒；如果响应的 `retry-after` 或 `retry-after-ms` 要求更久，则最多等待两秒。重试成功时，会话留在路由到的模型上，也不开始冷却期；重试失败时，按下文回退。重试不计入回退的 `max_attempts`（它统计的是候选），所以重试失败后，决策的其他候选仍然可用。
  - **不会重试的情况：** 超过十秒才失败或已超时的调用；`429`，客户端会按它的 `Retry-After` 自行等待；要求等待更久，或以 `x-should-retry: false` 要求不要重试的响应；以及其他状态码，例如 `501` 或 `504`。
  - **只有一个模型的决策** 没有回退，但在独立网关中，它的模型同样会得到这次重试。如果重试失败，客户端会收到那次失败，以及其中的 `retry-after` 和 `x-should-retry`。
- **请求的回退**先尝试另一个厂商的候选，按与失败步骤的阶梯距离由近到远，然后按决策的顺序尝试其余候选。模型的厂商是其模型卡的发布方（`providers.models[].publisher`，或其目录卡片的发布方），所以一个厂商的错误不会影响同一条网关路由后面的其他厂商。模型卡未写发布方的模型，以其后端（即其熔断器所统计的那个）作为厂商。LoRA 适配器的模型卡是其基础模型的；由于多个基础模型可能声明同名的适配器，一次错误计入实际处理它的模型卡和后端。
- **会话避开该厂商**：首次服务端错误后避开一分钟；若该厂商在上次错误后十分钟内再次出错，则避开 `cooldown_seconds`。因此一次偶发的抖动只会让会话在回退模型上停留约一分钟。同一请求在同一厂商上的多次错误只计一次；短于一分钟的 `cooldown_seconds` 按设定值生效。冷却期内，落到该厂商的选择会移到决策阶梯上另一厂商、阶梯距离最近的候选；持有在该厂商某个模型上的指令不会被放回去。被硬锁定的选择不会移动。
- **中途断开的回答**已有一部分到达客户端，所以请求内不会回退，由客户端再次请求。第一次重试仍发往同一模型。若该厂商在十分钟内第二次断开回答或以其他方式出错，会话在 `cooldown_seconds` 内避开它，这条指令余下的部分（包括它的工具循环）转到另一厂商、阶梯距离最近的候选，日志记为 `session_handed_over`。中途断开的非流式回答同样计入，以厂商自身的错误（例如 `overloaded_error`）结束或无法读取的流也计入。归因于请求的错误和限流不计入。
- **会话回到它的锚点。** 回退的回答会记下它从哪个模型接过这条指令：指令被持有的模型，或它被路由到的模型。这条指令的工具轮次留在回答的模型上，所以一个循环只会遇到一次失败，而不是每个轮次一次。该厂商冷却期结束后的第一条指令，只要会话仍在回答的模型上，就会回到锚点；在此之前，会话策略按锚点的步骤打分。没有开启故障转移时，受保护的会话在下一条指令就回到锚点。
- 当回退的回答持有当前步骤时，记忆中的当前步骤记为 `how: failover`。
- **Replay 记录故障转移做了什么。**
  - 被移动的选择记在 `session_policy.failover.moved` 下，含 `vendor`、`from` 和 `to`。
  - 请求的回退结果记录响应返回过程中发生的事：每次尝试的厂商（`publisher`，模型卡写了发布方时才有）、对路由到的模型的重试（`retry_same_model`，也记在其执行记录中的那次尝试上）、锚点（`anchor_model`、`anchor_effort`）以及回答的模型（`served_by_fallback`）、会话开始避开的厂商及其冷却期（`avoided`），以及回退链是否被重排（`reordered`）。
  - 回到锚点的指令记为 `session_action: restore_anchor`，`session_reason` 为 `vendor_cooled_down`，未开启故障转移时为 `new_instruction`；仍被避开锚点的指令记为 `session_reason: anchor_cooling_down`。

与策略的 observe 模式不同，故障转移会改变路由，所以默认关闭。哪些状态码会触发回退仍由回退策略的 `retryable_status_codes` 决定：故障转移只决定回退尝试候选的顺序，也只有触发了回退的服务端错误才会开始冷却期。要让空的 500 触发故障转移，请把 `500` 列进去。

## apply 模式 {#apply-mode}

在 `apply` 模式下，策略的选择会改变路由。对于 apply 模式的决策（`decisions[].session_policy.mode`，否则为策略的 `mode`）匹配的指令，Router 在选择时从会话持有的步骤出发为策略打分，并选择策略选中的步骤：保持当前步骤、在推理强度或模型上升一级、降一级、换到下一个模型、采用决策自己的选择（`fresh`），或回到更早任务的步骤。它在起步门槛之后、故障转移之前运行，故障转移仍会把选择移出冷却中的厂商。

- 尚未持有步骤的会话保持决策自己的选择。
- 工具轮次保持其持有的决定。
- 被硬锁定的选择不变。
- 请求无法在选中的步骤上得到服务时，选择保持原样。

trace 记为 `mode: apply` 并说明是否 `applied`；未应用时附 `apply_reason`（`not_eligible`、`hard_locked`），选择方法记为 `session_policy`。决策自己的 `mode` 无论哪种都会覆盖策略的模式，所以一个 A/B 组可以 apply，其余的仍然 observe。

## 新任务的起步门槛 {#the-fresh-gate}

新任务从哪个模型起步，决定了会话的大部分开销。当决策模型的回答表明较小的模型足够可能成功时，起步门槛（fresh gate）让新的编码任务从较小的模型起步，其余新任务从较大的模型起步。它的阈值来自一次标定，所以开启它的决策按证据而不是按阶梯顺序决定任务的起步模型。

在设置了 `session_policy.fresh_gate` 的决策上，开始一个任务的指令（会话的第一条，或连续性答案判为 `new` 的指令）依次经过：

- **是否是编码工作？** 它的 harness 属于 `fresh_gate.code_harnesses`（例如 Claude Code 或 Codex）时是；任务类型答案给 `code` 的概率不低于 `type_threshold` 时也是。
- **它的分数**是 P(complexity: easy) + P(role: ask) − P(complexity: hard)，来自 `questions.complexity` 和 `questions.role` 指定的规则。
- **它起步的步骤**：分数不低于 `score_threshold` 的编码工作从决策的 `model` 起步，其余从其 `otherwise` 模型起步。

从门槛的 `model` 向上的移动（例如用户说回答错了之后的 retention 移动）会去它的 `otherwise` 模型，而不是下一级阶梯；策略也在那里评估 `model_up`。

`observe` 只记录门槛会怎么做。`apply` 按它路由：当请求能在门槛的步骤上得到服务且选择未被硬锁定时，选择移到该步骤，选择方法记为 `fresh_gate`。延续中的指令、工具轮次和 retention 移动不经过门槛。

Replay 在 `session_policy.fresh_gate` 下记录门槛：

- 它的 `mode` 和 `calibration_id`；
- 指令是否是编码工作（`code`）以及依据（`type_source`，附 `harness` 或 `p_code`）；
- `score` 与其 `threshold`，以及 `pass`；
- 任务起步的 `model`，以及是否 `applied`；apply 模式没有移动选择时附 `reason`。

```yaml
global:
  router:
    learning:
      enabled: true
      protection:
        enabled: true
        session_policy:
          enabled: true
          questions: {complexity: complexity, role: role, task_type: task_type}
          fresh_gate:
            calibration_id: example-gate@1
            score_threshold: -0.8
            type_threshold: 0.5
            code_harnesses: [claude_code, codex, opencode, openclaw]
recipes:
  - name: default
    decisions:
      - name: work
        modelRefs: [{model: haiku}, {model: sonnet}, {model: opus}]
        session_policy:
          fresh_gate: {mode: observe, model: haiku, otherwise: sonnet}
```

阈值属于经基准标定的决策模型回答：换了决策模型，或改了它的问题措辞，都需要重新标定。

## 限制 {#limitations}

- 只发送 `previous_response_id` 的 Responses 链不携带更早的指令。只有当 Router 从其响应存储中展开历史时，它的指针才能被解析；否则它的任务只得到标签行。
- 返回用摘要列表中的编号指出任务，只有读取 `session_memory` 的问题能看到这个列表。没有列表时，返回就是 `returns:1`，即最近的更早任务；back 提示语给出的不带编号的 `returns` 也是如此。
- observe 模式只记录，不路由。记忆的摘要会改变读取它的规则的答案，所以只在希望这些规则的答案看到会话任务的地方给它们加上 `session_memory`。
