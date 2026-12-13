---
is_mtpe: false
translation:
  source_commit: "588a18598de17d0ae446c10c65bc5ba283cf10ec"
  source_file: "docs/tutorials/signal/heuristic/conversation.md"
  outdated: false
---

# 会话信号 {#conversation-signal}

## 概览 {#overview}

`conversation` 按聊天结构与协议事实路由，例如消息数量、开发者指令、可用工具、显式工具使用约束，或正在进行的工具循环。在 `recipes[].signals.conversation` 下定义这些规则。

该族为启发式：检查请求的 `messages[]` 与 `tools[]` 数组，不做任何模型推理。

## 主要优势 {#key-advantages}

- 无需关键词启发式，即可把智能体式（工具密集）请求路由到有能力的模型。
- 在结构层面区分单轮与多轮对话。
- 对已解析的请求字段做内存扫描；不需要模型推理。
- 产生命名信号，投影与决策可像其他族一样消费。

## 解决什么问题？ {#what-problem-does-it-solve}

现代 LLM 请求的形态差异很大。简单的「2+2 等于几？」与带开发者指令、三个工具定义、多轮工具调用循环的智能体编程会话，结构完全不同。`conversation` 把这些结构差异变成稳定命名信号，使决策树能把每种形态路由到合适的模型档。

## 何时使用 {#when-to-use}

在以下情况使用 `conversation`：

- 路由依赖对话深度（单轮 vs 多轮）
- 带工具定义的智能体请求应走向更强模型
- 开发者消息的存在会改变路由策略
- 需要统计工具调用循环以检测复杂智能体工作流

## 配置 {#configuration}

```yaml
recipes:
  - name: default
    signals:
      conversation:
        - name: multi_turn_user
          description: At least two user messages.
          feature:
            type: count
            source:
              type: message
              role: user
          predicate:
            gte: 2
        - name: has_developer_message
          description: Request includes a developer message.
          feature:
            type: exists
            source:
              type: message
              role: developer
        - name: tool_heavy
          description: Three or more tool definitions.
          feature:
            type: count
            source:
              type: tool_definition
          predicate:
            gte: 3
```

## 特征类型 {#feature-types}

| `feature.type` | 说明 | 是否需要谓词？ |
|---|---|---|
| `count` | 统计匹配项。返回原始整数。 | 是 |
| `exists` | 至少一项匹配则返回 1.0，否则 0.0。 | 否（隐式布尔） |

## 源类型 {#source-types}

| `source.type` | 可选 `role` | 说明 |
|---|---|---|
| `message` | `user`、`assistant`、`system`、`developer`、`tool`、`non_user`，或空（全部） | 统计消息，可按角色过滤。 |
| `tool_definition` | — | 统计请求级 `tools[]` 数组中的条目。 |
| `tool_choice_required` | — | 请求协议要求工具调用（含命名工具选择）时返回 1。 |
| `tool_choice_none` | — | 请求协议显式禁止工具调用时返回 1。 |
| `assistant_tool_call` | — | 统计所有 assistant 消息中的 `tool_calls`。 |
| `assistant_tool_cycle` | — | 统计 `tool` 角色消息（已完成的工具结果）。 |
| `active_tool_loop` | — | 请求尾部仍在继续工具循环时返回 1：最后一条 assistant 消息请求工具、最后一条消息是工具结果，或最近用户轮次紧跟工具结果。会话中的系统消息（Claude Code 会把它插在工具结果或用户消息之后）会被跳过。更早未匹配或已完成的调用不会让后续轮次保持在工具循环中。 |
| `flow_tool_state` | — | 仅当请求以携带可恢复工作流状态的 Router Flow 工具结果结尾时返回 1。历史 Flow 工具结果不匹配。 |
| `invalid_tool_call` | — | 统计最后一条 assistant 消息中参数缺少所声明工具 schema 必填属性（或根本不是 JSON 对象）的工具调用数。 |
| `failed_tool_result` | — | 统计当前用户轮次中、自最近一次连续两个成功结果以来失败的工具结果数。参见[工具调用持续失败时升级](#escalate-when-tool-calls-keep-failing)。 |
| `failed_test_result` | — | 统计当前用户轮次中、自最近一次摘要未报告失败的运行以来，摘要报告失败的测试运行数。参见[了解本轮进展](#read-how-the-turn-is-going)。 |
| `repeated_tool_read` | — | 当前连续重复读取的次数：操作参数和非空结果相同，调用已完成且顺序执行。参数、结果或用户指令改变，以及写操作、轮询、未完成或并行调用，都会中断计数。 |
| `completed_tool_call` | — | 当前任务用户指令之后已完成且配对无歧义的工具调用数，可用于阻止仅凭问题描述触发基于观察的规则。 |
| `tool_argument_repair` | — | 统计同一个明确命令连续仅因缺少描述性标签而被拒绝的次数。成功重试或不同操作会重置；缺少实际操作参数、执行失败、并行和未完成调用不满足该条件。 |
| `unresolved_test_failure` | — | 尚未通过对应复测的测试范围数。其他测试通过不会清除这些失败。 |
| `recent_tool_error` | — | 最近两次已完成调用中尚未恢复的操作错误数。离开该窗口不代表错误已经解决。 |
| `tool_repair_failure` | — | 最近工具批次中的新修复失败：同一操作或检查顺序重试仍失败，或识别到编辑后的测试失败。旧失败和首次基线失败不计入。 |
| `tool_failure_recovered` | — | 最近工具批次中，通过对应验证而解除的操作或检查失败数。只表示该范围恢复，不代表整题完成。 |
| `tool_timeout` | — | 最近完成的工具批次中，前台 shell 报告的超时次数。单有时限参数、警告或终止信号不计入。 |
| `pre_edit_repeated_output` | — | 识别到首次修改前，连续得到相同非空结果的前台试算次数。不同参数仍是不同操作。 |
| `tool_failure_review` | — | 恰有一个局部修复结果需要语义判别时返回 1，对应 System One 的同名独占输入；否则为 0。 |
| `tool_evidence_incomplete` | — | 调用与结果配对缺失或有歧义、调用尚未完成、活动失败证据不完整时返回 1。不能将不完整历史当成验证成功。 |
| `interrupted_turn` | — | 自助手上次发言以来用户停止了助手（由 harness 在对话中标记）时返回 1。 |
| `repeated_instruction` | — | 当前用户指令重复了前一条指令时返回 1。 |
| `turn_index` | — | 会话内从零开始的用户轮次索引。工具延续（工具结果，包括客户端作为用户内容发送的工具结果文本）归入发起它们的用户消息，与 router-replay 的轮次语义一致。看不到用户历史时为 0。 |
| `session_history_tokens` | — | 请求携带的对话历史（不含当前用户消息）的估计 token 数。看不到历史时为 0。 |

要按请求中的图像路由，请使用 `modality: image` 的 [`input_modality`](./input-modality) 规则。

### 重复读取时升级，验证恢复后降级 {#recover-from-repeated-reads-and-return-after-verification}

这些信号复用 Router 按调用 ID 配对的工具证据，不需要模型推理，也不需要开启会话保护。
`repeated_tool_read` 达到阈值后，只要相同读取仍返回相同结果，就会持续匹配。
可以设置优先级更高的预算规则，通过 `fast_response.block: true` 在救援耗尽时返回错误，
避免生成看似成功的固定答案，或悄悄降回较弱模型继续循环。

支持 `read`、`read_file`、`cat`、有界的 `head` 和 `tail`、数字范围 `sed -n`、
列目录、简单的 `grep` 或 `rg` 搜索及 `pip list`。以管道、`&&` 或分号连接的命令
需要逐段符合读取规则。允许开头的 `cd dir &&`，以及将标准错误重定向到
`/dev/null` 或标准输出。出现写操作、未知命令、命令替换或持续跟踪日志时中断计数。
描述文字和超时设置不参与操作身份；工作目录、环境和实际参数参与。
仅统计顺序完成的调用；历史压缩可能隐藏原有重复。

Harness 可将 Chat Completions 参与者名称设为 `vsr_runtime`，标记仍属当前任务的用户角色通知；它不会重置工具进展计数和任务观察窗口。该标记由调用方提供，不是认证身份。未标记的旧版 DSH 重复提醒，只有完整格式、操作及重复次数与实际完成的相同读取和结果一致时才会被识别。未知格式、引用的提醒和普通用户指令仍保持正常重置行为。

`unresolved_test_failure` 按验证范围跟踪失败，不会因为另一项测试通过就清空全部失败。
System One 的 `recent_tool_calls`、`active_tool_failures` 读取相同证据。
除标准测试摘要外，还支持能够识别导入测试模块的 Python 直接调用测试循环。
具名 PASS 只解除同一执行环境中的对应测试；XFail 或跳过不新增意外失败，也不能解除此前的真实失败。
解析摘要和工具证据时忽略终端颜色、粗体控制码。
不完整运行不能证明恢复，未知脚本、命令成功和无关测试通过也不能证明整题修复完成。
语义行为与任务要求不符的情况，仍需要结合任务目标判断。

如果只希望新失败触发升级，应使用 `tool_repair_failure`，而不是让
`unresolved_test_failure` 将所有后续轮次持续分给强模型。对应验证通过会重置该范围的
失败重试记录，无关测试通过不会。中间读取可以回到普通模型，同时仍保留未解决失败。
事件只描述当前任务最近的助手工具批次；缺失、未完成或配对不明确的调用会抑制事件，
不能视为恢复。可识别的修改包括显式编辑、写文件工具和直接 patch 命令，不包含任意 shell 脚本。

`tool_timeout` 识别结果末尾的 `[timed out after 5000ms]` 等执行器标记，
也识别简单 `timeout` 命令的退出码 124。管道末段可能掩盖首段退出码，
Recipe Lab 可选的 Bash 采集脚本会在对应工具结果里保留该信息。
即使整条管道退出码为零，也不能用超时结果解除已有的测试失败。
超时信号只针对当前批次，下一次普通结果不会重复触发。该信号依赖调用方提供的证据。

在首次修改前，`pre_edit_repeated_output` 用来捕捉换参数后仍得不到新信息的试算。
它识别简单的限时执行以及使用 `-c`、`-e`、`--eval` 的内联求值。
可执行程序与工作环境必须一致。结果变化、插入读取或验证通过会中断计数。
识别到修改后，本轮用户任务不再使用这个计数。脚本也可能在输出不变时取得进展，
建议仅在 `{gte: 4, lt: 7}` 这样的有限范围内升级，不据此阻断请求。

原生解析无法确定结果时，`tool_failure_review` 才选择一个带失败表述的局部 shell 结果：
此前需要有可见修改，或同一操作已顺序重复报告异常。读取、已知元数据修正、已识别结果、
多个待判断结果均不发送给语义模型。配合 [System One](../systemone) 同名输入，
模型只回答局部事实问题，不判断整题难度、后端能力或任务是否完成。

Recipe Lab 的可选准备脚本 `tools/recipe-lab/examples/agent-signal-ablation/recovery.py`
可基于现有双后端配方生成这些规则。它替换原强模型触发条件，保留父配置，不启用会话保护，也不启动实验。
准备和离线回放方法见该示例的 README。

### 会话位置示例 {#session-position-example}

`turn_index` 支持感知会话位置的策略，例如只有在会话越过早期的探索轮次之后，才允许走更便宜的通道：

```yaml
recipes:
  - name: default
    signals:
      conversation:
        - name: late_session
          description: Third or later user turn of the session.
          feature:
            type: count
            source:
              type: turn_index
          predicate:
            gte: 2
```

`turn_index` 统计的是用户轮次，而不是工具步骤：客户端作为用户内容发送的工具结果归入发起它的轮次，所以单条提示的编程智能体会话在整个工具循环中都保持 `turn_index: 0`。请改用 `assistant_tool_cycle` 或 `session_history_tokens` 约束智能体循环。

## 决策用法 {#decision-usage}

```yaml
recipes:
  - name: default
    decisions:
      - name: agentic_routing
        description: Send tool-heavy chats to an agent-capable model.
        priority: 100
        rules:
          operator: AND
          conditions:
            - type: conversation
              name: tool_heavy
            - type: conversation
              name: multi_turn_user
        modelRefs:
          - model: gpt-4o
```

## 工具调用持续失败时升级 {#escalate-when-tool-calls-keep-failing}

工具调用不断失败的智能体，往往用的是一个不足以胜任这一步的模型。`failed_tool_result` 规则让 recipe 把这些请求发往更强的模型，并在工具恢复正常后把会话带回。在 recipe 声明该规则、并有决策按它路由之前，什么都不会改变。

```yaml
recipes:
  - name: agent
    signals:
      conversation:
        - name: repeated_tool_failures
          description: Two tool results of the current turn failed.
          feature:
            type: count
            source:
              type: failed_tool_result
          predicate:
            gte: 2
    decisions:
      - name: escalate_on_tool_failures
        priority: 200
        rules:
          type: conversation
          name: repeated_tool_failures
        modelRefs:
          - model: premium-ref
      - name: default_route
        priority: 1
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: qwen-chat
```

**什么算失败。** Router 只读取客户端放在请求中的状态标记，从不读取错误的措辞。每个工具结果要么是失败，要么是成功，要么两者都不是；两者都不是的结果不改变计数：

- Anthropic Messages：带 `is_error: true` 的 `tool_result` 块是失败，与工具无关。Claude Code 会在命令以非零码退出、工具报告错误（如文件不存在）、工具调用未获授权，以及用户拒绝调用时设置它。Router 不读取原因，所以被拒绝的写入与失败的构建计数相同。成功是 Claude Code 的 `Bash` 工具在前台运行命令、且不带该标记的结果。其他任何工具不带该标记的结果（如一次读取，或后台命令的启动）两者都不是：它并不表明失败的工作现在成功了。
- OpenAI Responses 与 Chat Completions：工具输出没有状态字段。Router 读取的唯一标记，是 Codex 写在其 shell 工具输出上方的退出码；这些工具是 `exec_command` 与 `write_stdin`，以及较旧 Codex 版本中的 `shell` 与 `shell_command`：`Process exited with code N` 或 `Exit code: N`。该头部以 `Output:` 行结束，并且只有当该行之上的每一行都是 Codex 会写在那里的行（`Chunk ID`、`Wall time`、退出码、`Process running with session ID`、`Original token count`、`Total output lines`）时才计数。命令打印的任何内容、其他工具返回的任何文本都无法冒充状态。退出码 0 是成功，其他任何退出码是失败，仍在运行的命令两者都不是。其他所有工具的输出两者都不是，其中包括 `apply_patch`、`update_plan`、MCP 工具，以及 Codex code mode 的 `exec` 工具——只有脚本打印出命令的退出码时，其结果才带有退出码。
- 没有该头部的 Chat 客户端永远不会升级，因为它的工具消息根本不带标记。
- classify API 读取 Chat Completions 消息，因此对 Chat 请求，它的计数方式与线上路由相同：统计 assistant 消息在 `tool_calls` 中点名该工具的 Codex shell 结果。它的消息没有 `is_error`，所以通过它发送的 Claude Code 历史不计入任何失败。

**何时开始、何时返回。** 计数按顺序遍历当前用户轮次的工具结果。一次失败加一，中间没有失败的两次成功把它重置为零，两者都不是的结果不改变计数，不随工具结果发送的用户消息开始新的轮次、从零计数。使用 `gte: 2` 时，两次失败触发升级，升级在一次成功后仍然保持，连续第二次成功之后的请求再次匹配普通决策。单次成功之间的失败会继续累计，所以交替出现的结果只升级一次并停在那里，而不是每个请求都切换模型。计数来自客户端重新发送的历史，因此不需要会话状态，在每个副本上都给出相同的答案。

**提示缓存。** 更强的模型没有缓存这段对话，所以第一个升级后的请求以冷的提示缓存开始。会话返回时 worker 是否仍持有其缓存前缀，取决于它的后端保留缓存多久。两次成功才重置，使每一轮失败在两个方向上各只切换一次。

**API 格式。** 为两个决策的模型都配置能保留客户端标记的 API 格式，否则转换会拒绝请求：发往 Chat Completions 模型的 Claude Code 请求会丢失 `tool_result.is_error`，除非 `global.router.allow_lossy_translation` 列出了它，否则 Router 会拒绝该请求。

**会话保护。** Router Learning 的保护会让会话留在其模型上（在工具循环内也是如此），但匹配决策的变化会释放它，所以升级和返回都会生效。当前模型是匹配决策的候选时，保护仍把会话留在该模型上，所以只在升级决策中列出更强的模型。如果普通决策也列出了它，返回之后会话会停留在它上面。

**查看原因。** 响应在 `x-vsr-selected-decision` 中给出决策，在 `x-vsr-selected-model` 中给出模型。回放记录在 `signals.conversation` 下列出该规则，在 `signal_values` 下以 `conversation:repeated_tool_failures` 列出计数；对有权查看的调用方，`x-vsr-trace` 在 `signals` 下列出 `conversation:repeated_tool_failures`。

## 了解本轮进展 {#read-how-the-turn-is-going}

另外三个源从客户端重新发送的对话中读出智能体的工作进展：它的测试运行是否失败，用户是否打断了它，以及用户是否再次发送了同一条指令。与 `failed_tool_result` 一样，它们不需要会话状态，在每个副本上读到的都相同。

```yaml
recipes:
  - name: agent
    signals:
      conversation:
        - name: failing_tests
          description: A test run of the current turn failed.
          feature:
            type: count
            source:
              type: failed_test_result
          predicate:
            gte: 1
        - name: interrupted
          description: The user stopped the assistant since it last spoke.
          feature:
            type: exists
            source:
              type: interrupted_turn
        - name: repeated_instruction
          description: The current instruction repeats the previous one.
          feature:
            type: exists
            source:
              type: repeated_instruction
```

**什么算一次测试运行。** 工具结果的最后 40 行中，若有一行是测试运行器结束输出时写下的摘要，且采用该运行器自己的格式，这个工具结果就是一次测试运行：

| 运行器 | 失败 | 通过 |
| --- | --- | --- |
| pytest | `=== 1 failed, 2 passed in 0.12s ===`，或 `-q` 下不带框线的同样计数，含任何失败或错误 | 同样的一行，有通过且没有失败或错误 |
| Python unittest | `Ran N tests in Xs` 之下的 `FAILED (failures=N)` 或 `FAILED (errors=N)` | `Ran N tests in Xs` 之下的 `OK` |
| go test | `--- FAIL: TestName (0.00s)`，或 `FAIL <package> <time>`、`FAIL <package> [build failed]` | 没有失败行时的 `ok <package> <time>` |
| Jest | `Tests: 1 failed, 5 passed, 6 total` | `Tests: 6 passed, 6 total` |
| Vitest | `Tests 2 failed \| 10 passed (12)` | `Tests 12 passed (12)` |
| cargo test | `test result: FAILED. ...` | `test result: ok. ...` |

以结果中的最后一个摘要为准，所以先失败、重试后通过的运行算作通过。只提到失败的输出（如日志行或任务描述）不是摘要，单独一行 `FAIL` 也不算 go 的摘要。无论是哪个工具，文本都会被读取，所以智能体获取的 CI 日志若以运行器的摘要结尾，也会计入。计数遍历当前用户轮次的测试运行：失败的运行加一，通过的运行重置为零，没有摘要的结果不改变计数，不随工具结果发送的用户消息开始新的轮次、从零计数。

**打断。** 用户停止助手时，Claude Code 会把 `[Request interrupted by user]` 或 `[Request interrupted by user for tool use]` 写成用户文本。从该标记起直到助手的下一条消息，`interrupted_turn` 都为 1，因此它描述的是用户接下来写的指令，而该指令的工具循环不再读到它。

**重复的指令。** `repeated_instruction` 把当前用户指令与前一条指令比较，忽略大小写、空白与标点。随工具结果发送的用户文本延续当前轮次，不是指令，打断标记也不是。它在该指令的整个工具循环中保持。换了说法的指令不算重复；要识别这类情况，请询问决策模型，如 [`config/fragments/signal/systemone/feedback.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/systemone/feedback.yaml) 中的 `feedback` 问题。

classify API 以同样的方式读取 Chat Completions 消息，因此对 Chat 请求，预览报告的三个值与线上路由相同。回放记录在 `signal_values` 下列出每个值，上例中即 `conversation:failing_tests`。参见 [`config/fragments/signal/conversation/turn-outcome.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/conversation/turn-outcome.yaml)。

## 依赖与限制 {#dependencies-and-limitations}

该信号检查传入的 `messages`、`tools` 与工具选择控件，但不会持久化它们。`tool_choice` 是执行约束，不是工具可用性：`required`、命名工具或 Anthropic `any` 匹配 `tool_choice_required`，而 `none` 匹配 `tool_choice_none`。现代 `tool_choice` 与旧版 `function_call` 同时存在时，以 `tool_choice` 为准。这些事实描述请求形态，不是工具安全或用户意图。请在工具边界做授权。完整示例见：
[`config/fragments/signal/conversation/agentic-shape.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/conversation/agentic-shape.yaml)。
