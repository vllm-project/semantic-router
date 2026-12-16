---
is_mtpe: false
translation:
  source_commit: "588a18598de17d0ae446c10c65bc5ba283cf10ec"
  source_file: "docs/tutorials/signal/systemone.md"
  outdated: false
---

# System One 信号 {#system-one-signal}

## 概述 {#overview}

`systemone` 向决策模型提出一个你编写的类型化问题，再把答案变成一个路由事实。你用自然语言写问题：从几个选项中选一个（`choice`）、是或否（`noul`）、刻度上的等级（`score`）、这些标签中哪些适用（`set`），或者每个标签出现在文本的什么位置（`span`）。它是[应用信号](./overview#application-signals)编译后的原语，[System One](../../system-one/overview) 一章介绍了背后的模型。

## 主要优势 {#key-advantages}

- 问题写好就能用，无需训练分类器。
- 答案带有概率，路由可以要求答案足够可信。
- 规则读取问题需要的内容：当前轮次、之前的轮次、工具结果、请求中的图片，或模型的答案。
- 针对同一请求的问题，与该请求向同一部署提出的其他问题共享一次调用。

## 解决什么问题？ {#what-problem-does-it-solve}

固定标签的分类器只能回答训练时定义的问题。System One 模型仅凭问题文本，就能回答“这需要逐步推理吗？”或“这和我们的产品有关吗？”。

## 何时使用 {#when-to-use}

当你需要对请求做出某种判断，而现有的[应用信号](./overview#application-signals)都不涵盖时使用它。长度、关键词、输入媒体、身份等结构性事实，优先使用启发式信号。[编写自定义问题](../../system-one/use/custom-questions)从一个想法一路讲到调优好的规则。

## 配置 {#configuration}

```yaml
recipes:
  - name: default
    signals:
      systemone:
        - name: needs_tools
          question:
            type: noul
            instructions: Does answering this request need a tool call?
          predicate:
            gte: 0.7
        - name: request_kind
          question:
            type: choice
            instructions: What kind of request is this?
            choices:
              - key: code
                description: Writing, reviewing or debugging code
              - key: math
                description: Mathematics or quantitative reasoning
              - key: chat
                description: Anything else
          labels: [code, math]
        - name: difficulty
          deployment: scorer
          question:
            type: score
            instructions: How difficult is this request?
            levels: [Trivial, Moderate, Hard]
          predicate:
            gte: 1.5
    decisions:
      - name: hard-code
        priority: 200
        rules:
          operator: AND
          on_unknown: no_match
          conditions:
            - type: systemone
              name: request_kind
              label: code
            - type: systemone
              name: difficulty
        modelRefs:
          - model: large-coder
global:
  model_catalog:
    deployments:
      scorer:
        provider: model_runtime
        artifact: vllm-sr/Decision-2.0-Kai-0.6B
```

没有 `deployment` 的规则询问决策模型 `global.model_catalog.system.decision_model`（除非另行选择，否则为 vela3-fast）；[选择部署](../../system-one/deploy/deployments)介绍了本地、挂接和远程模型。部署必须能回答规则的问题类型，否则配置加载时会被拒绝。vela3-fast 回答 `choice`、`noul` 和 `span` 问题，并把 `set` 问题拆成每个标签一个 `noul` 来回答，但不回答 `score` 问题，所以 `difficulty` 询问的是一个 Decision 2.0 部署。

为早期版本编写的配置把这个信号命名为 `decision`（`recipes[].signals.decision` 和 `type: decision` 条件）。它们仍能加载，但会给出 `renamed_signal_type` 警告，`vllm-sr config migrate` 会把它们改写为 `systemone`。

### 规则字段 {#rule-fields}

| 字段 | 含义 |
| --- | --- |
| `name` | 规则名称，供条件和投影使用。 |
| `question` | 类型化问题：`type`、`instructions`，以及它的 `choices`、`levels` 或 `labels`。 |
| `labels` | `choice`、`set` 或 `span` 规则匹配的选项。`choice` 规则上的条件仍可以指定任意选项；`set` 或 `span` 规则上的条件只能指定计入的标签。 |
| `ignore_labels` | 仅 `set` 和 `span`：永不计入规则的标签。 |
| `predicate` | 答案必须满足的概率或等级（`gt`、`gte`、`lt`、`lte`）。 |
| `deployment` | 回答问题的部署；不写时为决策模型。 |
| `stage` | `request`（默认）或 `response`。 |
| `input` | 规则在当前用户轮次之外读取的内容；见[读取当前轮次之外的内容](#read-more-than-the-current-turn)。 |
| `coverage` | `truncate`（默认）读取能放进模型输入的部分；`full` 读取全部。 |
| `on_unscanned` | 仅 `coverage: full`：无法读完整个输入的答案意味着什么：`match`、`no_match` 或 `unknown`（默认）；`best_effort` 在这里等同于 `unknown`，因为 `systemone` 规则一次调用读取其输入。 |
| `timeout_ms` | 答案的截止时间，最长 60000 毫秒；否则使用部署的值，再否则为 1000 毫秒。 |

### 规则匹配什么 {#what-a-rule-matches}

条件 `{type: systemone, name: <rule>}` 在规则匹配时匹配；带 `label` 的条件在该选项或标签匹配时匹配：

| 问题类型 | 规则匹配的条件 | 条件的 `label` 匹配的条件 |
| --- | --- | --- |
| `noul` | “是”的概率满足 `predicate`（默认 `gte: 0.5`） | （不接受 label） |
| `score` | 期望等级满足 `predicate`（必填；等级从 0 开始计） | （不接受 label） |
| `choice` | 选中的选项属于 `labels`，并且设置了 `predicate` 时其概率满足它；没有 `labels` 的规则只能通过 label 匹配 | 该 label 就是选中的选项，并且设置了 `predicate` 时其概率满足它 |
| `set` | 有计入的标签匹配 | 该标签的概率满足 `predicate`；不设置时，模型选中了该标签 |
| `span` | 有计入的标签匹配 | 带该标签的某个 span 概率满足 `predicate`；不设置时，模型找到了带该标签的 span |

`span` 规则会指出每个标签在文本中的位置，因此[脱敏插件](../plugin/masking#masking-your-own-rules)可以隐藏它找到的内容：在插件的 `rules` 中以 `{type: systemone, name: <rule>}` 指定它。

`set` 或 `span` 规则计入 `labels`（不写时为问题的所有标签），再减去 `ignore_labels`。条件可以加上自己的 `predicate`；带 `label` 的条件读取该标签的值。以下情况配置会被拒绝：`label`、`labels` 或 `ignore_labels` 中的某项不是问题的选项；条件指定了 `set` 或 `span` 规则不计入的标签（被忽略的标签，或不在其 `labels` 中的标签）；不带 label 的条件指定了没有 `labels` 的 `choice` 规则。

规则发布以下值，供条件的 `predicate` 和[投影得分](../projection/scores)读取：

| 问题类型 | `systemone:<name>` | `systemone:<name>:<key>` |
| --- | --- | --- |
| `noul` | P(是) | — |
| `score` | 期望等级 | — |
| `choice` | `labels` 中最高的 P；没有 `labels` 的规则为 P(选中) | 每个选项的 P(key) |
| `set` | 计入标签中最高的 P | 每个标签的 P(key) |
| `span` | 计入标签中最高的概率 | 该标签最可能的 span（没有时为 0） |

投影得分用 `value_source: raw` 读取它们：`name: <question>` 读取 `systemone:<name>`，`name: <question>:<key>` 读取 `choice`、`set` 或 `span` 问题的某个选项或标签。只要有被使用的投影读取它，问题就会被提出：

```yaml
recipes:
  - name: default
    signals:
      systemone:
        - name: difficulty
          deployment: scorer
          question:
            type: score
            instructions: How much reasoning does a strong expert need to answer well?
            levels: [none, a little, multi-step, expert]
          predicate:
            gte: 2
        - name: needs
          question:
            type: set
            instructions: What does a good answer need?
            labels:
              - key: deliberation
                description: a derivation, proof or careful step-by-step check
              - key: tools
                description: calling external tools or functions
    projections:
      scores:
        - name: effort
          method: weighted_sum
          inputs:
            - type: systemone
              name: difficulty
              weight: 0.3
              value_source: raw
            - type: systemone
              name: needs:deliberation
              weight: 0.4
              value_source: raw
      mappings:
        - name: effort_band
          source: effort
          method: threshold_bands
          outputs:
            - name: effort_high
              gte: 0.9
    decisions:
      - name: deliberate
        priority: 200
        rules:
          operator: AND
          conditions:
            - type: projection
              name: effort_high
        modelRefs:
          - model: large-reasoner
global:
  model_catalog:
    deployments:
      scorer:
        provider: model_runtime
        artifact: vllm-sr/Decision-2.0-Kai-0.6B
```

### 读取当前轮次之外的内容 {#read-more-than-the-current-turn}

规则读取当前用户轮次。`input` 把对话中的指定部分加入模型读取的内容：

```yaml
recipes:
  - name: default
    signals:
      systemone:
        - name: escalation
          question:
            type: noul
            instructions: Has the user asked for the same fix more than once?
          input:
            history: true
            previous_turns: 6
            tool_results: true
```

- `history`：之前的用户轮次。
- `history_turns`（0 到 32）：只读取最近 N 条之前的用户指令，而不是全部。客户端在工具结果旁发送的文本（例如 harness 的提醒）属于工具循环的延续，不算指令。它无需 `history` 即可读取历史。
- `previous_turns`（0 到 32）：最近几个轮次（用户和助手），以对话记录形式给出。
- `render`：读取内容超出当前轮次的状态以何种形式发送给模型，`parts`（默认）或 `text`；见[将对话作为一段文本发送](#send-the-conversation-as-one-text)。
- `tool_results` 读取请求中的工具结果。
- `recent_tool_calls: 2` 读取最近两次已完成的调用。路由按调用 ID 配对工具名称、目标和结果，再按发起顺序排列，并行调用逆序返回也能正确对应。取值 0 到 32，默认 0 表示关闭。
- `task_tool_calls: 12` 按发起顺序取当前用户回合中早期和近期的配对记录，取值 0 到 32，默认关闭。约三分之一名额保留早期观察，各类工具都计入。新用户指令重置窗口。
- `active_tool_failures: true` 提供最近两次完成调用中的操作错误和当前用户回合中尚未复测通过的失败摘要。同一操作明确成功才清除对应错误。配对输入适用于请求阶段以 `parts` 渲染的非 `span` 问题。
- `tool_failure_review: true` 只在相同操作连续返回相同结果、存在局部异常表述且原生状态无法判定时，提供一条局部摘要，最多 1,200 字节另加截断标记。设置 `request: false` 和 `render: parts`，其他输入留空。仅用于请求阶段的非 `span` 问题。没有符合条件的结果时跳过推理。模型答案不会清除原生失败。
- `tool_failure_probe: initial` 在首次出现可疑结果时提问。另配 `tool_failure_probe: retry` 判断同一操作重试是否失败，配 `tool_failure_probe: follow_up` 比较不同操作的结果。将三条信号按 `initial AND (retry OR follow_up)` 组合，根节点设置 `on_unknown: no_match`，单条报告就不会触发这个分支。三条规则均使用 `request: false` 和 `render: parts`，限请求阶段的非 `span` 问题，其他输入留空。
  路由器只用当前用户指令下已配对的调用重建证据。后一条结果也有可疑迹象，或同一操作明确失败时，首个问题重新读取前一条结果，当工具与完整参数相同时，只有 `retry` 检查新结果是否报错。操作不同时，只有 `follow_up` 按顺序读取两条结果，判断它们是否指向同一失败。中间出现普通结果时，先前的线索过期。未配对、并行或后台调用不能确认线索。语义判断不会清除已记录的工具失败。
- `request: false`：不读取当前用户轮次，请求阶段的规则只把它指定的之前用户轮次或工具结果作为请求读取。它需要历史输入或工具输入，不能带 `previous_turns` 或媒体输入；这些部分没有文本时，规则不会被询问，因此也不会匹配。
- `image`：请求携带的所有图片，包括之前轮次、工具结果和已生成的图片，因为后端会读取全部图片。`video`：当前轮次的视频。部署必须能读取该输入，否则配置以 `input_modality_unsupported` 被拒绝。目前还没有部署能读取音频，所以 `input.audio` 总会被拒绝。
  图片以内联的 PNG、JPEG 或 WebP data URL 读取。其他图片（例如远程 URL 或 GIF）不会被读取；部署的卡片限制了一个请求的图片数（`limits.max_images`）时，比部署读取的最新几张更早的图片也不会被读取：`coverage: full` 规则按 `on_unscanned` 的设置处理未读取的图片（见[读取完整输入](#read-the-whole-input)），其他规则读取它能读取的图片。Router 不会获取该图片，后端收到的仍是客户端发送的请求。
- `answer` 和 `context`：模型的答案及其依据上下文，仅用于 `stage: response` 规则。

读取请求相同部分的规则共享一次调用；规则读取不同部分时，这次调用是批量请求，规则读取的每段文本各占一条。

### 将对话作为一段文本发送 {#send-the-conversation-as-one-text}

读取内容超出当前轮次的规则会向模型发送一个对象状态，每种输入各占一个部分。有些部署只接受文本状态，例如网关只接受 `vllm-sr/5.0` 文本状态的 `systemone` 部署。`input.render: text` 把同样的读取内容作为一段纯文本发送，按对话顺序为每个轮次生成一个带标签的段落：

```yaml
recipes:
  - name: default
    signals:
      systemone:
        - name: role
          question:
            type: choice
            instructions: What does the instruction ask for?
            choices: [{key: plan}, {key: implement}, {key: quick}]
          input:
            history_turns: 1
            render: text
```

在智能体会话的第二条指令上，模型读到的是：

```text
Previous instruction:
Plan the cache migration.

Previous answer:
Plan: move the reads, then the writes.

Current instruction:
Now write the tests.
```

- 之前的指令是一个 `Previous instruction:` 段落。规则读取的助手轮次是一个 `Previous answer:` 段落：来自 `previous_turns`，或者是当前指令所回复的那个回答；读取之前指令的规则（`history_turns`、`history`）和 `user_feedbacks` 规则会读取它。
- 回答只发送其开头和结尾的字节，最多 2 KB，足以据此理解当前指令。
- 文本状态从不携带工具结果：配置会拒绝把 `render: text` 与 `input.tool_results` 同用、用在响应阶段，或用在 `span` 问题上（其 span 是它所读文本中的位置）。
- 只包含当前轮次的状态（例如会话的第一条指令）就是该轮次的文本，不带标签，与不设置 `render` 时相同。
- `max_state_bytes` 限制每个段落的大小：当前指令保留开头和结尾，之前的指令保留结尾；过长的状态会逐段截断，因此较长的之前轮次绝不会把当前指令挤出去。

[`user_feedbacks`](application/user-feedback) 和 [`turn_relation`](application/turn-relation) 规则同样接受 `input.history_turns`、`input.render` 和 `input.max_state_bytes`。同一部署中读取相同输入的规则（无论是 `systemone` 规则还是它们）读取同一段文本：该阶段在一次调用中，就同一个状态提出它们的所有问题。

### 读取完整输入 {#read-the-whole-input}

规则读取能放进模型输入的部分并丢弃其余部分（`coverage: truncate`）。设置 `coverage: full` 时，模型读取全部内容，超过一次输入长度时分窗口读取。当答案无法覆盖完整输入时（扫描预算耗尽、模型无法判断覆盖范围，或输入超过模型长度），`on_unscanned` 决定规则报告什么：`match`、`no_match` 或 `unknown`（默认，交给决策的失败策略处理）。Router 无法作为文本读取的工具结果（例如图片或不受支持的块），是读取 `input.tool_results` 的规则未读取的输入；没有任何决策模型能解码的图片，或比其部署读取的最新几张更早的图片，是读取 `input.image` 的规则未读取的输入。`on_unscanned` 以同样的方式处理这两种情况：

```yaml
recipes:
  - name: default
    signals:
      systemone:
        - name: account_ids
          question:
            type: span
            instructions: Which spans are account or order numbers?
            labels:
              - key: account_number
                description: a customer account or order number
          coverage: full
          on_unscanned: match
```

### 关于答案的问题 {#questions-about-the-answer}

`stage: response` 针对模型的答案提问，`input.answer` 和 `input.context` 指定它读取的内容。[`response_guard`](../plugin/response-guard) 等响应插件读取这类规则；决策的规则不能读取，因为决策在答案产生之前就完成了路由，读取它的配置会被拒绝。

### Set 和 span 问题 {#set-and-span-questions}

`set` 问题给出一组标签，询问哪些适用；`span` 问题询问每个标签出现在请求的什么位置。两者都用 `labels` 代替 `choices`，每个标签有 `key` 和可选的 `description`；针对它们的条件指定一个标签，或者不指定标签以匹配任意计入的标签：

```yaml
recipes:
  - name: default
    signals:
      systemone:
        - name: support_topics
          question:
            type: set
            instructions: Which topics does the request mention?
            labels:
              - key: billing
                description: payments, invoices or refunds
              - key: shipping
                description: deliveries, tracking or returns
              - key: other
                description: anything else
          ignore_labels: [other]
        - name: account_ids
          question:
            type: span
            instructions: Which spans are account or order numbers?
            labels:
              - key: account_number
                description: a customer account or order number
    decisions:
      - name: billing-with-account
        priority: 200
        rules:
          operator: AND
          conditions:
            - type: systemone
              name: support_topics
              label: billing
            - type: systemone
              name: account_ids
        modelRefs:
          - model: support-model
```

- `threshold`（0 到 1）为该问题替换模型自己的判定阈值。不写时模型使用其校准阈值，由它决定 `selected` 的标签和找到的 span。
- `head`（仅 `span`）在有两个 span head 的模型上指定由哪个回答：`router`（在个人数据、无依据陈述和有害片段上训练过）或 `broad`（开放式抽取）。不写时由模型按自己的规则选择。只有 Vela 2.0 0.8B、4B 和 9B 有 broad head；在其他内置模型（vela3-fast、其他 Vela 3.0 模型、Vela 2.0 0.3B）上写 `head: broad` 的规则会以 `span_head_unsupported` 加载失败。`systemone` 部署的 head 在加载时未知，由其 API 拒绝它没有的 head。
- 规则的 `predicate` 取代模型的选择：`set` 规则上的 `gte: 0.8` 匹配概率至少为 0.8 的标签。
- 没有原生 `set` 能力的模型，会在同一次调用中把 set 当作每个标签一个 `noul` 问题来回答。
- 部署不支持任何 span 问题时，`span` 规则以 `span_required` 被拒绝。默认决策模型能返回 span；d3 家族以及 Decision 1.0 和 2.0 不能。

### 模型没有给出答案时 {#when-the-model-gives-no-answer}

当模型正在加载、过载或慢于 `timeout_ms` 时，规则为未知。决策上的 `rules.on_unknown`，或条件上的 `on_error: match | no_match`，决定未知答案意味着什么。截断到部署的扫描预算只缩短规则读取的内容，不会缩短发给所选后端的请求。

要查看哪些规则匹配了，使用路由预览（`POST /api/v1/routing/preview`）；对允许查看调试响应头的调用方，也可以查看 `x-vsr-trace` 响应头的 `signals` 成员。

### 智能体会话的问题 {#questions-for-an-agent-session}

四个片段询问智能体会话的一条指令对服务该会话的模型意味着什么。它们读取上面的输入，即以一段文本读取 `history_turns: 1`，所以该阶段在这条指令的那一次调用中提出它们：

- [`pace.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/systemone/pace.yaml)：指令是否明确要求更快或更少深度（`faster`），要求更仔细的推理（`deeper`），或两者都不要求（`normal`）。
- [`continuity.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/systemone/continuity.yaml)：它是延续前一条指令的任务（`continues`），开始同一目标下的新子任务（`related`），回到前一条指令之前的任务（`returns:1` 到 `returns:3`，按该任务在会话记忆的更早任务列表中的编号），还是开始一个无关的任务或另一个话题的问题（`new`）。
- [`feedback.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/systemone/feedback.yaml)：它是说前一个回答是错的（`negative-explicit`），没明说但表明回答没有达到要求（`negative-implicit`），认可它（`positive`），还是没有评价它（`neutral`）。
- [`task-type.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/systemone/task-type.yaml)：它要求的工作类型。`code` 指编写、修改、修复、审查、测试、运行或解释代码；`knowledge` 是凭事实或推理回答的问题，即使与编程有关，只要不需要代码；`writing` 是撰写或编辑文字；`other` 是其余一切。延续性的指令沿用它所延续的工作的类型。

每个选项都引用了它的提示语，以及措辞所针对的反例。"Good. Continue with the tests" 既延续任务，也认可回答。提到失败的任务（例如 "fix anything that fails"）并没有评价回答。另一个话题的简短问题是新任务。

决策模型没有给出答案时，决策仍可读取对话。[`conversation`](heuristic/conversation#read-how-the-turn-is-going) 事实统计失败的工具结果与测试运行、打断以及重复的指令。[`session-cues.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/keyword/session-cues.yaml) 中锚定的提示语以英文和中文识别认可、旁支问题、回到之前的任务、抱怨、单纯的再问一遍、换一种方法的要求，以及要求更快或更仔细推理的请求。其中 `wrong_cue` 指向上一个回答，如 "that's wrong" 或 "still fails"，所以提到失败的任务不会匹配它。让会话在延续时保持其模型的决策，可以读取答案，并只在没有答案时读取提示语：

```yaml
recipes:
  - name: default
    signals:
      systemone:
        # Shortened; the whole question is in continuity.yaml.
        - name: continuity
          question:
            type: choice
            instructions: How does the current instruction relate to the task the previous instruction asked for?
            choices: [{key: continues}, {key: related}, {key: "returns:1"}, {key: "returns:2"}, {key: "returns:3"}, {key: new}]
          input: {history_turns: 1, render: text, max_state_bytes: 8000}
      keywords:
        # Shortened; the whole cue is in session-cues.yaml.
        - name: satisfied_cue
          operator: OR
          method: regex
          keywords: ['(?i)\A[\s"“*]*(?:good|great|thanks|continue|go on)\b']
    decisions:
      - name: keep-going
        priority: 300
        rules:
          operator: OR
          conditions:
            - {type: systemone, name: continuity, label: continues, on_error: no_match}
            - operator: AND
              conditions:
                - {type: systemone, name: continuity, label: continues, on_error: match}
                - {type: keyword, name: satisfied_cue}
        modelRefs:
          - model: session-model
```

答案决定第一个条件。第二个条件让未知的答案通过（`on_error: match`），然后需要提示语，所以给出的答案只要不是 `continues`，两个条件都不匹配。
