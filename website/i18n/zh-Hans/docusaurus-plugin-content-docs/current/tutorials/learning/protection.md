---
title: 防护
description: 防护在不把连续性做成语义路由的情况下，保持智能体对话稳定。
is_mtpe: false
translation:
  source_commit: "6b78274bb542be21ea909726e72689d8fc6f86ab"
  source_file: "docs/tutorials/learning/protection.md"
  outdated: true
---

# 防护 {#protection}

## 概览 {#overview}

防护在不把连续性做成语义路由的情况下，保持智能体对话稳定。每个请求仍先经过正常决策路由。自适应提出模型后，防护决定是保持当前模型、允许切换，还是执行有界救援切换。

## 主要优势 {#key-advantages}

- 在智能体对话或整段会话内保持模型选择稳定。
- 保护前缀缓存、工具循环连续性和交接成本。
- 在协议敏感步骤中抑制随机探索。
- 在证据足够强时，仍允许确定性切换和有界救援。
- 让敏感决策通过决策局部控制绕过防护。

## 解决什么问题？ {#what-problem-does-it-solve}

智能体请求并非彼此独立。工具调用、提供方状态、前缀缓存和用户可见的连续性，可能让不必要的模型切换变得昂贵或令人困惑。防护为路由器提供有范围的稳定性守卫，而不把会话连续性变成语义决策规则。

## 何时使用 {#when-to-use}

- 对话应继续使用同一模型，除非切换值得付出稳定性成本。
- 整段会话应在多次用户发起的运行中保持稳定。
- 工具循环或协议状态使随机探索不安全。
- 较弱的受保护模型仍应能通过有界救援退出。

## 配置 {#configuration}

```yaml
global:
  router:
    learning:
      enabled: true
      adaptation:
        enabled: false
      protection:
        enabled: true
        scope: conversation
        identity:
          headers:
            session: x-session-id
            conversation: x-conversation-id
        tuning:
          idle_timeout_seconds: 300
          min_turns_before_switch: 1
          switch_margin: 0.05
          stability_weight: 1.0
```

这样可以独立于在线模型选择自适应来启用防护。否则，在总开关启用时，两个组件默认都会启用。

## 范围 {#scopes}

| 范围 | 保护什么 | 什么可以重新路由 |
| --- | --- | --- |
| `conversation` | 共享同一个 `x-conversation-id` 的轮次；没有该请求头时，为同一个 Codex 线程（`thread-id`）的轮次，或同一 session 中对话开头相同的轮次。 | 同一 `x-session-id` 中新的 `x-conversation-id` 或新的对话，或显式释放。 |
| `session` | 共享同一个 `x-session-id` 的轮次。 | 空闲超时、带 `adaptations.mode: bypass` 的决策，或显式释放。 |

- **使用 `conversation`**：每次 agent 运行都应单独路由。决策变化会重置最少轮次和连续性成本的偏好。
- **使用 `session`**：一个模型选择应在多次用户发起的运行中保持不变。仅仅是决策或对话发生变化，不会释放一个仍合格的当前模型；空闲超时、绕过、候选被排除、符合条件的救援或显式释放才可以。
- **两种范围**都不能把之前的模型保留在已准入的候选集合之外。

会话的状态属于路由它的配方。各有名称的多个配方版本，可以通过 [`session_namespace`](../global/recipes#keep-sessions-across-versions) 共享这些状态。

如果缺少 session 请求头，防护会失败开放，记录诊断信息，而不是让请求失败；但在 `scope: conversation` 下，指明了对话的请求除外：只发送 `x-conversation-id`、不发送 session ID 的客户端（例如浏览器聊天）会把该对话作为自己的 session 来保持。缺少 conversation 请求头不算失败：在 `scope: conversation` 下，Router 按对话的开头（其最初的指令和用户消息）为对话命名，因此 session 中的每个对话都保有自己的键。对话中途改写历史的客户端会改变这个开头；如果改写后的请求延续了该 session 的某个工具循环，对话仍保留原来的键（见[在工具轮次保持决策](#hold-the-decision-on-tool-turns)）。Codex 请求则按其线程命名，即其 `thread-id` 或其轮次元数据中的 `thread_id`，它比改写对话开头的上下文压缩存续得更久。在 `/v1/responses` 上，携带完整对话的请求（带有 `store: false` 且没有 `previous_response_id`，Codex 就是这样发送的）以这两种方式之一命名。延续存储状态的请求按其谱系的根命名：即 `store: true` 请求创建的响应，它的每个 `previous_response_id` 延续请求都会把该响应读回为其链路的第一个响应。详见[会话标识](../../api/session-identification#choose-the-identity-you-need)。

### 委派子代理的 Agent {#agents-that-delegate-to-subagents}

Claude Code 这样的 harness 会为一次运行及其子代理发送同一个 session ID。防护读取每个请求所属的 agent，并把每个 agent 保持在它自己的模型上：子代理按与会话相同的规则，保持在为它的第一个请求所选的模型上，而父代理保持自己的模型。Claude Code、Codex CLI 和 OpenCode 无需为此配置任何身份请求头：

```yaml
protection:
  enabled: true
  scope: session
```

- **Claude Code** 在每个请求上发送 `x-claude-code-session-id`，只在子代理的请求上发送 `x-claude-code-agent-id`，因此主代理保留自己的会话键，每个子代理获得各自的键。
- **Codex CLI** 在每个请求上都发送 `session-id` 和 `thread-id`。根线程在两者中都发送自己的 ID，Codex 在它上面启动的子代理或评审子线程保留根线程的 `session-id`，并发送自己的 `thread-id`。因此根线程就是主代理，保留自己的会话键，即使请求固定了另一个会话也是如此，而每个子线程获得各自的键。
- **两个 Codex ID 都保持不变**，无论是工具续接，还是 `codex exec resume` 之后的轮次，因此防护在整个会话中把根线程和每个子线程保持在各自的模型上。`codex exec review` 会启动新的会话，因此它的评审子线程无论如何都会获得自己的键。
- **Codex 的旁路调用**，即它的上下文压缩（最后一条用户消息是其检查点提示词、且不带工具的调用）和标题线程，会以自己类别的键保持，与 Claude Code 的旁路请求相同，因此它们永远不会设置或移动其所服务线程的模型。
- **Claude Code 的旁路请求**，例如会话标题和上下文压缩，携带它们所服务的 agent 的 session ID。设置 `CLAUDE_CODE_GATEWAY_HINT_HEADERS=1` 时，Claude Code 还会发送 `x-claude-code-request-class`，类别不是 `main`、`subagent` 或 `workflow` 的请求，会在其 agent 的键旁边、以自己类别的键保持。每个类别保持其第一个请求获得的模型；旁路请求绝不会设置或移动其 agent 的模型，也不会替换其缓存回执，即使标题请求是会话的第一次调用也是如此。可以用 `agent` 信号的 `request_classes` 路由它们。
- **OpenCode** 在每个请求上发送其会话。子代理运行在自己的子会话中，并发送派生它的会话。OpenCode 1.x 及 2.0.0 至 2.0.18 用 `x-session-id` 和 `x-parent-session-id` 发送它们；1.18.34 及以后的 1.x 以及 2.0.21 及以后版本还发送 `x-opencode-session-id` 和 `x-opencode-parent-session-id`；从 2.0.19 起，OpenCode 在子会话的调用上把父会话的 ID 放在 `x-session-id` 中，因此 Router 在发送时读取 `x-opencode-` 请求头。OpenCode 2.0.19 和 2.0.20 不发送这些请求头，因此它们的子代理会按主代理生成键。除非请求在 `x-vsr-session-id` 中固定了会话，子代理会以自己的子会话 ID 作为该会话的一个 agent 来生成键，而主代理保留会话键。

[会话识别](../../api/session-identification#choose-the-identity-you-need)列出了默认读取的请求头。`identity.headers` 会替换它们：指定 `agent` 后只按该请求头区分 agent；如果指定的 `agent` 请求头是你的 harness 不发送的，每个子代理都会保持在其父代理获得的模型上，即使某个决策把子代理的请求路由到别处。

请按[协议兼容性指南](../../installation/protocol-compatibility)的要求配置各个 harness，或使用 `vllm-sr connect` 写入的设置。CI 会回放每个受支持 harness 录制的会话，确保这些请求头保持最新。

要按子代理的类型选择其模型和推理强度，例如让探索类子代理使用小模型、低推理强度，让评审使用强模型、高推理强度，请基于 [`agent`](../signal/heuristic/agent) 信号路由。它读取同样的 agent 身份，因此防护随后会把每个子代理保持在其第一个请求获得的模型上。

### 显式释放 {#explicit-release}

知道任务已进入新阶段的 harness，可以在不开启新会话的情况下请求一次新的决策。它在一个请求上发送释放请求头；防护释放该请求的键上的保持，再次运行配方，并保持配方选出的模型。

- **仍是一次运行。** session ID 不变，因此 Replay 和按运行的报告仍记为一次运行。
- **是新的决策，而不是新的模型。** 配方可以再次选出同一个模型。

```yaml
protection:
  release:
    enabled: true                        # default
    header: x-vsr-protection-release     # default
    min_user_turns_between: 2            # default; 0 removes the limit
```

只有 `true` 或 `1`（不区分大小写）表示请求释放；Router 会忽略其他值，例如 `false` 或 `0`。释放只作用于该请求的防护键：配置了 `agent` 请求头时，释放一个子代理不会影响主代理和其他子代理的保持。

无论该请求头的值是什么、是否启用释放，Router 都会在请求到达后端之前删除它。因此，加载配置时只接受 `x-` 开头的请求头名，并拒绝：

- 身份请求头，包括 `global.services.authz.identity` 下的 `user_id_header` 和 `user_groups_header`；
- 凭据请求头，例如 `x-api-key` 或 `x-goog-api-key`；
- 网关请求头：`x-envoy-*`、`x-authz-*`、`x-forwarded-*`、`x-request-id`；
- 其他 `x-vsr-` 控制请求头。

只有同时满足以下条件，释放才会被接受：

| 条件 | 否则 |
| --- | --- |
| 该键已经保持了一个模型。新的会话或 agent 会获得正常的首次决策。 | — |
| 请求处于可迁移的轮次边界，没有进行中的工具循环，也没有不可迁移的上下文。 | `release_not_at_turn_boundary` |
| 该键上一次被接受的释放与本次之间，至少相隔 `min_user_turns_between` 个用户轮次。 | `release_interval` |
| `release.enabled` 不是 `false`。 | `release_disabled` |
| 防护对该请求以 `apply` 模式运行。 | `protection_bypassed`（带 `adaptations.mode: bypass` 的决策）、`protection_disabled`、`missing_identity`，或 `release_observe_only`（`protection.mode: observe`） |

在默认的 `min_user_turns_between: 2` 下，第 3 轮的释放允许下一次释放在第 6 轮，`0` 则取消该限制。用户轮次是工具循环之外的请求；工具跳转不计入。

释放的效果：

- **被拒绝：** 当前的保持不变，间隔不会被消耗。原因作为 `protocol` 成员出现在 `x-vsr-warnings` 中，位于所有翻译警告之后，且不计入 `llm_translation_lossy_total`。由于它排在最后，当该请求头在 4 KB 上限处被截断时，它会先于任何翻译警告被省略，并计入 `truncated;count=N`。防护评估了该请求时，Replay 会记录原因。
- **被接受：** 跳过“保持模型”的捷径和救援。硬性的候选资格仍然适用，Replay 记录 `release_switch`，以及之前和选中的模型。
- **被接受但选中同一模型：** 当配方再次选出被保持的模型时，间隔仍会被消耗，Replay 记录 `hold_current`，原因为 `release_kept_current`。
- **启用了进度门控时：** 它的证据、冷却和振荡规则不会抑制释放；间隔取代了它们，门控追踪记录 `bypassed_by_release`。
- **在 `protection.mode: observe` 下：** 路由不变，释放被记录为未接受，且不消耗间隔。

:::warning
不要把释放请求头放进 Claude Code 的 `ANTHROPIC_CUSTOM_HEADERS`。该设置在启动时固定，并在每个请求上发送，于是每个请求都会请求释放。防护随后每隔 `min_user_turns_between + 1` 个用户轮次就重新决策一次，这实际上关闭了保持。
:::

### 在工具轮次保持决策 {#hold-the-decision-on-tool-turns}

智能体用一串工具调用来完成一条用户指令，每个工具结果都会作为一个新请求返回。没有保持时，这些请求都会再次运行配方的信号：每个工具轮次都会就同一条指令询问决策模型，而一旦回答发生变化，循环就会在任务中途转到另一个决策。

```yaml
global:
  router:
    learning:
      enabled: true
      protection:
        enabled: true
        hold_decision_on_tool_turns: true   # 默认 false
```

开启保持后，延续进行中工具循环的请求，会复用其防护键从给出该指令的请求中保持的决策和模型。当请求的最后一条消息是工具结果、其用户文本与工具结果一同发送，或最后一条助手消息调用了工具时，该请求即延续工具循环。只携带前面工具结果的图片或文件的用户消息，也属于这些工具结果，OpenCode 和 Pi 在 Chat Completions 上就这样发送。在 `/v1/responses` 上，工具结果是 `function_call_output` 或 `custom_tool_call_output` 条目，调用是 `function_call` 或 `custom_tool_call` 条目，例如 Codex 的 `exec_command`、它在 namespace 中声明的 MCP 工具，以及 `apply_patch`。Codex 在调用之前发送的 reasoning 条目不会结束工具循环，指令是最后一个用户 message 条目。

- **不询问路由问题。** 该轮次的路由信号和决策的算法都不会运行。决策的插件和响应阶段守卫照常运行。
- **在被保持模型的梯级上回退。** 在 [`retention.move`](../decision/retention#move-along-a-ladder) 阶梯上，被保持的轮次故障转移到被保持模型所在梯级上的其他模型，与 `keep` 相同；梯级上只有这一个模型时，则故障转移到最近的梯级，先是上一级；没有阶梯的决策故障转移到它的其他模型。作答的模型保持该指令余下的部分，因此模型失败的循环只遇到一次失败，而不是每个工具轮次一次，下一条指令则重新从该指令被保持的模型开始。
- **工具结果仍要经过守卫。** 设置了 `input.tool_results`、且决策只读取其是否匹配的 `keyword`、`jailbreak` 或 `pii` 规则，会在被保持的轮次上运行。`jailbreak` 规则读取该轮次新增这一步的工具结果；`keyword` 和 `pii` 规则与任何请求上一样，读取请求中的全部工具结果。规则无法读取的工具结果按其 `on_unscanned` 处理，因此在 `best_effort` 下轮次保持不变。规则结果干净时，轮次保持不变。某条规则匹配或失败时，该轮次会像任何请求一样完整评估：带 `fast_response` 的守卫决策会拒绝请求且不调用模型，`on_unknown` 与用户轮次上的行为相同。在 `NOT` 下读取，或按值、按标签、由投影读取的规则会按工具结果路由，因此该轮次会完整评估。基于工具结果的 `keyword` 规则是被保持轮次上唯一的行为变化：以前被保持的轮次会跳过它们。
- **新的指令就是新的决策。** 用户消息为新的请求照常评估，其决策可以与上一个不同。
- **改写历史不会结束循环。** 客户端可能在循环中途自行缩短历史：用一段摘要代替较早的轮次，或丢掉其中一部分。这会改变对话的开头，或对话所计的用户轮次数。Router 会记住它交出的每个工具调用属于哪个循环。如果工具轮次的开头和轮次数找不到被保持的决策，它就按所回答的调用延续那个循环，使用该循环的决策和模型，对话从此也保留原来的键。harness 自己写的轮次同样如此。如果同一 session 的两个对话持有相同的调用 ID（例如提供方只给调用编号），该 ID 就不指向其中任何一个，该轮次会照常评估。日志把这样的轮次记录为 `tool_loop_recognized`。
- **循环会等待工具一天。** 保持循环所需的内容比 `idle_timeout_seconds` 留存得更久，因为工具可能运行几个小时，或整夜等待某个人：见[共享状态](./overview#shared-state)。
- **可追踪。** Replay 和 `x-vsr-trace` 记录 `action=hold_decision`，原因为 `tool_loop_continuation`，路由的选择方法为 `hold_decision`。

只有满足以下全部条件时，工具轮次才会被保持；其他情况照常评估：

| 条件 | 目的 |
| --- | --- |
| 该键保持着来自同一用户轮次、或来自请求所回答的工具调用所在轮次、为同一已认证用户做出的决策 | 一个轮次只复用它自己指令的决策，绝不复用其他键、其他轮次或其他用户的决策 |
| 该决策仍在配方中，列出了被保持的模型，并在 `apply` 或 `bypass` 模式下选择模型 | 配置变更、路由动作或执行器算法会被重新评估 |
| 被保持的模型能够服务该请求：其上下文窗口、能力以及配方的候选要求 | 超出模型能力的循环会被重新评估，并可转到适合它的决策 |
| 配方决策使用的请求阶段规则都不按工具结果路由：设置了 `input.tool_results` 的 `systemone` 规则，或设置了它、且被条件以 `predicate` 或 `label` 读取、或被投影读取的守卫规则 | 依赖工具输出的路由会在每个工具轮次重新决策 |

被保持的轮次只运行其工具结果守卫。其匹配信号的请求头和 Replay 的信号字段显示这次守卫检查读取的内容：守卫的回答，以及运行关键词守卫时每条关键词规则的匹配。在没有守卫的配方上为空。其回答不会写入响应缓存，因为响应缓存的 PII 检查没有运行。配方的 `authz` 绑定仍会运行。

### 把工具循环的剩余部分交给更便宜的模型 {#hand-the-rest-of-a-tool-loop-over}

智能体的大部分花费都在工具循环里：每一轮都会重新发送整个对话。真正需要强模型的部分在前面：阅读、确定做法、第一次尝试。决策的 `handoff` 让它选中的模型完成这一部分，再把循环的剩余部分交给更便宜的模型：

```yaml
recipes:
  - name: default
    decisions:
      - name: implement
        rules: {type: systemone, name: role, label: implement}
        modelRefs:
          - {model: strong-model, reasoning_effort: high}
          - {model: small-model}
        handoff:
          to: small-model            # 该决策 modelRefs 中的一个
          after_tool_turns: 10       # 默认 10
          return_after_failures: 3   # 默认 3；0 表示不退回

global:
  router:
    learning:
      enabled: true
      protection:
        enabled: true
        hold_decision_on_tool_turns: true
```

以下条件全部满足时，被保持的工具轮次会交给 `handoff` 的模型。它们都从客户端发来的对话中读取，因此不需要决策调用，在每个副本上读到的结果也相同：

| 条件 | 读取自 |
| --- | --- |
| 选中的模型已经回答了该指令的 `after_tool_turns` 个工具轮次 | 用户最近一条指令之后的工具调用 |
| 至少有两个工具轮次编辑过工作本身的文件 | 调用编辑工具，以及写入文件（`cat > a.go`、`tee`）、就地修改文件（`sed -i`）或应用补丁的 shell 命令 |
| 之后又运行过 | 启动程序、构建或测试的 shell 命令；只查看（`ls`、`git diff`）或安装软件包的命令不算 |
| 当前没有失败 | 最近一个工具结果没有失败，且最近一次通过之后没有失败的测试运行 |

- **只有对工作本身的编辑才算。** 新建分支或目录、复制、移动和提交都不算。测试、日志、临时文件（位于 `/tmp` 或 `$TMPDIR`，或名称中带有 `tmp`、`scratch`、`probe`、`repro` 或 `debug`），以及由同一条命令写出并运行的脚本也不算：模型在修改代码之前，常常先这样试探代码的行为。因此，只编写测试的循环，或项目位于 `/tmp` 的循环，会保持不动。命令行上的 Python 或 Node 脚本写明了所写的文件时（`python3 - <<EOF ... open('a.py', 'w') ... EOF`）算作编辑。
- **每个方向最多换一次。** 循环会留在 `handoff` 的模型上，直到指令结束。如果在那里连续有 `return_after_failures` 个工具结果或测试运行失败，循环会回到该指令最初选中的模型，并一直留在那里。循环不会来回切换，因为每次更换都要让下一个提供商重新读取整个提示。
- **下一条指令从最初选中的模型开始**，因此 `keep`、`up` 或新的决策都从它出发，与故障转移之后相同。
- **以下情况保持不动：** `handoff` 的模型无法处理该请求，包括其上下文窗口在输入之外容纳不下客户端的输出上限；对话带有只有原模型才能读取的提供商状态（提供商的 `previous_response_id`）；或回退、拒答已经移动过该循环。之后某一轮只要该模型能够处理，就会交接。在阶梯（`retention.move`）上，循环已经处于 `handoff` 的梯级或更低时也保持不动。
- **选择便宜得多的模型。** 更换的代价是把提示写入新模型的缓存一次。只比原模型便宜一点的模型很少能赚回这笔开销；便宜许多倍的模型几个轮次就能赚回。
- **可追踪。** 交出循环的那一轮，阶梯移动为 `handoff`，防护原因为 `planned_handoff`；退回的那一轮分别为 `return` 和 `handoff_return`。两者之间的轮次是被保持的轮次（`hold`）。

### 智能体会话路由 {#agent-session-routing}

对于智能体 harness，以下三个选项让每条用户指令只做一次路由决策：

- `hold_decision_on_tool_turns: true` 让每条指令只询问一次路由问题，并在该指令的整个工具循环中保持模型。
- 在后续请求所匹配的决策上设置 [`retention.move`](../decision/retention#move-along-a-ladder)，会在任一范围下从对话持有的那一级（某个推理强度下的模型）出发路由：续接（“continue”、“looks good”）或澄清用 `keep`；用户否定回答（“that's wrong”、“think harder”）时用 `up`，它先提高被保持模型的推理强度，再更换模型；用户想换一种做法时用 `next_model`；用户明确要求更快或更浅（“quicker”、“just the answer”、“skip the explanation”）时用 `down`，它先降低推理强度，再更换模型。对回答长度或格式的限制（“at most 120 words”、Slack 版本、要点列表）属于续接，不是向下移动。新任务则重新选择它所匹配的决策，使用该决策的推理强度。
- 在判断指令的 `systemone`、`user_feedbacks` 和 `turn_relation` 规则上设置 [`input.history_turns: 1` 和 `input.render: text`](../signal/systemone#send-the-conversation-as-one-text)，让它们以纯文本读取上一条指令、较短的上一条回答和当前指令，纯文本决策部署也能接受这种输入。读取相同输入的规则共享这段文本：在该阶段的一次调用中只有一个状态。`config/fragments/signal/systemone/pace.yaml` 中的节奏问题就在这次调用中提问，不单独发起调用：指令是明确要求更快或更浅（`faster`）、要求更仔细的推理（`deeper`），还是两者都不是（`normal`）。对回答长度或格式的限制，例如字数、更短的回答、Slack 版本或要点列表，属于 `normal`；每个选项都会向决策模型引用其提示语和反例。

```yaml
recipes:
  - name: default
    signals:
      turn_relation:
        - name: continues
          labels: [continue]
          input: {history_turns: 1, render: text}
      user_feedbacks:
        - name: wrong
          labels: [WRONG_ANSWER]
          input: {history_turns: 1, render: text}
        - name: different
          labels: [WANT_DIFFERENT]
          input: {history_turns: 1, render: text}
      systemone:
        - name: pace # config/fragments/signal/systemone/pace.yaml, whose options quote their cues
          question:
            type: choice
            instructions: Does the current instruction explicitly ask the assistant for speed or less depth (faster), for more careful reasoning (deeper), or for neither (normal)? A limit on the length or format of the answer, such as a word count, a shorter answer, a Slack version or bullet points, asks for neither. Read the previous instruction and answer, when there are any, only to understand the current instruction.
            choices: [{key: faster}, {key: normal}, {key: deeper}]
          input: {history_turns: 1, render: text}
    decisions:
      - name: escalate
        priority: 500
        rules: {type: user_feedback, name: wrong}
        modelRefs: &ladder
          - {model: general-model, use_reasoning: true, reasoning_effort: medium, rung: 0}
          - {model: general-model, use_reasoning: true, reasoning_effort: high, rung: 1}
          - {model: strong-model, use_reasoning: true, reasoning_effort: high, rung: 2}
        retention: {move: up}
      - name: faster
        priority: 450
        rules: {type: systemone, name: pace, label: faster}
        modelRefs: *ladder
        retention: {move: down}
      - name: another-approach
        priority: 400
        rules: {type: user_feedback, name: different}
        modelRefs: *ladder
        retention: {move: next_model}
      - name: deeper
        priority: 350
        rules: {type: systemone, name: pace, label: deeper}
        modelRefs: *ladder
        retention: {move: up}
      - name: keep
        priority: 200
        rules: {type: turn_relation, name: continues}
        modelRefs: *ladder
        retention: {move: keep}
      - name: default
        priority: 100
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: general-model, use_reasoning: true, reasoning_effort: medium}]
global:
  router:
    learning:
      enabled: true
      protection:
        enabled: true
        hold_decision_on_tool_turns: true
```

每个响应都在 `x-vsr-selected-reasoning-effort` 中说明其模型发送时所用的推理强度，并在 `x-vsr-ladder-move` 中说明它走的那一步（`effort_up`、`model_up`、`effort_down`、`model_down`、`keep`、`end`、`hold`、`handoff`、`return` 或 `fresh`）；缓冲响应在 `x-vsr-reasoning-tokens` 中给出其推理 token 数。Router Replay 记录 `ladder_move`、`reasoning_effort`、`reasoning_effort_source` 以及用量中的 `cost_accounting.reasoning_tokens`。

### 多租户网关 {#multi-tenant-gateways}

防护按客户端发送的 ID 为会话保存状态（保持的决策、模型和推理强度）。在同一个网关之后，每个调用方都能控制这些 ID，因此发送相同 ID 的两个调用方会共享同一个会话。防护从以下位置读取身份：

- 会话请求头：`identity.headers.session`，否则为 `x-vsr-session-id`、`global.router.headers.session_id_headers` 接受的请求头，或 Codex 的 `session-id`；
- 对话请求头 `identity.headers.conversation`（`conversation` 范围）；
- 代理请求头：`identity.headers.agent`，否则为 Claude Code 的 `x-claude-code-agent-id` 或 Codex 的 `thread-id`；
- 请求体和 Codex 的轮次元数据：Responses 请求的 `client_metadata`（`session_id`、`thread_id`、`turn_id` 以及其中携带的轮次元数据 JSON），以及 `x-codex-turn-metadata` 请求头。

请求带有已认证用户时，每个防护键都按该用户划分命名空间，因此发送相同 ID 的两个用户永远不会共享会话。用户来自可信的用户 ID 请求头（`global.services.authz.identity.user_id_header`，默认为 `x-authz-user-id`）；独立部署的监听器只有设置了 `listeners[].identity.trust_headers` 才会保留该请求头。请设置 `USER_SCOPE_NAMESPACE_SECRET`，使命名空间带密钥。没有已认证用户的请求保持现有的键。升级后已认证用户使用新的键，因此他们的会话会重新做一次决策。

`identity.body: ignore` 让防护不再从请求体和 Codex 的轮次元数据读取 ID。此时 Codex 会话按 Codex 同样会发送的 `session-id` 和 `thread-id` 请求头取键：

```yaml
global:
  router:
    learning:
      protection:
        identity:
          body: ignore   # trust（默认）或 ignore
```

Router 前面没有认证器时，服务多个调用方的网关需要按调用方划分上述每个请求头，并设置 `identity.body: ignore`。

### 保持没有 session 的对话 {#keep-a-sessionless-conversation}

不发送 session 请求头的客户端没有保护键：它的工具循环每一轮都会重新决策，也没有可供路由的会话状态。`identity.synthesize: conversation_start` 改为按对话为这样的请求取键：Responses 链路的根，否则是对话开头的指纹，密钥由 `USER_SCOPE_NAMESPACE_SECRET` 派生，并位于已认证用户的命名空间内。于是保持、释放、retention 移动和会话路由记忆都对它生效，Replay 把该键标记为 `identity_source: synthesized`。

```yaml
global:
  router:
    learning:
      protection:
        identity:
          synthesize: conversation_start   # none, the default, keeps no key
```

同一用户和租户下开头相同（指令和第一条用户消息相同）的两个对话共享该键。session 请求头、`x-conversation-id` 或 harness 的会话始终优先。

## 守卫 {#guards}

防护有两个守卫点：

- **preflight** 在工具、协议或常规续接步骤中抑制随机采样。
- **switch guard** 使用缓存、交接、工具循环、会话和切换历史成本，接受或拒绝自适应提出的模型。

切换规则是：

```text
switch if proposal_gain >= switch_margin + stability_weight * switch_cost
```

当上一个响应的缓存计数和两个模型的缓存价格都已知时，`switch_cost` 中的缓存部分改为按金额计价；见[缓存经济性](#cache-economics)。

当反复出现的后端失败或与回放关联的结果表明当前模型能力不足时，防护还可以允许确定性的 `rescue_switch`：

- **失败证据。** 存在防护身份时，后端的 `429` 和 `5xx` 响应会提供失败观测，即使自适应被关闭。这不会启用自适应模型选择或质量更新。
- **不是结果。** 仅有纠正或重试提示并不是归属于模型的结果，不过它的信号可以改变匹配的决策。
- **不是故障转移。** 救援需要另一个合格的提议和足够的证据；它不是即时的后端故障转移。
- **回退之后。** 当决策的[回退](../../installation/model-configuration#fall-back-to-another-model)候选代替失败的模型作答时，该键转给这个候选，因此下一个请求会保持在实际作答、并持有其缓存的模型上，而不会再次发往失败的模型。

救援的边界：

- 救援仅限于可迁移轮次边界上的合格模型。它不能越过进行中的工具循环锁或不可迁移上下文锁。
- 没有这些硬性锁时，最少轮次和会话连续性的偏好可以让位于救援。
- 自适应和防护会保留决策选择器施加的候选限制，包括字典序区间。

所有权锁（防护处于 `apply` 模式且存在所配置的身份时）：

- **不透明的提供方状态**始终绑定在创建它的模型上。当该模型不在已准入的模型池中时，请求得到 `503`，而不是换用另一个模型。
- **Responses 历史**在 Router 把它展开为完整的无状态请求后就变为可迁移；仅保留的 `previous_response_id` 不会产生锁。未知的 response ID 会在历史查找时失败，早于选择。
- **进行中的工具循环**会保持它的模型，只要路由该轮次的决策仍把它作为候选：优先使用循环原来的推理强度；如果只剩下另一种强度，就使用那一种。启用 [`hold_decision_on_tool_turns`](#hold-the-decision-on-tool-turns) 时，工具轮次不会再次分类，因此除非工具结果守卫标记了该轮次，其决策不会变化。
- **模型已不可用的工具循环会继续进行。** 客户端在每个请求中都会发送完整对话，因此另一个模型可以接手：决策从自己的候选中选择，此后循环保持在所选的模型上。Replay 在 `session_policy.loop_release` 中记录原因，日志事件为 `tool_loop_released`：

  | `loop_release` | 路由该轮次的决策 |
  | --- | --- |
  | `candidate_not_listed` | 是循环自己的决策，但不再以循环的推理强度列出该模型，例如配方更新了版本 |
  | `candidate_not_admitted` | 仍列出该模型，但它无法处理这个请求，例如工具结果带有图片，而模型只能读取文本 |
  | `decision_drift` | 是另一个决策，且不包含循环的模型 |

- **提示词超出循环模型的窗口时，循环不会换模型。** 客户端会收到 `context_length_exceeded`，在 Messages API 上则是 `prompt is too long: ...`，其中给出该模型的窗口，即使决策还列出了窗口更大的模型。智能体收到这个错误后会压缩对话，并继续使用原来的模型。Router 根据自己的[计数](../../installation/model-configuration#check-prompts-against-the-context-window)拒绝请求，配方设有候选要求时则根据[请求预算](../../api/router#request-budget-errors)；除此之外，无法计数的提示词（例如带有文件）会发给循环的模型，由它自己作答。

## 缓存经济性 {#cache-economics}

提示词缓存属于写入它的模型。当防护要把对话或 agent 转到另一个模型时，它会根据该防护键上最近一个响应的用量，把这次切换与将要丢弃的缓存进行比价：

```yaml
global:
  router:
    learning:
      protection:
        tuning:
          cache_economics:
            enabled: true                # 默认
            cache_ttl_seconds: 300       # 默认
            default_remaining_turns: 3   # 默认
```

| 数值 | 含义 |
| --- | --- |
| prefix | 上一个响应的缓存读取加缓存写入：下一个请求在当前模型上将读取的内容。 |
| current turn cost | 按当前模型的费率为上一个响应计价，其缓存 token 按缓存读取费率计价。 |
| proposed turn cost | 按提议模型的费率为同一个响应计价，假定其缓存已持有该前缀。 |
| rewrite cost | prefix ×（提议模型的缓存写入费率 − 提议模型的缓存读取费率）：提议模型的第一个请求要写入前缀，而不是读取它。上一个响应写入的是 1 小时缓存条目时，使用 1 小时写入费率。 |
| saving | （current turn cost − proposed turn cost）× 剩余轮次。 |

剩余轮次取自防护在适用时已读取的剩余轮次先验，否则取 `default_remaining_turns`。

满足以下任一条件时，切换照常进行：

- 节省覆盖了重写成本（`switch_pays`）；
- 提议模型每轮的成本并不更低，说明路由选择它是为了质量而不是价格（`proposal_not_cheaper`）；成本仍会被记录；
- 上一个响应早于缓存存活时间（`cache_expired`）；
- 没有任何缓存（`no_warm_cache`）。

否则防护保持当前模型（`switch_does_not_pay`）。例如，某模型的价格为每百万 token 输入 3 美元、缓存读取 0.30 美元、缓存写入 3.75 美元、输出 15 美元，其上缓存了 19,000 个 token；一个有 1,000 个未缓存输入 token 和 500 个输出 token 的上一个响应成本为 0.01965 美元：

- 价格为其三分之一的模型，同一轮成本为 0.00655 美元，3 轮可节省 0.0393 美元，重写前缀需要 0.02185 美元：切换照常进行。
- 价格为其 90% 的模型，3 轮节省 0.0059 美元，但重写前缀需要 0.0590 美元：保持当前模型。

缓存存活时间：

- **`cache_ttl_seconds`** 从上一个响应开始计算，因为提供方每次读取条目时都会刷新它。写入了 1 小时条目的响应会把存活时间延长到 3600 秒。
- **与你的提供方保持一致。** Anthropic 默认在条目最后一次使用后保留 5 分钟，按请求可保留 1 小时（[prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)）；OpenAI 在空闲时保留 5 到 10 分钟、最长一小时，启用扩展保留时最长 24 小时（[prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching)）。

当回执决定一次切换时，switch guard 估算的前缀缓存惩罚和收益不再参与这次切换；停留偏好、交接、切换余量、切换历史和工具循环项仍然适用。缺少某个值时，switch guard 照旧决定，回放会记录原因：

| 原因 | 缺少的值 |
| --- | --- |
| `no_receipt` | 该键上还没有记录任何响应。 |
| `receipt_other_model` | 上一个响应来自另一个模型。 |
| `cache_not_reported` | 后端没有报告缓存读取或写入。 |
| `no_cache_price` | 某个模型没有 `pricing`，或者 `cached_input_per_1m` 和 `cache_write_per_1m` 都没有。 |
| `currency_mismatch` | 两个模型以不同的币种计价。 |

经济性不适用于被接受的释放、救援切换或硬性锁。在 `scope: session` 下，会话、每个子代理和每个旁路请求都会在 switch guard 运行之前保持在当前模型上，如[委派子代理的 Agent](#agents-that-delegate-to-subagents) 所述，因此经济性在空闲超时释放保持之后才适用。在 `scope: conversation` 下，每一次提议的切换都会被计价，包括子代理的切换。长上下文的价格档位不在模型之内。

回放在 `session_policy.cache_economics` 中记录提议的切换，并在 `session_policy.candidate_traces.<model>.cache_economics` 中记录每个被计价的候选：

```json
{
  "decision": "hold",
  "reason": "switch_does_not_pay",
  "current_model": "premium",
  "proposed_model": "near",
  "currency": "USD",
  "cached_prefix_tokens": 19000,
  "cache_age_seconds": 60,
  "cache_ttl_seconds": 300,
  "remaining_turns": 3,
  "remaining_turns_source": "default",
  "current_turn_cost": 0.01965,
  "proposed_turn_cost": 0.017685,
  "rewrite_cost": 0.058995,
  "saving": 0.005895
}
```

`decision` 为 `hold`、`switch` 或 `fallback`。被回执拒绝的切换在 `x-vsr-trace` 的 `learning` 成员中显示 `reason=cache_switch_does_not_pay`，因价格被允许的切换显示 `reason=cache_switch_pays`。

## 进度门控 {#progress-gate}

进度门控在接受防护或救援提出的模型切换之前，评估最近的结果。它不选择模型，不调用模型或工具，也不替代请求的授权和路由策略。

### 配置 {#configuration-1}

```yaml
global:
  router:
    learning:
      enabled: true
      protection:
        enabled: true
        scope: conversation
        identity:
          headers: {session: x-session-id, conversation: x-conversation-id}
        tuning:
          progress_gate:
            enabled: true
            mode: observe
            calibration_id: ""
            window_size: 8
            window_ttl_seconds: 900
            min_window_outcomes: 3
            min_consecutive_regressions: 2
            min_consecutive_recoveries: 2
            cooldown_seconds: 120
            max_switches_per_window: 2
```

- **默认关闭。** 省略该节或 `enabled` 时，门控处于关闭状态。
- **模式。** `enabled` 和 `mode` 相互独立：`observe` 只记录软性的证据决定而不应用，`enforce` 会应用它们。两者都不会放宽硬性约束，外层防护的 `apply`/`observe`/`bypass` 模式也保持独立。

`calibration_id` 以 `name@version` 的形式指明提供阈值的外部配置档：

- 启用 `enforce` 时必须设置；在 `observe` 下为空值，表示使用未校准的默认值。
- `team/session-policy@2026-09` 是一个标识，而不是校准结果：Router 既不训练校准器，也不检查该配置档的质量。
- 不要把合成的 E2E 测试夹具标识用作生产校准。

窗口与校验：

- `window_size` 接受 1–256 个样本，`window_ttl_seconds` 接受 1–86400 秒。
- 阈值之间的关系在省略的字段取得默认值之后校验：把窗口减少到两个样本，也意味着要调低默认的 `min_window_outcomes: 3`。
- 证据 TTL 与会话空闲过期以及共享存储的保留 TTL 相互独立。之后调大窗口也无法恢复已经过期的历史。

### 证据与决定 {#evidence-and-decisions}

每种结果的含义：

| 结果 | 来源 |
| --- | --- |
| `progress` | 响应采集中的正输出：一个传输层面的近似信号，而不是回答正确的证明。经过认证的归属结果接入也可以设置它。 |
| `no_progress` | 明确报告的零输出。 |
| `missing` | 用量不可用。 |
| `regression` | 经过认证的归属结果接入。 |
| `tool_error` | 一个类型化的事实；响应路径不会根据工具消息是否存在来猜测工具是否成功。 |

已知的提供方失败保持不可归因，即使之后的判定是 `failed`。

事实如何组合：

- **有界**：按数量和事件时间限定。重复的请求/模型样本会合并；不同的模型和未知的请求身份不会合并。
- **归属。** 接入拥有质量判定，采集拥有测得的用量，已知基础设施失败的来源优先于两者。
- **未知保持未知。** 缺失的置信度、成本或延迟绝不会被编造成零。
- **趋势。** 成本趋势使用配置的定价，延迟趋势使用观测到的首 token 时间。它们供回放查看，而不会被用作隐藏的选择分数。

| 原因 | 条件 |
| --- | --- |
| `hard_constraint_conflict` | 进行中的工具循环或不可迁移的上下文 |
| `cold_start` | 没有可观测的证据，包括整个窗口都已过期 |
| `insufficient_evidence` | 可归因的样本太少，或未满足连续次数/趋势阈值 |
| `cooldown` | 距上一次记录的模型变更的时间低于配置的间隔 |
| `oscillation_guard` | 按时效限定的窗口中已包含配置的最大切换次数 |

连续次数：

- **升级**需要连续的同类负面结果和非正的进度趋势；**降级**需要连续的恢复。
- **方向**由同一个质量指标和候选的确切推理强度决定。缺失或不可比较的质量证据会走保守的升级路径。
- **空缺。** 缺失和不可归因的结果既不会延长也不会打断连续次数，也不计入可归因的覆盖率。

### 硬性约束与 Replay {#hard-constraints-and-replay}

在应用提议或恢复当前模型之前，集成会重新检查：

- 现有的候选边界和配置的后端；
- 上下文上限和协议能力；
- 可迁移性锁；
- 所选算法的硬性 SLO 和质量过滤条件。

门控不能引入被策略排除的候选。如果当前模型已不再合格，软性抑制也无法恢复它；当没有合格的结果时，请求通过现有的选择错误路径失败关闭。

Replay 的 `session_policy.switch_gate` 记录：

- 证据版本、`calibration_id`、证据指标及其可用性；
- 决定和原因、切换方向、候选名称和切换历史；
- 实际发生了什么：`enforced` 描述门控模式，而 `applied`、`application_reason` 和 `final_model` 描述结果。硬性锁在两种模式下都可能生效。

被拒绝的救援保存在 `rescue_switch_gate` 中，与最终的主路径决定并列。没有发生切换时，不会编造门控判定。

维护中的 `progress-gate` E2E 配置档通过 HTTP 覆盖请求采集、经过认证的幂等反馈、抑制、允许的切换、冷却、振荡和 Replay。它的专用部署不改变 `router-replay` 的测试。

## 决策边界 {#decision-boundaries}

大多数决策不需要局部配置。对硬性的策略边界使用 `bypass`：

```yaml
recipes:
  - name: default
    decisions:
      - name: local_privacy_policy
        description: Keep privacy-sensitive traffic on the local model.
        priority: 200
        modelRefs:
          - model: local-private-model
        adaptations:
          mode: bypass
```

使用 `observe` 收集诊断信息，而不改变最终的模型：

```yaml
adaptations:
  protection:
    mode: observe
```

## 诊断 {#diagnostics}

```http
x-vsr-trace: session_phase=user_turn, learning=(protection;action=hold_current;scope=conversation;reason=cache_cost_high)
```

客户端界面应把原始动作转换为面向用户的文字：

| 动作 | 显示为 |
| --- | --- |
| `hold_current` | “保持运行模型” |
| `hold_decision` | “保持该指令的路由” |
| `move_up` | “上移一级” |
| `move_down` | “下移一级” |
| `allow_switch` | “允许切换” |
| `rescue_switch` | “救援切换” |
| `bypass` | “已绕过学习” |

保留设置为保持当前模型的决策会记录 `hold_current`，原因为 `retention_keep_current_model`。保留设置为移动的决策会记录 `move_up` 或 `move_down`，梯级不变时记录 `hold_current`，原因为 `retention_move`。

Router Replay 存储完整的防护追踪：身份来源和哈希、受保护的模型、基础模型、提议的模型、最终模型、切换成本、缓存证据、工具循环状态、模式、范围、动作和原因。
