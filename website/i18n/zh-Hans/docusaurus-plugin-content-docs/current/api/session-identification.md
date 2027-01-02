---
title: 会话标识
description: Router 如何从请求头识别会话、对话和 agent，以及会话保护需要哪种身份。
is_mtpe: false
translation:
  source_commit: "6b78274bb542be21ea909726e72689d8fc6f86ab"
  source_file: "docs/api/session-identification.md"
  outdated: false
---

# 会话标识 {#session-identification}

路由学习保护要求客户端为相关轮次提供稳定、显式的 session 身份。对于没有提供身份的请求，回放和遥测也会按其对话开头的指纹分组，但该指纹永远不会启用保护。

推理连接与工具循环验证见[接入 Agent Harness](../installation/agent-harness)。

## 选择所需身份 {#choose-the-identity-you-need}

使用默认的 `scope: conversation` 保护时，请同时发送两个请求头：

```http
x-session-id: tenant-42:session-7
x-conversation-id: conversation-3
```

在整个 session 内保持 `x-session-id` 稳定，并在其中每个 conversation 内保持 `x-conversation-id` 稳定。`scope: session` 只读取 session 请求头。若自定义了请求头名称，请使用配置中的名称。

在 `scope: conversation` 下，带有 session 请求头但没有 conversation 请求头的请求仍按 conversation 保持模型。Router 按对话的开头为其命名，使用的是[请求所属的会话](#chat-and-messages-api-priority)中描述的指纹。agent 的主线程与其旁路调用（例如生成标题的请求）会保持各自的模型。如果 harness 自己跟踪对话，请发送 `x-conversation-id`：它会取代指纹，并且在对话开头发生变化（例如压缩上下文）后仍保持不变。Replay 会把通过指纹识别的对话的身份来源记录为 `message_hash`。Codex 会为它的对话命名：它的 `thread-id` 以同样的方式取代指纹。在 `/v1/responses` 上，携带完整对话的请求（没有 `previous_response_id`，并且带有 `store: false`，Codex 就是这样发送的，或未设置 `store`）以同样的方式命名。轮次由已存储响应串起来的请求，则改为按该谱系的根命名：带有 `store: true` 的请求按它创建的响应命名，`previous_response_id` 的延续请求按 Router 为它读取的已存储链路的第一个响应命名。于是同一链路的每个请求共享该链路的键，其密钥与指纹一样由 `USER_SCOPE_NAMESPACE_SECRET` 派生，且绝不会代替 session ID。Replay 把它的身份来源记录为 `response_chain`。

没有 session 请求头时，请求仍会正常路由，但保护不会保持模型，除非 `identity.synthesize: conversation_start` 按其对话为它取键（见[防护](../tutorials/learning/protection#keep-a-sessionless-conversation)）。

把工作委派给子代理的 agent harness 还可以为每个 agent 命名。保护随后会在会话内把每个具名 agent 保持在它自己的模型上，没有 agent 的请求保留会话或对话的键。agent 从来不是必需的。Router 支持的 harness 无需配置任何身份请求头，因为保护会读取它们发送的内容：

| Harness | Session | Agent |
| --- | --- | --- |
| Claude Code | `x-claude-code-session-id`，`session_id_headers` 的默认值之一 | `x-claude-code-agent-id`，只在子代理请求上发送 |
| Codex CLI | `session-id` | `thread-id`；在根线程上它等于 `session-id` |
| OpenCode | 发送时为 `x-opencode-session-id`（1.18.34 及以后的 1.x，以及 2.0.21 及以后版本），否则为 `x-session-id`，`session_id_headers` 的默认值之一；在子代理的调用上，发送时为 `x-opencode-parent-session-id`，否则为 `x-parent-session-id` | 在子代理的调用上，为它自己的会话：发送时为 `x-opencode-session-id`，否则为 `x-session-id` |
| Pi（使用 `vllm-sr connect pi` 写入的提供方）以及 VS Code 扩展 | `x-session-id`，`session_id_headers` 的默认值之一 | 无 |
| DeepSeek Harness | 无 | 无 |
| Cursor（使用自定义 OpenAI 基础 URL） | 无 | 无 |
| OpenClaw | 无 | 无 |

- **Session。** 未设置 `identity.headers.session` 时，保护读取请求固定的会话，即 `x-vsr-session-id` 或某个 `session_id_headers` 请求头，没有时读取 Codex 的 `session-id`。OpenCode 子代理运行在自己的子会话中，并在 `x-parent-session-id` 中发送派生它的会话，OpenCode 1.18.34 及以后的 1.x 以及 2.0.21 及以后版本也在 `x-opencode-parent-session-id` 中发送；除非请求在 `x-vsr-session-id` 中固定了会话，保护会按该父会话为调用生成键。OpenCode 2.0.0 至 2.0.18 在 `x-session-id` 中发送会话自己的 ID。从 2.0.19 起，`x-session-id` 指 OpenCode 与之共享提示缓存的会话：子代理为父会话，分叉会话为其来源会话。对 OpenCode，Router 在发送时改读 `x-opencode-session-id`，因此分叉会话保留自己的会话。OpenCode 2.0.19 和 2.0.20 不发送 `x-opencode-` 请求头，因此它们的子代理会被识别为主代理，分叉会话会并入来源会话。
- **Conversation。** 在 `scope: conversation` 下，对于没有对话请求头（`x-conversation-id`，或 `identity.headers.conversation` 指定的请求头）的请求，保护读取 Codex 的 `thread-id`（或其轮次元数据中的 `thread_id`）作为对话，没有时读取对话的开头。Codex 的上下文压缩（最后一条用户消息是其检查点提示词、且不带工具的调用）及其标题线程，会在它们所服务的线程的键旁边，以自己类别的键保持。
- **Agent。** 未设置 `identity.headers.agent` 时，保护依次读取 `x-claude-code-agent-id` 和 `thread-id`。等于请求 `session-id` 的 `thread-id` 标识 Codex 的根线程，即主 agent，不指定任何 agent，即使请求固定了另一个会话也是如此（`vllm-sr connect codex --launch` 就是这样）。OpenCode 子代理自己的会话（发送时为其 `x-opencode-session-id`，否则为其 `x-session-id`）就是它的 agent。OpenCode 通过其 User-Agent `opencode/<version>`（2.x 上为 `opencode/<channel>/<version>/<name>`）识别，DeepSeek Harness 通过其 User-Agent `deepseek-harness/<version>` 识别；DeepSeek Harness 不发送会话或 agent 请求头，因此除非请求在 `x-vsr-session-id` 中固定了会话，它的调用保留 Router 派生的会话。Cursor 通过以 `Cursor/` 开头的 User-Agent 识别，OpenClaw 通过其系统提示词开头的 `<!-- openclaw:` 注释识别；两者都不发送会话或 agent 请求头。
- **Replay 为 Cursor 和 OpenClaw 记录的对话 id。** 对话开头的指纹只读取第一条用户消息的前 512 个字符，而 Cursor 在每个对话中都以相同的工作区前言开始这条消息，因此它的各个对话会共享同一个指纹。所以，对于没有固定会话的 Cursor 或 OpenClaw 调用，Replay 会把它记在 `cursor-start-<hash>` 或 `openclaw-start-<hash>` 下。当 OpenClaw 的模型条目设置了 `compat.supportsPromptCacheKey: true` 时，它会在 `prompt_cache_key` 中给出其会话；此时 `:` 之前的部分就是会话 `openclaw-<session>`，在其上下文压缩之后仍保持不变。该哈希覆盖完整的第一条用户消息、系统指令的前 512 个字符、请求的 `user` 字段和已认证的租户，与指纹一样以 `USER_SCOPE_NAMESPACE_SECRET` 作为密钥。一个对话的每次调用都会重新发送这些内容，只保存哈希。Replay 和追踪会读取它；保护和路由从不读取。改写对话开头的上下文压缩会开始一个新的 id。
- **Codex 的轮次元数据。** 没有这些请求头时，保护读取 Codex 的 `x-codex-turn-metadata`（或 Responses 请求的 `client_metadata`）中的 `session_id` 和 `thread_id`。
- **配置的请求头会替换对应部分的默认值**：把 `identity.headers.agent` 设为你的 harness 不发送的请求头，即可把其子代理保持在父代理的模型上。

当身份可用时，Replay 记录保护所读取的会话和对话，无论来自配置的请求头还是上述默认值。当保护无法为调用生成键时，Replay 仍会把它记在 harness 指明的会话下：配置的 session 请求头、固定的会话，或 Codex 的 `session-id`。延续存储状态的 Codex Responses 调用（在 `scope: conversation` 下且不带 `x-conversation-id`），或者在 Codex 不发送的 `identity.headers.session` 下的调用，都会以这种方式记在其 `session-id` 下，因此一次运行是一个会话，而不是每次调用一个会话。OpenCode 子代理的调用记在派生它的会话下。Replay 还会根据上述 harness 默认值记录每次调用的 agent（无论保护读取的是哪个 agent 请求头），以及派生它的 agent，即 Codex 的 `x-codex-parent-thread-id`：参见 [Agent 运行](../tutorials/plugin/router-replay)。记录对话 ID 不会改变保护范围，也不会在 session 范围下重置模型归属。

Responses API 将对话与响应链路分开。Router 不保存 Conversations 对象，会以 `unsupported_conversation` 拒绝指定 `conversation` 的请求，参见 [Responses 状态](../installation/protocol-compatibility#responses-state-custom-tools-and-verbosity)。`previous_response_id` 读取保留历史并提供内部链路跟踪键，不会加入或创建对话。该键不能替代路由学习保护所要求的 session 请求头；在 `scope: conversation` 下，保护按链路的根为其对话命名，如上所述。

## 按 Responses 线程选择模型 {#model-selection-by-responses-thread}

选择器读取请求自己的会话和 agent 上次使用的模型和空闲时间。假设 Codex 主线程使用模型 A，子线程使用模型 B，主线程恢复时读到的上一模型仍是 A。Replay 将这两个线程归入同一次运行。Codex 无需为此做任何设置。如果某个客户端在自己的请求头中标识线程，请为它的无状态 `/v1/responses` 请求设置 `identity.headers.agent`：

```yaml
global:
  router:
    learning:
      protection:
        identity:
          headers: {session: session-id, agent: thread-id}
```

即使关闭路由学习或保护，这项配置仍然生效。无需修改 `session_id_headers`。示例中的配置会替换所有客户端的默认 session 和 agent 请求头。要保留默认的会话识别规则，可以省略 `session`。显式设置 `session: x-session-id` 时，Router 无法通过 Codex 的 `session-id` 识别线程所属的会话。

请求需要携带完整对话（设置 `store: false` 或省略 `store`，且不带 `previous_response_id`）。如果无法识别会话，或未从显式配置的 agent 请求头中读到值，选择器会沿用原有的会话历史。新线程仍可通过共享的 `prompt_cache_key` 获得缓存亲和度。

## 请求所属的会话 {#chat-and-messages-api-priority}

无论请求来自哪个 API，它都属于一个会话。Router 在请求之间保留的一切都记在该会话下：会话的模型和用量、提供方自己的工具调用 id 和推理签名、粘性工具、脱敏、熔断器的计数、记忆和 Replay。按以下顺序，请求具备的第一个来源就是它的会话 id：

1. `identity.headers.session` 指定的请求头。
2. 显式固定的 `x-vsr-session-id`。
3. `session_id_headers` 中第一个存在的请求头。默认顺序为 `x-session-id`、`x-claude-code-session-id`、`x-litellm-session-id`；显式列表会替换这些默认值。OpenCode 子代理的请求属于发送时 `x-opencode-parent-session-id` 中的会话，否则属于 `x-parent-session-id` 中的会话。
4. harness 以其他方式指明的会话，例如 Codex 的 `session-id`：参见[上表](#choose-the-identity-you-need)。
5. 对于带 `store: true` 或 `previous_response_id` 的 Responses 请求，为其链路的第一个响应。
6. Anthropic `metadata.user_id`，存储时加 `ant-md-` 前缀。
7. 由第一条用户消息和已认证用户身份生成的指纹。
8. 没有已认证用户时，由对话开头生成的指纹，存储时加 `cc-start-` 前缀：取系统与开发者指令以及第一条用户消息各自的前 512 个字符；网关设置了已认证租户（`x-authz-tenant-id`）时也计入该租户。
9. 由 `x-request-id` 派生的哈希，作为最终回退。

保护从前四项读取同一个会话；设置了第一项时，只读取第一项。既不指明会话、也未设置 `store` 的 Responses 客户端可以用两种方式继续：重新发送整个对话，或使用响应的 id。Router 会为这两种方式都保留提供方的 id 和签名。

该顺序使显式会话键保持稳定，同时仍为只发送消息历史的客户端提供可用回退。同一对话的每个请求都会重复其开头，因此没有 session 请求头的客户端在整个对话中获得同一个会话 id：Replay 将其显示为一条轨迹，会话遥测在各轮之间累积，每一轮都能看到上一轮使用的模型。Router 只保存哈希。设置了 `USER_SCOPE_NAMESPACE_SECRET` 时，该哈希是以此密钥计算的 HMAC-SHA256，与响应缓存的作用域相同：没有该密钥的人无法从 id 验证猜测的对话开头，另一个部署对同样的开头也会得到不同的 id。未设置该密钥时为普通 SHA-256。

开头相同的两个对话（相同的指令和第一条消息，且属于同一租户）会共享这个 id。它们的 Replay、遥测和上一轮模型查询会因此合并；保护、粘性工具状态和 KV 放置则不会，因为派生指纹永远不会启用它们。派生指纹也不是持久的应用标识符：客户端改写历史开头（例如压缩历史）后会得到新的指纹。如果客户端表明自己做过压缩，或者请求[延续了该 session 的某个工具循环](../tutorials/learning/protection#hold-the-decision-on-tool-turns)，保护仍能认出新开头背后的对话。

## 隐私与稳定性 {#privacy-and-stability}

`x-session-id` 和 `x-claude-code-session-id` 在去除首尾空白后原样传递；Router 不会对其做哈希或加命名空间。不要在这两个头中发送密钥或原始个人数据。

若标识符必须按租户隔离或匿名化，请在客户端或受信任网关中转换，再将结果写入 `x-session-id`。该头具有最高的客户端提供优先级，因此下游 Router 功能会一致使用转换后的值。

在会话生命周期内保持所选 id 稳定。将同一个 id 复用于无关用户或对话，可能会混淆会话感知的路由状态、遥测或记忆范围。
