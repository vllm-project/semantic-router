---
is_mtpe: false
title: 协议兼容性矩阵
description: 将面向客户端的推理 API 与受支持的后端模型协议匹配，并理解跨协议功能边界。
translation:
  source_commit: "176c0d2738d26dccc01f549db1b8e4fc284e4ddd"
  source_file: "docs/installation/protocol-compatibility.md"
  outdated: false
---

# 协议兼容性矩阵

Semantic Router 在数据面两侧都支持三种推理线路格式，另外支持用于图像生成的 Images API 和用于文本转语音的 Speech API。客户端请求会被解码为与协议无关的形式，路由策略选择一个模型，再由该模型的 `api_format` 选择后端编解码器。Chat、Responses、Messages 和 Images 的响应会被翻译回客户端原来的格式。Speech 响应是后端的音频字节，原样转发。

```text
client endpoint -> client codec -> routing -> backend codec -> model endpoint
```

协议兼容性与目标配置和部署支持是两回事：

- URL、权重、请求头、发现以及 producer 保留，请参阅[后端目标兼容性](backend-target-compatibility)；
- 项目维护的技术栈、集成和硬件配置，请参阅[部署支持](support-matrix)。

客户端连接设置、虚拟模型限制以及工具循环检查，请从[接入你的 agent](agent-harness) 开始。

## 面向客户端的协议 {#client-facing-protocols}

| 客户端 API | 推理端点 | 非流式 | 流式 | 可用性 |
| --- | --- | --- | --- | --- |
| OpenAI Chat Completions | `POST /v1/chat/completions` | 支持 | 支持 | 在公开推理监听器上可用。 |
| OpenAI Responses | `POST /v1/responses` | 支持 | 支持 | 需要 `global.services.response_api` 及其存储可用。Router 自己负责的对象操作不会转发给模型后端。 |
| Anthropic Messages | `POST /v1/messages` | 支持 | 支持 | 发送 Anthropic 请求结构和合适的 `anthropic-version` 请求头。客户端认证仍取决于具体部署。 |
| OpenAI Images | `POST /v1/images/generations` | 支持 | 不支持 | 只由 `output` 为图像的决策作答。参见 [Images API](../api/router#images-api)。 |
| OpenAI Speech | `POST /v1/audio/speech` | 支持 | 不支持 | 按输入文本路由到 `api_format: speech` 的模型。音频字节原样转发。参见 [Speech API](../api/router#speech-api)。 |

公开监听器还提供 `GET /v1/models` 和 Anthropic 的 `POST /v1/messages/count_tokens`，编码 agent 在读取文件之前用后者估算文件大小。完整的方法与路径清单、Responses 对象操作和请求示例，请参阅 [Router API](../api/router)。

System One 是一个独立的类型化 API：

- **端点：** `POST /v1/systemone`（别名 `/v1/decisions`）和 `GET /v1/systemone/models`。
- **可用性。** 当 `listeners[].apis.systemone.models` 发布了具体模型时，它在两种启动模式下都可用。Router 模式还可以通过 `api: systemone` 入口和匹配的监听器授权发布一个显式的原生配方。
- **不做翻译。** 这些类型化请求不使用 Chat 协议翻译矩阵，也不使用 Chat 模型允许列表。

参见 [System One 快速开始](../model-runtime/get-started/quickstart.md)。

## 后端模型协议 {#backend-model-protocols}

在每个 `providers.models[]` 条目上设置 `api_format`。它描述该模型端点实现的线路契约，而不是提供方品牌。

| `api_format` | 后端请求和响应结构 | 默认上游路径 | 说明 |
| --- | --- | --- | --- |
| `openai` | OpenAI Chat Completions | `/v1/chat/completions` | 省略 `api_format` 时的默认值。`backend_refs[].chat_path` 可以覆盖 Chat 路径。 |
| `responses` | OpenAI Responses | `/v1/responses` | 后端本身必须实现 Responses 线路契约；启用 Router 的 Responses 服务不会给后端增加这个 API。 |
| `anthropic` | Anthropic Messages | `/v1/messages` | 在 backend ref 上配置提供方认证和必需的版本请求头。vLLM 从 0.11.1 起提供该 API，因此 vLLM 后端保持 `provider: vllm`，它会发送 vLLM 为 `--api-key` 校验的 bearer token。 |
| `images` | OpenAI Images | `/v1/images/generations` | 只生成图像，供[输出](../tutorials/decision/output)为图像的决策使用；从不流式返回。 |
| `speech` | OpenAI Speech | `/v1/audio/speech` | 朗读输入文本。`stream: true` 和 `stream_format` 会被拒绝。响应是后端的音频，而不是 JSON 补全，因此响应策略、响应缓存、token 限制和成本估算都不适用。请求文本检查仍会运行，但只针对 `input`：`instructions`、`ref_text` 和其他字段不经检查直接转发。不能朗读的模型会以 `unsupported_capability` 失败关闭。 |

这几个字段容易混淆：

- 模型的 `api_format` 选择请求、响应、错误和流式的编解码器；
- backend ref 的 `protocol` 选择 HTTP 或 HTTPS 传输；
- backend ref 的 `provider` 提供特定于提供方的认证和路径默认值。它并不证明该端点实现了某种 API 格式。

对每种后端格式，`endpoint` 中的完整 URL 指定完整的上游 API 根路径。其路径会被保留，协议操作后缀只追加一次；只有当 URL 没有路径时，才使用协议默认的 `/v1` 基础路径。`chat_path` 只适用于 Chat Completions。

使用 `--gateway extproc` 时，为 HTTPS 后端生成的 Envoy cluster 会同时校验服务器证书链及其 DNS 主机名：

- **每个池一个主机名。** 受支持的 Envoy 运行时在一个 cluster 内共享 TLS 上下文，因此一个 HTTPS 副本池必须保持同一个主机名和同一个 `tls` 块。不同的 HTTPS 主机请使用不同的模型别名。
- **不接受 IP 字面量。** IP 字面量形式的 HTTPS 目标会被拒绝，而不是悄悄削弱主机名校验。
- **CA 证书包。** 后端的 `tls.ca_file`（否则为 `providers.defaults.tls.ca_file`）指定其证书必须链接到的证书包；参见[信任私有 CA](backend-target-compatibility#trust-a-private-ca)。两者都没有时，与 `vllm-sr serve` 一起使用的自定义 Envoy 镜像必须在 `/etc/ssl/certs/ca-certificates.crt` 提供系统 CA 证书包。缺少该信任库时，启动校验会失败，而不是悄悄关闭校验。

### 警告表示什么 {#what-a-warning-means}

翻译警告表示：客户端或后端没有收到对方发送的某项内容，或收到时已被改变。Router 把它计入 `llm_translation_lossy_total`，以 debug 级别记录日志，并在非流式回复的 `x-vsr-warnings` 中列出。流在得知自身的损失之前就已发送响应头，因此这些损失只计数和记录日志，每个回复一次。

无论客户端和后端使用哪种格式，一个普通的问题、它的工具及其回答都不带警告。Router 不会为以下内容发出警告：

- 按后端发送的原样到达客户端的回复；
- 为 `null` 或空的字段，或者要求后端照常处理的请求字段，例如 `service_tier: auto`；
- 只描述回复的内容：由谁提供、有多快、请求设置了什么、`usage` 如何细分；
- 客户端库为自己发送的内容，例如 Codex CLI 的 `client_metadata`。

### Router 不建模的响应字段 {#response-fields-the-router-does-not-model}

提供方和网关会在回复中加入自己的字段：网关的 trace ID 或积分、提供方元数据，或者提供方在 Router 建模之前就已发布的字段。任何后端都可以发送这些字段，无需任何设置。下面两个后端，一个通过网关提供 Anthropic Messages 格式，一个通过中继提供 Chat Completions，除了地址之外不需要任何配置，即使每个回复都在 `usage` 中带有 `"credits_used": 7` 这样的字段：

```yaml
providers:
  models:
    - name: claude-via-gateway
      provider_model_id: example-claude
      api_format: anthropic
      backend_refs:
        - name: gateway
          provider: anthropic-compatible
          endpoint: https://gateway.example.com/anthropic
    - name: gpt-via-relay
      provider_model_id: example-gpt
      api_format: openai
      backend_refs:
        - name: relay
          provider: openai-compatible
          endpoint: https://relay.example.com/v1
```

- 带有其 `api_format` 未定义字段的回复、流事件或错误体仍然成功。使用后端格式的客户端原样收到回复，包括该字段。其他格式的客户端收到翻译后的回复，不含该字段。
- 翻译后的回复会把每个带有值的此类字段报告为 `dropped`，`usage` 内的字段除外。参见[警告表示什么](#what-a-warning-means)。
- Router 建模的字段仍会被校验：它们的类型和取值、用量合计、流式用量计数器从不减少的规则，以及任何计数器都不能为负的规则。Router 不建模的字段从不计入用量，响应缓存存储的回复也不含它。
- 当 Chat Completions 回复把其用量计数器命名为 `input_tokens` 和 `output_tokens` 时（一些位于 Anthropic 模型前面的中继就是这样），Router 会把它们读作 `prompt_tokens` 和 `completion_tokens`。
- 提供方自有结构的错误体按后端的 `provider` 解码：`cloudflare-workers-ai`、`openrouter` 和 `snowflake-cortex`。
- 带有 `fusion`、`flow` 或 `reasoning_mom_responses` 的 Chat 回复会被拒绝。这些名称属于 Router 自己的 Looper 输出，因此客户端不能在这些名称下收到后端的值。

这适用于第一次尝试和原生回退，也适用于非流式、流式和 gzip 压缩的回复。

### 网关对一次调用的收费 {#a-gateways-charge-for-a-call}

按调用计费的网关可以在回复的用量中以 `total_cost` 报告其收费，例如 `"total_cost": 3e-05`，适用于 Chat Completions、Responses 和 Messages：在非流式回复中，以及在流的用量中，即 Chat 的最终用量块、Responses 的 `response.completed`，或 Messages 的 `message_start` 和 `message_delta`（以最后一个为准）。Router 把它读作该调用的计费成本：

- `x-vsr-cost` 报告它，代替按模型定价计算的用量，`x-vsr-cost-source` 为 `billed`。没有收费时，用量照旧计价，缓存读取和写入按各自的费率，来源为 `priced`。流在其用量出现之前就发送了响应头，因此两个响应头都不带。
- Router Replay 把它记录为调用的 `actual_cost`，并带有 `cost_accounting.cost_source: billed`。支出预算、会话遥测和 `llm_usage` 日志事件计入同一个数字。
- 它以模型的 `pricing.currency` 读取，模型没有定价时为 USD。
- 任何格式的客户端都会在其自己的用量对象中以 `total_cost` 收到它，因此读取流用量的客户端会在 token 旁边找到这笔收费。
- 负的收费会被忽略。用量涵盖多次调用的 Looper 回答不采用计费成本。响应缓存命中没有发出调用，因此 Router 不为它计入成本，尽管存储的回复用量中仍显示原始调用的 token 和收费。

OpenRouter 在 Chat Completions 上以 `cost` 报告其收费，单位为 credits，位于非流式回复的用量中以及流的最终用量块中。对于 `provider` 为 `openrouter` 的后端，Router Replay 把这笔收费记录在调用成本旁边，即 `cost_accounting.reported_charge`，并带有 `reported_charge_unit: credits`。credits 不是模型的币种，因此该调用的成本仍是其用量按模型定价计算的结果：

- `cost` 为零时记录为零收费。没有 `cost` 的回复没有收费：`cost_details.upstream_inference_cost`（OpenRouter 向上游支付的费用）永远不会代替它。在用量块之前结束的流既没有收费也没有用量，无论它发送了什么结束原因。
- 其他后端的 `cost` 没有 Router 已知的单位，因此不会被读取。
- 这笔收费不用于任何计价。支出预算、会话遥测和 `x-vsr-cost` 从不读取它，客户端收到的 OpenRouter 回复照旧不带它。Router 由两次调用重建的上下文恢复回答不记录收费。

回退会把每次尝试的成本分开。回退结果的 `execution_record` 中，每次尝试都有自己的 `cost`（带有其 `currency` 和 `cost_source`），以及自己的 `reported_charge` 和 `reported_charge_unit`；零仍为零。Router 结算了其回答的那次尝试带有与其记录相同的数字，即使响应守卫随后拒绝了该回答或其流被截断。在它之前失败的尝试保留其回复报告的用量和收费（例如被拒绝的回答），但没有成本。当它到达了提供方（例如 `429`）时，其成本是未知的，而不是零：记录在 `cost_accounting.unpriced_attempts` 中计入它，在 Replay 的覆盖率和运行视图中永远不会完全计价，并且不声明任何节省（`baseline_unavailable: fallback_attempt_unpriced`）。没有收到回复的失败尝试（因为连接失败、被重置或超时）没有产生费用，也不会被计入，与没有提供方作答的请求一样。

backend ref 设置 `compat_gateway`（也写作 `openai_compat_gateway`）已不再存在。仍设置它的配置：

```yaml
providers:
  models:
    - name: claude-via-gateway
      provider_model_id: example-claude
      api_format: anthropic
      backend_refs:
        - name: gateway
          provider: anthropic-compatible
          endpoint: https://gateway.example.com/anthropic
          compat_gateway: true
```

会以下面的消息加载失败。删除该字段即可：

```text
providers.models[claude-via-gateway].backend_refs[0]: compat_gateway was removed; gateway response fields are accepted by default, so delete it
```

## 客户端到后端矩阵 {#client-to-backend-matrix}

每种客户端格式都可以路由到每种后端格式。每个单元格在非流式和流式模式下都有覆盖。

| 客户端协议 | `openai` 后端 | `responses` 后端 | `anthropic` 后端 |
| --- | --- | --- | --- |
| OpenAI Chat Completions | 支持 | 通过编解码器翻译支持 | 通过编解码器翻译支持 |
| OpenAI Responses | 通过编解码器翻译支持 | 支持 | 通过编解码器翻译支持 |
| Anthropic Messages | 通过编解码器翻译支持 | 通过编解码器翻译支持 | 支持 |

“支持”表示 Router 负责请求、响应、传输错误和流式的翻译路径。它并不表示一种协议的每个字段都能用其他每种协议表示，也不表示端点背后的每个模型都支持所请求的能力。

## 功能可移植性 {#feature-portability}

Router 在编码后端请求之前检查所需的语义。所选后端格式无法表示的功能会明确失败，而不是被悄悄丢弃。可选的采样控制是例外：它会对该后端省略并报告为 `dropped`，因此模型永远不会因为它而被跳过（参见[可选的采样控制](#optional-sampling-controls)）。

| 语义功能 | Chat Completions | Responses | Messages |
| --- | --- | --- | --- |
| 文本、图像输入和文件输入 | 支持 | 支持 | 支持 |
| 工具、并行工具调用和严格工具 schema | 支持 | 支持 | 支持 |
| 自定义（自由格式）工具及其调用 | 支持 | 支持 | 不支持 |
| 文本详略程度（`low`、`medium`、`high`） | 支持 | 支持 | 不转发；报告为 `dropped` |
| 严格 JSON Schema 输出 | 支持 | 支持 | 支持 |
| 非流式和流式响应 | 支持 | 支持 | 支持 |
| 推理内容和推理强度 | 支持，签名的 thinking 块仅在选择启用时 | 支持，签名的 thinking 块仅在选择启用时 | 支持 |
| 推理摘要请求（`reasoning.summary`） | 不转发，因为后端无需请求就会返回推理 | 支持；如果提供方用 `chat_template_kwargs` 控制推理，则报告为 `dropped` | 以 [`thinking.display`](#what-a-client-sees-of-the-reasoning) 支持 |
| 不带 schema 的 JSON 对象模式 | 支持 | 支持 | 不支持 |
| 音频输入 | 支持 | 不支持 | 不支持 |
| 托管的图像生成生命周期 | 不支持 | 支持 | 不支持 |
| 多个响应候选（`n` 大于 1） | 仅非流式。流式请求会在派发之前以 `stream_multiple_choices` 失败，除非 `request_params` 的 `max_n: 1` 把它降为一个选项。Looper 决策（例如 Ratings）只有在它发出的每次模型调用都因这个原因被拒绝时，才会以同样的错误失败。如果任何调用通过了这项检查，或因其他原因失败，该决策保留自己的结果 | 不支持 | 不支持 |
| 提示词缓存指令 | 支持 | 不支持 | 支持 |
| 提示词缓存键（`prompt_cache_key`） | 支持 | 支持 | 不转发，因为 Messages 按提示的文本查找缓存 |
| 助手消息阶段（`input[].phase`：`commentary` 或 `final_answer`） | 不转发，因为只有 OpenAI 的模型读取它 | 支持 | 不转发，因为只有 OpenAI 的模型读取它 |
| 推理 token 预算 | 支持（扩展） | 不支持 | 支持 |
| Seed 以及 frequency 或 presence 惩罚 | 支持 | 不转发；报告为 `dropped` | 不转发；报告为 `dropped` |
| `top_k` 采样 | 支持（扩展） | 不转发；报告为 `dropped` | 支持非负值；`-1`（不限制，即 Messages 的默认值）不转发，报告为 `dropped` |
| `min_p` 和 repetition 惩罚 | 支持（扩展） | 不转发；报告为 `dropped` | 不转发；报告为 `dropped` |
| Cache salt | 支持（扩展） | 不支持 | 不支持 |
| token logit 偏置（`logit_bias`） | 支持 | 不转发；报告为 `dropped` | 不转发；报告为 `dropped` |
| 停止序列 | 支持 | 不支持 | 支持 |
| 原生响应或对话状态字段 | 不支持 | 支持 | 不支持 |
| 延迟工具加载（`tools[].defer_loading`） | 不支持；选择启用后完整发送工具 | 不支持；选择启用后完整发送工具 | 发往 `anthropic` 后端时支持，发往 `responses` 后端上的 GPT 时以 OpenAI 的形式支持；其他情况选择启用后完整发送工具 |
| Anthropic 服务端工具、其结果块和引用 | 不支持 | 不支持 | 发往 `anthropic` 或 `anthropic-compatible` 后端时支持 |

该表描述的是编解码器的表示能力，而不是模型能力。例如，某个 OpenAI 兼容服务器可以接受 Chat 请求结构，却对特定模型拒绝图像或工具。在把实际端点和模型版本加入路由池之前，请先验证它们。

### 图像与空文本 {#images-and-empty-text}

Responses 要求每个输入图像都带有详细程度。没有详细程度的图像（每个 Messages 图像和工具结果图像都是如此）到达 Responses 后端时带有 `detail: auto`，即 Responses 的默认值。

Chat 的工具消息只能携带文本。发往 Chat 后端时，工具结果中的图像（例如 Claude Code 对图片的 `Read`，或 Codex 的 `view_image` 返回的图像）会放在紧跟在作答该轮次的工具消息之后的一条用户消息中，开头为 “The tool results above returned these images.”；结果只包含图像的工具消息会说明图像随后附上。`x-vsr-warnings` 把这次移动报告为 `approximated`，字段为 `messages[].content.tool_result.image`。工具结果中的其他媒体（例如文档）仍会以 `tool_result_media` 被拒绝。

Messages 没有图像详细程度，也没有文档文件名。发往 `anthropic` 后端时，`auto` 以外的图像 `detail` 和文件的 `filename` 会被省略，`x-vsr-warnings` 把每一项报告为 `dropped`。

把 Chat 历史翻译给 Anthropic Messages 后端时，空文本块会被省略：

| Chat 输入 | 发给 Messages 的形式 |
| --- | --- |
| 与 `tool_calls` 并列的助手 `content: ""` | `content: null` |
| 空的工具结果 | 其调用 ID，带 `content: []` |
| 空的系统提示词 | 无；被省略 |
| 非空文本，包括空白字符 | 相同的文本 |
| 只包含空文本的消息，或携带缓存指令的空文本块 | 无；请求被拒绝，因为移除它会丢弃一个轮次或一个缓存边界 |

### 空回答 {#empty-answers}

模型可以在无话可说时结束轮次，Anthropic 对此回复 `end_turn` 且没有内容块。Router 会把它作为空补全传递，无论非流式还是流式：Messages 客户端收到带 `end_turn` 的 `content: []`，Chat Completions 客户端收到 `content: ""` 且 `finish_reason: stop` 的助手消息，Responses 客户端收到一个没有输出的 `completed` 响应。Router Replay 把它记录为 `completed`，包含其用量和成本。在其他任何停止原因下没有输出的回复（例如没有指明任何调用的工具调用），以及缺少停止原因或 `message_stop` 的流，仍然是无效的上游回答。

Chat Completions 后端可以用 `content: null` 给出同样的回答：vLLM 启用推理解析器或工具解析器、而模型没有写出文本时就可能这样。`finish_reason` 为 `stop`、`length` 或 `content_filter` 时，Router 把它当作 `content: ""`，因此 Chat Completions 客户端收到 `content: ""`，Messages 客户端收到一个空文本块，Responses 客户端收到一条文本为空的消息。`finish_reason` 为 `tool_calls` 却没有任何调用时，它仍然是无效的上游回答。

Chat Completions 后端也可能在任何回答之前就以 `finish_reason: content_filter` 结束流，而同一请求不走流式时却能完整回答，某个网关目前对整个模型系列都是这样，其中一些模型会先流式输出推理内容。Router 会先扣住这种流要发给客户端的内容（包括推理内容），直到模型给出第一段回答：文本、工具调用或图像。扣住期间，客户端每 15 秒收到一条 SSE 注释（`: keep-alive`），这样会放弃无响应连接的客户端或代理在模型推理时也会保持连接。在任何回答之前就被过滤结束的流，会以非流式方式再次发给同一模型，客户端（无论使用哪种 API）把这个回答作为自己的流收到，用量包含两次调用，且不含被扣住的推理内容。回答已经到达客户端的流永远不会再次发送，因此会像后端那样以 `content_filter` 结束。

### Router 拒绝的 Chat 请求字段 {#chat-request-fields-the-router-refuses}

对于无法带到每种后端的 Chat Completions 字段，Router 会失败关闭：请求收到 `400` 和下表中的错误码，不会到达任何后端。如果某个值所要求的，后端在没有该字段时也会照做，则该值会被接受，后端收到不含该字段的请求。其中 `x-vsr-warnings` 只把 `safety_identifier` 报告为 `dropped`，因为提供方本来会使用它。`null` 值视为没有该字段。

| 字段 | 错误码 | 接受的值 |
| --- | --- | --- |
| `audio` | `unsupported_audio` | 无 |
| `function_call` | `unsupported_function_call` | 无 |
| `functions` | `unsupported_functions` | 无 |
| `logprobs` | `unsupported_logprobs` | `false` |
| `modalities` | `unsupported_modalities` | 恰好为 `["text"]` |
| `moderation` | `unsupported_moderation` | 无 |
| `prediction` | `unsupported_prediction` | 无 |
| `prompt_cache_options` | `unsupported_prompt_cache_options` | 无 |
| `prompt_cache_retention` | `unsupported_prompt_cache_retention` | 无 |
| `safety_identifier` | `unsupported_safety_identifier` | 任意字符串：供提供方滥用监控使用的终端用户 ID，后端不会使用它 |
| `service_tier` | `unsupported_service_tier` | `"auto"` 和 `"default"` |
| `top_logprobs` | `unsupported_top_logprobs` | `0` |
| `web_search_options` | `unsupported_web_search_options` | 无 |
| `messages[].audio`，即重放历史中的输出音频 | `unsupported_output_audio` | 无 |
| `messages[].function_call`，即历史中的旧式函数调用 | `unsupported_legacy_function_call` | 无 |
| `messages[].tool_calls[].function.TokenizedArguments` | `unsupported_messages_tool_calls_function_tokenized_arguments` | 无 |
| 消息角色无法容纳的内容部分，例如系统消息中的图像 | `unsupported_content` | 无 |
| `type` 不是 `function` 或 `custom` 的工具 | `unsupported_tool` | 无 |
| 类型为 `allowed_tools` 的 `tool_choice` | `unsupported_tool_choice` | 无 |
| `text`、`json_object` 或 `json_schema` 以外的 `response_format` | `unsupported_output_format` | 无 |

Responses 请求的 `service_tier`、`safety_identifier`、`background: false` 和 `top_logprobs: 0` 遵循同样的规则。这些字段的其他任何值都会以 `unsupported_<field>` 失败；它的其他 Router 无法携带的顶层字段，即 `context_management`、`conversation`、`max_tool_calls`、`moderation`、`prompt` 和 `prompt_cache_options`，同样如此。

### 会话在提供方缓存中的名称 {#the-sessions-name-in-the-providers-cache}

提供方把一个模型的调用分散到许多机器上，只有读过某个提示的那台机器缓存了它。`prompt_cache_key` 让同一对话的调用留在一起。Messages 客户端没有这个字段，多数 Chat 客户端也不发送它，因此 Router 会自己把它们的会话告诉 `openai` 和 `responses` 后端：

- **名称**是用户、[客户端给出的会话](../api/session-identification#choose-the-identity-you-need)以及（对子代理的调用）agent 的哈希。每个 Router 给出的都相同，换模型、配方更新版本和压缩之后也不变。没有给出会话的请求没有名称。
- **客户端自己的键**原样发送；比 OpenAI 接受的 64 个字符更长时，发送它的哈希。
- **拒绝该字段的后端**不会收到它，前提是模型的 [`unsupported_capabilities`](#sampling-controls-a-backend-rejects) 列出了 `prompt_cache_key`；`provider: gemini`、`groq` 和 `nvidia-nim` 会自行列出。未列出却仍然拒绝它的后端会再收到一次不带该字段的相同请求，此后不再收到名称；日志记为 `prompt_cache_key_refused`。在 Envoy 之后，那第一个请求会失败，因此请在那里列出该字段。
- **决策**可以用 `request_params.blocked_params: [prompt_cache_key]` 让它的所有模型都不收到名称。

### 推理之后的答案 {#the-answer-after-reasoning}

推理解析器（例如 vLLM 的 `qwen3` 解析器）会在结束思考标签处拆分模型输出，并把模型在其后写下的空行留在答案开头。Router 会去掉带推理的回复中第一段答案文本前面的空白，因此 Chat Completions、Responses 和 Messages 客户端读到的是 `Red`，而不是空行加 `Red`，缓冲和流式都一样。没有推理的回复保留原文，包括开头的空白；推理内容和工具调用不会被改动。

Messages 客户端经由 `anthropic` 后端流式读取推理时，仍按后端原样收到帧，答案前的分隔空白会保留。

### 使用其他后端的 Anthropic Messages 客户端 {#anthropic-messages-clients-on-other-backends}

对于使用 Chat Completions 或 Responses 后端的 Anthropic Messages 客户端：

| Messages 控制 | 结果 |
| --- | --- |
| `thinking.type: adaptive` | 应用后端模型的默认推理行为；保留 `output_config.effort`。 |
| `thinking.type: between_tools` | 与 `adaptive` 相同。只有 Claude Sonnet 5.5 有这一类型。请求保留客户端推理设置的 Messages 后端会原样收到它，其他 Claude 模型会拒绝它。 |
| `thinking.display: omitted` | 从翻译后的响应中移除推理内容，包括流式输出。输出上限被推理用尽的回答会以没有内容块和 `max_tokens` 停止原因返回，无论非流式还是流式。 |
| `thinking.display: summarized` 或 `updates`（Claude Code 会发送这些值） | Router [向 Responses 后端请求摘要](#what-a-client-sees-of-the-reasoning)；Chat Completions 后端无需请求就会返回推理。两者都以 thinking 形式返回。 |
| `thinking.block_binding` | 省略，因为只有 Anthropic 会把 thinking 与它所在的对话绑定。`x-vsr-warnings` 为 `thinking.block_binding` 报告一条 `dropped` 诊断。 |
| `thinking.type: disabled` | 需要配置的推理家族和有效的后端推理关闭控制。无论决策如何选择，后端都在关闭推理的情况下运行，`x-vsr-trace` 的 `reasoning` 成员为 `off`。同时发送的 `output_config.effort` 不会转发，因为在这些 API 上 effort 表示推理多少。 |
| `keep: all` 的 `context_management` 编辑 `clear_thinking_20251015` | 被省略，因为它没有效果。会改变历史的编辑会被拒绝。 |
| 发往 Responses 后端的 `cache_control` 边界 | 被省略，因为 Responses 无法表示它们。提示词和工具结果仍会派发，`x-vsr-warnings` 为 `cache_control` 报告一条 `dropped` 诊断。 |
| 发往 Chat Completions 后端的 `cache_control` 边界 | 后端能读取时保留：Claude 模型、`provider: openrouter` 或 `dashscope`，以及在 `capabilities` 中列出 `cache_directives` 的模型。发往其他后端时省略并报告同样的诊断，因为 OpenAI 和 Mistral 会拒绝带有该字段的请求。Chat Completions 客户端自己发送的边界也遵循这条规则。 |

其他不受支持的控制会以类型化的请求错误失败。

在每种后端上，`max_tokens` 都同时涵盖 thinking 和回答。没有 `thinking`、而其决策打开了推理的请求，可能把较小的 `max_tokens` 花在 thinking 上，返回时没有文本。设置了 `providers.defaults.reasoning_min_output_tokens` 时，低于该上限的此类请求会在关闭模型推理的情况下到达后端；参见[模型推理](model-reasoning#turn-reasoning-off-for-small-output-limits)。

停止序列也可能在产生任何文本之前就结束此类请求，因为 vLLM 等后端会把 `stop_sequences` 与 thinking 和回答一起匹配。因此，设置了 `stop_sequences` 的此类请求会在关闭模型推理的情况下到达后端；参见[模型推理](model-reasoning#turn-reasoning-off-for-requests-with-stop-sequences)。

回复以 `anthropic` 后端给出的结构到达这些客户端：

- **Thinking 签名。** 每个 thinking 块都带有 `signature`，后端没有提供时为空。流在 `content_block_start` 上发送它，并以一个空的 `signature_delta` 结束该块。之后的轮次把这样的块发回时，无论后端是什么格式，Router 都会接受。
- **标识符。** 消息 id 以 `msg_` 开头，每个工具调用 id 以 `toolu_` 开头。两者都由后端的 id 派生，因此非流式和流式回复携带相同的 id，客户端发回的 `tool_result` 块也能与其调用配对。
- **`message_start` 上的输入用量。** 这些后端只在回答结束时报告用量，因此流的 `message_start` 报告的是 Router 对输入 token 的估算。最后的 `message_delta` 报告后端的计数。

### 请求扩展字段 {#request-extension-fields}

有些后端接受其线路契约未声明的顶层请求成员，例如某个 vLLM 分支可能读取用于加速算法的 `vllm_xargs`。Router 对这类请求失败关闭：未建模的成员会在模型选择和插件执行的中性翻译中被悄悄抹去，因此它会被拒绝，而不是丢失。

在 `global.router.allow_request_extension_fields` 中列出某个成员会改变这一点：

- **在入口处捕获。** Router 在解码之前把该成员从请求中取出（受扩展预算限制），并在路由、模型改写和策略插件中不透明地携带它。
- **同格式派发时合并。** 后端以原始值收到该成员；重放的请求保留原始字节。
- **跨格式时丢弃并报告。** 把请求翻译为另一种线路格式的派发会丢弃该成员，并在 `x-vsr-warnings` 中给出 `dropped` 诊断。
- **从不解释。** Router 不读取该成员的值，它也从不影响路由决策。未列出的每个成员仍然失败关闭。

```yaml
global:
  router:
    allow_request_extension_fields:
      - vllm_xargs
```

### 对话中的 system 和 developer 消息 {#system-and-developer-messages-inside-the-conversation}

位于第一条对话消息之前的 system 和 developer 消息位于请求开头：Chat Completions 和 Responses 后端最先收到它们，Messages 后端在 `system` 中收到它们。之后出现的此类消息保留在客户端放置的位置，无论由哪种客户端协议发送。Claude Code 会为其环境部分和文件变更通知插入一条，Chat 和 Responses 客户端会在会话中指令变化时发送一条。

- Chat Completions 和 Responses 后端在同一位置把它作为 system 或 developer 消息收到。
- Messages 后端在同一位置把它作为 system 消息收到。
- 对于 Chat Completions 或 Messages 后端，位于工具调用及其输出之间的 system 或 developer 消息会移到输出之后，无论由哪种客户端协议发送。这同样适用于同格式请求。后端需要在调用之后紧接着看到输出。`x-vsr-warnings` 对 Responses 客户端报告 `input` 的 `approximated` 诊断，对 Chat 或 Messages 客户端报告 `messages` 的该诊断。Responses 后端保留原始顺序，除非 `messages[].role` 把该指令转换为用户文本；该转换会把它移到输出之后，并报告两条诊断。
- 在 `messages[].role` 下，空的指令文本不会生成用户轮次。对于 Messages 后端，Chat 和 Responses 客户端的空指令会被省略，与空的顶层指令相同。逐消息的 `output_config.effort` 控制会被保留。被 `messages[].role` 省略的指令不会产生位置警告。重新编码后不剩任何消息的 Messages 请求会以 `anthropic_messages_required` 失败。

对于只接受一条且只能在开头的 system 消息的模板，参见[聊天模板拒绝的 system 消息](#system-messages-a-chat-template-refuses)。

### 模型无法读取的文件 {#files-a-model-cant-read}

声明的能力中不含 `file_input` 的模型无法接收文件，因此包含文件的请求会以 `unsupported_capability` 失败。这对编码 agent 很重要：读取 PDF 的 agent 会把它作为工具结果中的文档返回，而会话之后的每次调用都会重新发送它。

在 `global.router.allow_lossy_translation` 中列出 `content.file` 会改变这一点：

- **每个文件变为一条说明。** 此类模型收到一条简短说明，告知文件没有发送，以便 agent 用其他方式读取它。
- **会被报告。** `x-vsr-warnings` 为 `content.file` 报告一条 `dropped` 诊断。
- **有能力的模型不受影响。** 声明了 `file_input` 或没有声明任何能力的模型，仍会收到文件。

### 模型无法读取的图片 {#images-a-model-cant-read}

编程 agent 会用自己的工具（例如 Codex 的 `view_image`）打开图片，并在该会话之后的每次调用中重新发送它。如果决策中没有任何模型声明 `vision` 或 `image_input`，或者客户端指定的模型没有声明，那么每张图片的位置上会是一行文字：说明图片已被省略，请模型在没有它的情况下继续。这不需要任何设置。

- **会被报告。** `x-vsr-warnings` 为 `content.image` 报告一条 `dropped` 诊断。
- **用户刚刚发送的图片**会以 `unsupported_capability` 被拒绝，因为用户可以对此作出处理。它指请求以用户最新的消息结尾、且该消息中带有的图片。下一条消息会通过，图片的位置上是那行文字。
- **能读取图片的模型优先。** 如果决策中有这样的模型，请求会带着图片发给它。其他模型是该决策[回退](model-configuration#fall-back-to-another-model)的最后候选，在它失败时使用。
- **没有声明任何能力的模型**仍会收到图片。

### 请求最多可以声明多少个工具 {#how-many-tools-a-request-may-declare}

默认情况下，一个请求最多可以声明 512 个工具。声明更多工具的请求会在路由之前被拒绝，返回 HTTP 400、代码 `tools_limit`，消息中写明工具数量和上限，例如 `tool limit exceeded: the request declares 600 tools, and the Router accepts at most 512`。

- **Router 的上限。** 由 `global.router.max_tools_per_request` 设置，最大为 4096。默认值取主要提供商中接受工具最少的数量：Vertex AI 上的 Gemini 最多接受 512 个函数声明，而 OpenAI 和 Anthropic 的 API 接受得更多。
- **模型的上限。** `providers.models[].max_tools` 声明该模型的后端最多接受的工具数，例如当 Router 允许更多工具时，为 Gemini 模型设置 `512`。自动路由会为声明更多工具的请求跳过该模型，选择决策中能接受这些工具的候选模型。没有候选模型能接受，或者请求指定了该模型时，客户端会收到同样的 400，消息中写明该模型的上限，例如 `tool limit exceeded: the request declares 600 tools, and model "gemini-flash" accepts at most 512`。

```yaml
global:
  router:
    max_tools_per_request: 1024
providers:
  models:
    - name: gemini-flash
      max_tools: 512
```

### 延迟工具加载 {#deferred-tool-loading}

Messages 客户端可以在对话中途改变请求，而不触动请求的开头，从而使提示缓存和模型之前的 thinking 保持有效：

- **`tools[].defer_loading`** 声明一个模型暂时看不到的工具。工具搜索结果中的 `tool_reference` 会让模型看到它。
- `role: "system"` 消息中的 **`tool_addition` 和 `tool_removal`** 块按名称或以完整定义提供一个工具，或收回一个工具。
- **`clear_at: next_user_message`** 让一条 system 消息在用户的下一条消息处失效。

Claude Code 在工具搜索和较晚连接的 MCP 服务器上使用前两种。

**能接受它们的后端**会按客户端发送的原样收到它们，`provider: anthropic` 就是这样的后端。对于 Claude 前面的网关，请在模型的 `capabilities` 中说明它接受什么：

- `deferred_tools`：`defer_loading` 和 `tool_reference`，不需要 beta 头。
- `mid_conversation_changes`：除此之外还有 `tool_addition`、`tool_removal` 和 `clear_at`。没有对应的 beta 头时，Anthropic 会拒绝工具变更，因此网关必须转发客户端的 `anthropic-beta`。

**Responses API 上的 GPT** 在对话第一次提到某个延迟工具的位置收到它：位于搜索结果之后，或位于提供或定义它的消息之后的一个 `additional_tools` 项中。尚未被提到的工具不会发送。因此工具列表保持不变，提示缓存也随之保留，且无需任何人接受损失。这适用于 `provider: openai` 上的 GPT-5.6 及之后的模型。对于网关，请在模型的 `capabilities` 中列出 `additional_tools`，但 GPT-5 和 GPT-5 Codex 模型除外：它们接受该项，却会拒绝下一个请求，因为其中对这类工具的调用没有命名空间。被收回的工具会离开列表，此时提示会被重新读取一次。

**其他任何后端**收到的是模型此刻可以调用的工具，每个都是完整定义：对话中加入的工具位于已声明的工具之后，新的定义取代之前的定义，被收回的工具不再出现。完整发送延迟工具会消耗延迟加载本可节省的上下文，因此需要运维人员同意：

- **未同意时，** Router 以 `unsupported_tools_defer_loading` 拒绝带有 `defer_loading` 的请求。如果配置中没有模型接受延迟工具，则在路由之前拒绝。Claude Code 随后会不带该字段重试，并在每次调用中发送每个工具的定义。
- **在 `global.router.allow_lossy_translation` 中列出 `tools.defer_loading` 时，** 工具搜索保持开启。`tool_reference` 以工具名称的形式到达后端，`x-vsr-warnings` 为 `tools.defer_loading` 报告一条 `dropped` 诊断。

无法让 system 消息失效的后端会让它一直有效，`x-vsr-warnings` 为 `messages[].clear_at` 报告一条 `approximated` 诊断。

Responses 客户端的 `defer_loading` 始终需要该选项。

### 前文发生变化的 thinking {#thinking-whose-prefix-changed}

如果系统提示、工具或更早的消息与某个 thinking 块写成时不同，Claude Opus 5.6、Sonnet 5.6 和 Fable 5.2 会拒绝这个块。客户端可以用 `thinking.block_binding.prefix_mismatch_behavior: drop_block` 和 beta 请求头 `thinking-binding-controls-2026-08-01` 请 Anthropic 省略这样的块，OpenCode 对这些模型就是这样做的。Router 会把两者都带给 Anthropic 自己的 API（`provider: anthropic`），以及在 `capabilities` 中列出 `thinking_block_binding` 的模型。网关可能会拒绝带有这个字段的请求，因此其他 Messages 后端收到的请求不带它，`x-vsr-warnings` 为 `thinking.block_binding` 报告一条 `dropped` 诊断。参见 Anthropic 关于[前缀检查](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks)的页面。

如果后端因此拒绝某个 thinking 块，Router 会去掉被拒绝的 thinking 和它之后的所有 thinking，把请求再向同一个模型发送一次，并在该会话之后的请求中省略同样的块。工具调用及其结果会保留。

- **会被报告。** `x-vsr-warnings` 中有 `thinking_left_out`，带上块的数量和发生变化的部分：`system`、`tools`、`messages` 或 `unknown`。在该会话之后的回答中，它带的是 `remembered`，而不是发生变化的部分。`llm_thinking_left_out_total` 统计这些拒绝。
- **不是回退。** 它不需要配置，也不占用回退的尝试次数。如果第二次发送失败，客户端会收到那次失败。
- **由客户端决定。** 发送 `prefix_mismatch_behavior: error` 的客户端会收到该拒绝。
- **在 Envoy 后面。** 拒绝会到达客户端，该会话的下一个请求发往后端时不带它原有的 thinking。

### 后端无法读取的加密推理 {#encrypted-reasoning-a-backend-cant-read}

GPT 的加密推理只能在写成它的地方读取。如果网关把一个模型分布在 OpenAI 和 Amazon Bedrock 上，或者客户端把别处的会话带过来，后端就可能收到它无法读取的加密推理。后端会返回 `400`，例如 `invalid_encrypted_content`，该会话之后的每个请求都会如此。

Router 会去掉加密推理，把这样的请求再向同一个模型发送一次，并在该对话之后的请求中省略同样的项。模型此后写出的推理会照常回到它那里。其余行为与[前文发生变化的 thinking](#thinking-whose-prefix-changed) 相同，`thinking_left_out` 中发生变化的部分为 `provider`。

### 条目 ID 与网关的部署 {#item-ids-and-a-gateways-deployments}

GPT 回复中的条目带有 ID，例如 `msg_…`、`rs_…` 和 `fc_…`，并随对话一起发回。网关后面有多个部署时，可能会把对话送到这些 ID 所来自的部署。那个部署变慢时，之后的每一步都会变慢；它不可用，或者没有会话接下来使用的 GPT 时，网关会对这个请求以及之后的每个请求返回 `503`，说明对话所绑定的部署不可用。

收到完整对话的后端不需要 ID：它按条目的内容读取条目，包括加密推理。因此在以下情况中，Router 不发送这些 ID，任何部署都可以回答：

- Chat 或 Messages 客户端，它们每次都发送完整的对话；
- 发送 `store: false` 的 Responses 客户端，例如 Codex。

**如果 Responses 客户端让提供方存储对话**（`store: true`，或不带 `store`），ID 会发给给出它的那个模型，其他模型收到同样的条目，只是不带 ID。Router 不认识的 ID（例如会话来自别处）会照常发送。如果网关因此拒绝请求，Router 会去掉所有 ID 再发送一次，在该会话之后的请求中省略同样的 ID，并记录日志 `item_ids_left_out`。

托管工具调用、生成的图像和未加密的推理始终保留各自的 ID，因为 API 要求提供。

### Auto 模式的分类器上下文 {#auto-modes-classifier-context}

处于 auto 模式的 Claude Code 会发送一个顶层 `safeguards` 数组，供 Anthropic 服务端分类器审查使用。Router 把它原样带给 Messages 后端。Chat 或 Responses 后端用不到它，因此 Router 会省略它，`x-vsr-warnings` 为 `safeguards` 报告一条 `dropped` 诊断。该数组包含 Claude Code 的工作目录、权限规则和 git 状态，因此在带有 `masking` 插件的决策上，它的字符串值会像结构化工具结果一样被脱敏，无法解码的数组会使请求被拒绝。

### Anthropic 服务端工具 {#anthropic-server-tools}

带有 `type` 的 Messages 工具（例如 `web_search_20250305`、`web_fetch_20250910` 或 `code_execution_20250825`）是由 Anthropic 定义的工具，其中的服务端工具在 Anthropic 一侧运行。Claude Code 的 WebSearch 会在单独的请求中发送 `web_search_20250305`。Router 没有这些工具的中性形式，因此它按原样携带每个带类型的工具，包括由客户端运行的工具（例如 `bash_20250124`），这些工具的调用以普通的 `tool_use` 块返回：

- **发往 Anthropic。** `provider` 为 `anthropic` 或 `anthropic-compatible` 的 Messages 后端会原样收到工具定义，以及客户端在之后轮次中发回的 `server_tool_use` 和 `*_tool_result` 块和文本上的引用。它的回复（非流式或流式）带着每个块和引用到达 Messages 客户端，Router 原样透传的回复会保留 Anthropic 的 `usage.server_tool_use` 计数。
- **发往其他任何后端。** Chat Completions 或 Responses 后端，或者使用其他提供方（例如 `vllm`）的 Messages 后端，都无法运行该工具。网页搜索是例外：能运行 OpenAI 网页搜索的 Responses 后端会以 OpenAI 的工具收到它（见[跨厂商的网页搜索](#web-search-across-vendors)）。声明了其他服务端工具的请求会在发送之前被拒绝，返回 HTTP 400 和错误码 `unsupported_server_tool`，例如 `Anthropic tool "web_fetch" (web_fetch_20250910) runs only on an Anthropic backend, and model "qwen-chat" is served by provider vllm over openai.chat.v1`。当决策有能运行该工具的模型时，选择和回退会跳过此类模型；没有这样的模型的决策返回该拒绝。Router Replay 把它记录为 `request_rejected`，带有客户端收到的状态。
- **其他后端上的历史。** 之后的轮次如果没有声明服务端工具，但携带了之前轮次留下的块，仍然可以发往任何后端。Router 会省略这些调用和结果（Anthropic 会加密其中的搜索结果），保留引用它们的文本但去掉引用，`x-vsr-warnings` 为 `content.server_tool` 报告一条 `dropped` 诊断。
- **脱敏。** 在带有 `masking` 插件的决策上，这些块和引用的字符串值会像结构化工具结果一样被脱敏。
- **成本。** Router 为 Anthropic 报告的 token 计价，其中包括一个轮次读取的搜索结果。它不为 Anthropic 按次收取的搜索费用（2026-11-17 时 Claude API 上每 1,000 次网页搜索 $10）或代码执行时间计价：`pricing` 没有按请求计的费率，因此两者都不会进入 Router Replay 中调用的成本或支出预算。

用于再次取用代码执行容器的请求字段 `container` 仍不受支持，因此每个请求都在一个新容器中开始。

### OpenAI 托管网页搜索 {#openai-hosted-web-search}

除非 Codex 的 `web_search` 设置为 `disabled`，它会在每个 Responses 调用中声明 OpenAI 的托管工具 `web_search`（较旧的客户端为 `web_search_preview`）。这个工具在 OpenAI 一侧运行：

- **发往能运行它的后端。** 即 `provider` 为 `openai` 的 Responses 后端，或其模型在 `capabilities` 中列出 `server_tools` 的 Responses 后端（OpenAI 模型前面的网关可以这样声明）。后端按客户端发送的原样收到该工具。它的 `web_search_call` 条目（含每次搜索的查询）按后端写出的原样到达客户端，无论缓冲还是流式：条目的 added 和 done 事件，以及 `response.web_search_call.in_progress`、`searching` 和 `completed` 进度，顺序与 OpenAI 相同。回答中的 `url_citation` 注释一并到达。客户端在后续轮次中发回的 `web_search_call` 条目也会到达这类后端，为 `previous_response_id` 保存的响应也会保留它们。
- **发往 Anthropic 提供方的 Messages 后端。** 后端以 Anthropic 的网页搜索收到该工具（见[跨厂商的网页搜索](#web-search-across-vendors)）。
- **发往其他后端。** 请求在发送前被拒绝，返回 HTTP 400 和错误码 `unsupported_tool`，并指出下面的设置。如果决策中有能运行该工具的后端，选择和回退会跳过不能运行它的后端。

在 `global.router.allow_lossy_translation` 中列出 `tools.web_search`，可以让客户端在两家的网页搜索都不能运行的后端上继续工作，例如走 Chat Completions 的 Gemini 模型。该设置同样适用于 Anthropic 的网页搜索：

- **决策的顺序不变。** 选择不会因为一个轮次只是携带的工具而跳过某个模型（Codex 的每次调用都携带网页搜索）：这个轮次是否搜索，由模型在回答过程中决定。决策选中的模型来回答，按它能运行的形式带上该工具，或者不带。
- **不带该工具。** 请求发往该后端时不带网页搜索工具，也不带之前轮次的搜索，因此模型不经搜索直接回答。请求的其他工具保持不变。
- **会报告。** `x-vsr-warnings` 会为 `tools.web_search` 报告一条 `dropped` 诊断。
- **搜索调用除外。** 为搜索而发的请求永远不会在不带搜索的情况下发送（见[搜索调用发往能运行它的模型](#a-search-call-goes-to-a-model-that-runs-it)）。

### 搜索调用发往能运行它的模型 {#a-search-call-goes-to-a-model-that-runs-it}

为托管工具而发的请求会发往其决策中能运行该工具的模型，按原样或以另一家的网页搜索运行，并且永远不会由不带该工具的模型回答，因为那样的回答是编造的。这类请求只带托管工具（例如 Claude Code 的 WebSearch 调用），或者其 `tool_choice` 强制使用某个托管工具：

- **能运行的优先。** 选择和回退只考虑决策中能运行该工具的候选模型，并保持决策中的顺序。
- **会报告。** `x-vsr-warnings` 会列出每个被跳过的候选模型，例如 `passed_over;model="gemma-4-31b";field="tools.web_search";reason="runs no web search (web_search_20250305), which claude-haiku-5-5 runs"`，Replay 记录在 `route_diagnostics.passed_over` 中列出它们。被跳过的候选模型不会被调用，因此不会计为其后端熔断器或会话故障转移的失败。
- **没有模型能运行时回答为不可用。** Router 不调用任何模型，而是以客户端自己的协议返回一个成功的响应，就像一次运行了但失败的搜索：对 Messages 客户端，是一个 `server_tool_use` 块和一个内容为 `web_search_tool_result_error`（`error_code` 为 `unavailable`）的 `web_search_tool_result`；对 Responses 客户端，是一个 `status` 为 `failed` 的 `web_search_call`；随后是一段说明网页搜索不可用的简短文本，非流式和流式都一样。`x-vsr-response-path` 为 `search_unavailable`，`x-vsr-warnings` 在 `search_unavailable` 成员中写明原因，并列出每个 `passed_over` 候选模型。Claude Code 2.1.341 会把这样的结果作为 `Web search error: unavailable` 告诉它的模型，然后继续。为其他服务端工具（例如 `web_fetch`）而发的请求仍会被拒绝，返回 HTTP 400。

### 跨厂商的网页搜索 {#web-search-across-vendors}

客户端的网页搜索发往能运行另一家网页搜索的后端时，会以那一家的工具送达，因此 Codex 和 Claude Code 在 GPT 和 Claude 模型上都能搜索。`x-vsr-warnings` 会为 `tools.web_search` 报告一条 `approximated` 诊断：

- **Codex 用 Claude。** `provider` 为 `anthropic` 或 `anthropic-compatible` 的 Messages 后端以 Anthropic 的 `web_search_20250305` 收到 OpenAI 的 `web_search`，保留 `filters.allowed_domains` 和 `user_location`。Anthropic 的工具没有 `search_context_size` 和 `external_web_access`，因此这两项会被省略。Claude 的 `server_tool_use` 和 `web_search_tool_result` 块以一个 `web_search_call` 条目到达客户端，其中带有查询，并把每个结果的 URL 列为 `sources`；非流式时一次到达，流式时带有 OpenAI 的每个事件。Claude 的引用变为 `url_citation` 注释，覆盖其引用的文本。
- **Claude Code 用 GPT。** 能运行 OpenAI 托管网页搜索的 Responses 后端以 OpenAI 的 `web_search` 收到 `web_search_20250305`，保留 `allowed_domains` 和 `user_location`，并被要求返回每次搜索的来源。OpenAI 的工具没有 `max_uses` 和 `blocked_domains`，因此这两项会被省略。每个 `web_search_call` 以一个带有查询的 `server_tool_use` 块和一个列出每个来源的 `web_search_tool_result` 到达客户端。非流式回复以引用该来源的引用为来源命名；流式回复在写出结果时还没有引用，因此以 URL 命名来源。回答的 `url_citation` 注释变为 `web_search_result_location` 引用，引述其覆盖的文本，`encrypted_index` 为空：只有 Anthropic 能为自己的结果编制索引。
- **历史。** 每家的后端只能接收自己的搜索：OpenAI 不认识另一家的调用，Anthropic 需要它自己加密的结果。因此之后的轮次只把后端自己运行的搜索发给它。客户端发回的经过转换的搜索不会到达任何后端，Messages 后端收到的之前轮次文本不带 URL 引用。`x-vsr-warnings` 会为每一项报告一条 `dropped` 诊断。

失败的搜索在另一家的形式中同样是失败的。Anthropic 的其他服务端工具（例如 `web_fetch`）在 OpenAI 一侧没有对应工具，在 Responses 后端上仍会被拒绝。

### 可选的采样控制 {#optional-sampling-controls}

`seed`、`top_k`、`frequency_penalty`、`presence_penalty`、`repetition_penalty`、`min_p` 和 `logit_bias` 只影响模型如何采样其回答。模型永远不会因为其中某一项而被跳过，因此当客户端发送 `seed` 时，固定到某个 Messages 模型的路由仍由该模型作答：

- **对该模型省略。** 发往其 API 无法携带某项控制的后端时（见上表），无论作为决策的选择还是回退候选，请求都不带该控制。
- **会被报告。** `x-vsr-warnings` 为每个被省略的字段报告一条 `dropped` 诊断，例如 `protocol;action=dropped;reason="Anthropic Messages has no seed control";field="seed"`。
- **其他模型不受影响。** API 能携带该控制的模型仍会收到它，客户端的请求也保留它。

停止序列、结构化输出、`n`、`cache_salt`、工具、图像等输入以及上下文窗口，仍然决定哪些模型能为请求提供服务。

### 后端拒绝的采样控制 {#sampling-controls-a-backend-rejects}

有些后端会拒绝其线路格式定义的某个采样控制或其他可选字段。例如，运行推测解码的 vLLM 后端会对任何携带 `min_p` 或 `logit_bias` 的请求返回 HTTP 400；Mistral 的 API 对其未定义的字段（例如 `user`）返回 HTTP 422。请在模型的 `unsupported_capabilities` 中列出这类字段：

```yaml
providers:
  models:
    - name: qwen3-mtp
      api_format: chat_completions
      unsupported_capabilities: [sampling_min_p, sampling_logit_bias]
      backend_refs:
        - name: mtp-pool
          endpoint: mtp-server:8000
          provider: vllm
```

- **对该模型省略。** 发给该模型的请求（无论作为决策的选择还是回退候选）到达时不含所列字段。
- **会被报告。** `x-vsr-warnings` 为每个被省略的字段报告一条 `dropped` 诊断，原因为 `the selected model does not support min_p`。
- **其他模型不受影响。** 同一决策的其他模型仍会收到这些字段。

该列表接受以下名称，其他任何名称都会在加载时失败。

| 名称 | 省略的字段 |
| --- | --- |
| `sampling_seed` | `seed` |
| `sampling_top_k` | `top_k` |
| `sampling_penalties` | `frequency_penalty`、`presence_penalty` |
| `repetition_penalty` | `repetition_penalty` |
| `sampling_min_p` | `min_p` |
| `sampling_logit_bias` | `logit_bias` |
| `end_user_id` | `user`；Messages 客户端的 `metadata.user_id` 以该字段到达 Chat 或 Responses 后端 |
| `participant_names` | Chat 消息的 `name` |
| `request_metadata` | `metadata` |
| `request_storage` | `store` |
| `prompt_cache_key` | `prompt_cache_key` |
| `prompt_cache_retention` | `prompt_cache_retention` |
| `cache_isolation` | `cache_salt` |
| `text_verbosity` | `verbosity` |
| `chat_template_kwargs` | `chat_template_kwargs` |
| `developer_role` | 无：developer 消息会[作为 system 消息发送](#developer-messages-a-backend-drops) |

- **`provider: mistral`** 会自行列出 Mistral 的 API 未定义的字段，并以 `max_tokens` 收到输出上限，以 `random_seed` 收到 `seed`。对于网关后面的 Mistral 模型，请在模型上列出这些字段。
- **多个后端。** 网关会把模型的请求分散到它的各个 `backend_refs`，因此只要其中任何一个拒绝某个字段，就应列出它。
- **整个决策。** 要为决策路由到的每个模型移除某个字段，请改为在决策的 [`request_params`](../tutorials/plugin/request-params) `blocked_params` 中列出它。

### 聊天模板拒绝的 system 消息 {#system-messages-a-chat-template-refuses}

一个请求可以携带多条 system 和 developer 消息。Chat Completions 客户端可能为每条指令单独发送一条 system 消息，Responses 请求有其 `instructions` 和 developer 条目，编码 agent 会在对话中插入 system 消息。许多开源模型的聊天模板只接受一条且只能在开头的 system 消息：Qwen3.5 及之后的模型会以 “System message must be at the beginning.” 拒绝请求，gpt-oss 会丢弃这些文本。Gemini 自己的端点接受多条，但只读取最后一条且不作任何提示，因此只要后面出现第二条 system 消息，agent 的 system 提示就会丢失。于是同一个请求能否通过，取决于决策选中的模型。

`system_messages` 指明模型的 Chat Completions 和 Responses 后端如何处理不在开头的 system 消息：

| 取值 | 后端 | Router 发送 | 已设置于 |
| --- | --- | --- | --- |
| `anywhere` | 在每条消息所在的位置遵循它 | 每条消息保持自己的角色和位置 | OpenAI、Azure OpenAI |
| `first` | 只读取一条 | 一条 system 消息，位于开头；之后的消息作为用户文本 | Gemini 自己的端点 |
| 未设置 | Router 不了解 | 由 `allow_lossy_translation` 中的 `messages[].role` 决定：列出时同 `first`，否则同 `anywhere` | 所有其他提供方 |

该值由目录中的提供方条目设置。对于其他后端，请在模型上设置，它也会取代提供方的值：

```yaml
providers:
  models:
    - name: qwen3.5-27b
      api_format: chat_completions
      system_messages: first
      backend_refs:
        - name: qwen-pool
          endpoint: qwen-server:8000
          provider: vllm
```

若要把所有未设置该值的后端都按 `first` 处理，请把 `messages[].role` 加入 `global.router.allow_lossy_translation`（参见[校验和失败行为](#validation-and-failure-behavior)）：

```yaml
global:
  router:
    allow_lossy_translation: ["messages[].role"]
```

如果使用该选项，请为每个后端能遵循之后 system 消息的模型设置 `anywhere`。作为用户文本，指令只有用户话语的分量。在工具循环中，它还会开始一个新的用户轮次，Qwen3.5 等模板随后会省略模型在此之前的推理内容。

只读取一条 system 消息的后端会收到：

- **一条 system 消息，位于开头。** Chat 后端把位于对话开头的 system 和 developer 消息作为一条 system 消息收到，它们的文本按顺序排列，中间以空行分隔：即 Chat 请求开头的 system 和 developer 消息，或者 Responses 请求的 `instructions` 以及开头的 developer 和 system 条目。`cache_control` 边界保留在设置它的文本末尾。只有一条开头 system 消息的请求原样到达后端。
- **之后的消息作为用户文本。** 对话中的 system 或 developer 消息会在同一位置以用户文本的形式到达 Chat 和 Responses 后端，无论由哪种客户端协议发送：它会并入紧邻其前的用户轮次，或者在助手轮次或工具结果之后成为单独的用户轮次。位于工具调用及其结果之间的消息会先移到结果之后。
- **会被报告。** `x-vsr-warnings` 为 `messages[].role` 报告一条 `approximated` 诊断。
- **其他后端上的开头指令不会合并。** Responses 后端保留每条开头指令的角色，Messages 后端在 `system` 中收到它们。`system_messages` 不适用于 Messages 后端：无论是否选择启用，它都把之后的指令作为对话中的 system 消息收到。

其他 Chat 和 Responses 后端按各自的角色和位置收到每条 system 和 developer 消息，但如上文所述移出工具调用区间的指令除外。

### 后端丢弃的 developer 消息 {#developer-messages-a-backend-drops}

OpenAI 把 `developer` 消息读作指令，与 `system` 消息一样。Chat Completions 客户端以 `developer` 角色发送指令，Responses 请求的 `instructions` 及其 `developer` 输入条目会以 developer 消息的形式到达 Chat 后端。vLLM 所遵循的 DeepSeek V4 编码则把 developer 消息当作单独的轮次：当模型进行思考且请求没有工具时，它会丢弃最后一条用户消息之前的所有 developer 消息，因此模型永远看不到这些指令。Mistral 的 API 不接受该角色，因此 `provider: mistral` 会自动设置 `developer_role`。对于其他模型，请在其 `unsupported_capabilities` 中列出它：

```yaml
providers:
  models:
    - name: deepseek-v4-flash
      api_format: chat_completions
      unsupported_capabilities: [developer_role]
      backend_refs:
        - name: deepseek-pool
          endpoint: deepseek-server:8000
          provider: vllm
```

- **对该模型以 system 发送。** 发给该模型的请求（无论作为决策的选择还是回退候选）中的每条 developer 指令和消息，都以 `system` 角色到达。
- **会被报告。** `x-vsr-warnings` 为 `messages[].role` 报告一条 `approximated` 诊断。
- **其他模型不受影响。** 同一决策的其他模型仍会收到 `developer` 角色。

只读取一条 system 消息的 Chat 后端会在该消息中收到开头的 developer 消息（[见上文](#system-messages-a-chat-template-refuses)），请求只报告那一条诊断。

### 用户和工具文本中的控制 token {#control-tokens-in-user-and-tool-text}

vLLM 等模型服务器会把聊天模板渲染成一个字符串，并在识别分词器附加 token 的情况下对其分词，因此拼写出这些 token 之一的文本会变成该 token。用户输入的、或在工具结果中返回的 `<think>` 和 `</think>`，会变成 Qwen3.5 模型的推理分隔符（其分词器甚至没有把它们标记为特殊 token），输入的 `<|im_end|>` 会结束用户的轮次。

Router 会让这类文本保持为文本。对于 Router 拥有其自身分词器的模型（`providers.models[].tokenizer`，或它用于计数的 Hugging Face 仓库：参见[根据上下文窗口检查提示词](model-configuration#check-prompts-against-the-context-window)），Router 会在请求发出之前，在用户和工具文本中每个附加 token 文本的第一个字符之后插入 U+2060 WORD JOINER，这是一个没有宽度的字符：

- **每个附加 token，每种协议。** 无论是否特殊，按模型服务器分词器的匹配方式处理，适用于 Chat、Responses 和 Messages 请求，适用于决策的模型和每个回退候选。
- **只处理用户和工具文本。** 转义的是用户消息和工具结果的文本。system 和 developer 指令、助手的轮次以及工具调用按客户端发送的原样发出。跨越同一消息中两个文本部分的 token 会在两部分相接处被断开。
- **其他内容不变。** 不含附加 token 文本的文本逐字节到达后端。重复转义文本的模型也可能重复该 word joiner。
- **没有自身分词器的模型**（未指定，或指定的分词器尚未加载）会原样收到文本。

### 来自 Anthropic 后端的签名推理 {#signed-reasoning-from-anthropic-backends}

当 Anthropic 后端附带推理签名时（其 thinking 响应默认带有签名），从该后端翻译出的推理内容会失败。同格式流量不受影响，包括读取 Anthropic 后端的 Messages 客户端。Chat Completions 或 Responses 客户端会收到类型化的 `unsupported_capability` 失败：

- **非流式请求**把该失败作为响应收到。
- **流式请求**在流的中途收到它，即在响应头和之前的增量之后，因为签名只随推理增量一起到达编码器。

在 `global.router.allow_lossy_translation` 中列出 `reasoning.signature` 可以让这些响应通过：Router 丢弃签名，保留推理文本，并把这一损失报告为 `approximated`。`redacted_thinking` 块没有文本，会被省略。两者都不会在之后的轮次中带回，因此只应在不需要它们的后端（例如 vLLM）上使用，或者在[由客户端携带](#reasoning-that-the-client-carries)时使用。

Messages 客户端会在之后的每个轮次中把该 thinking（包括签名）发回。当由 `anthropic` 后端作答的会话转到 Chat Completions 或 Responses 后端时，请求会在路由之前以 `unsupported_capability` 失败，消息中指出第一个签名块：

```text
messages[1].content[0].signature: the selected model cannot accept signed thinking; an operator can accept this loss by listing reasoning.signature in global.router.allow_lossy_translation or, for an entrypoint that sets its own list, in that entrypoint's allow_lossy_translation
```

同一设置可以让这些请求通过：

- **保留文本。** 此类后端收到每个 thinking 块的文本，但不含其签名；[拒绝历史中推理内容](#reasoning-in-the-history-of-a-chat-backend)的后端除外。`redacted_thinking` 块会被省略。
- **会被报告。** `x-vsr-warnings` 为 `reasoning.signature` 报告一条 `approximated` 诊断。
- **Anthropic 后端不受影响。** `anthropic` 后端（无论作为决策的选择还是回退候选）仍会收到签名。
- **Looper 决策连文本一起丢弃。** Fusion 或 ReMoM 等 Looper 决策发给其模型的对话不含 thinking 块。它为 `reasoning.signature` 报告一条 `dropped` 诊断。

签名为空的 thinking 块（`"signature": ""`）不携带签名，因此无需该设置即可到达每种后端。

### 由客户端携带的推理 {#reasoning-that-the-client-carries}

模型希望在同一轮进行期间拿回自己的推理。没有它，模型在工具循环的每一步都要从头想起。OpenAI 以加密形式给出推理，Anthropic 则附上签名，两者都只有自己的 API 有放置它的位置；Codex 只发回加密的推理。因此以下会话拿不到它：GPT 上的 Claude Code、GPT 或 Claude 上的 OpenCode、Claude 或开放模型上的 Codex。在模型上设置 `sealed_reasoning` 后，由客户端携带它：

```yaml
providers:
  models:
    - name: gpt-6.2-sol
      api_format: responses
      sealed_reasoning: [messages, chat]
      backend_refs:
        - provider: openai
    - name: claude-sonnet-5-6
      api_format: messages
      sealed_reasoning: [chat, responses]
      backend_refs:
        - provider: anthropic
    - name: deepseek-v4-pro
      api_format: openai
      sealed_reasoning: [responses]
      backend_refs:
        - provider: deepseek
```

| 值 | 客户端 | 携带位置 | 适用模型 |
| --- | --- | --- | --- |
| `messages` | Claude Code，以及其他请求 thinking 的客户端 | thinking 块的签名 | GPT |
| `chat` | OpenCode 2、Pi，以及其他会按 OpenRouter 的要求发回 `reasoning_details` 的客户端 | `reasoning_details` 中格式为 `vsr1` 的一项 | GPT 或 Claude |
| `responses` | Codex，以及其他请求 `reasoning.encrypted_content` 的客户端 | 推理项的 `encrypted_content` | Claude 或开放模型 |

- **如何携带：** 客户端原样发回这个字段。在下一个请求中，模型会在原来的位置重新得到自己的推理，例如在它所引出的调用之前。Router 自身不保留任何内容。
- **适用对象：** GPT 必须接受加密推理：OpenAI 自己的端点接受，网关后面则是列出 [`reasoning_continuity`](#codex-cli) 的模型。每个 Chat 客户端都会收到这一项，不认识该字段的客户端会忽略它。
- **会话转到其他模型时，** 推理的文字照旧一起发送，封装的部分不会发送，任何提供方都不会收到它。会话回到原来的模型时，它会再次读到这些推理。
- **代价：** 客户端每次请求都会带上它。对 GPT，较长推理的每个 token 约 18 字节；对 Claude 约 3 字节；对开放模型则是推理的文字本身。一个回答中超出 1 MB 的部分不会被封装；对 Messages 客户端，超过 64 KB 的项也不会。
- **设置了 `responses` 的 Codex 会话无法转到 OpenAI 自身继续。** OpenAI 会拒绝不属于自己的加密内容，而 Codex 不会去掉它。没有这项设置时，只用过 Claude 或开放模型的会话可以转过去。
- **启用之前，** 请先更新共用这些会话的每个 Router。旧版本会把封装的内容当作提供方自己的，并可能把它发给提供方。

提供方可能失去读取它的密钥，例如网关更换了账号。此时会话会[去掉旧的推理](#encrypted-reasoning-a-backend-cant-read)继续进行。

### Chat 后端历史中的推理内容 {#reasoning-in-the-history-of-a-chat-backend}

客户端会把模型之前的推理内容随对话一起发回，Chat Completions 后端以 `reasoning_content` 收到它。OpenAI 的 API 没有定义该字段，因此每个提供方都有自己的规则，会话转到另一个模型时就会遇到另一条规则。`reasoning_history` 指明是哪一条：

| 取值 | 后端 | Router 发送 | 已设置于 |
| --- | --- | --- | --- |
| `accepted` | 有推理内容时接受它 | 客户端发来的推理内容 | 下面未列出的所有提供方，例如 vLLM 和 SGLang |
| `refused` | 对其返回 `400` | 不含推理内容的回复 | OpenAI、Azure OpenAI、Groq、Cerebras |
| `required` | 模型思考时，对缺少推理内容的回复返回 `400` | 推理内容；没有推理内容的回复则发送一个空格 | DeepSeek、Moonshot、Reflection |

该值由目录中的提供方条目设置。对于你自己的提供方或网关，请在模型上设置。模型上的值也会取代提供方的值：

```yaml
providers:
  models:
    - name: deepseek-v4-pro
      api_format: chat_completions
      reasoning_history: required
      backend_refs:
        - name: gateway
          endpoint: https://gateway.example.com/v1
          provider: openai-compatible
```

- **去掉的推理内容会被报告。** `x-vsr-warnings` 为 `reasoning` 报告一条 `dropped` 诊断。除此之外没有其他内容的回复也会一并去掉。
- **为什么是空格。** 当回复来自另一个模型，或客户端不把推理内容发回时（Codex 就不发回），回复会缺少推理内容。DeepSeek V4 Pro 和 Reflection 的 Beam 像拒绝缺失的字段一样拒绝空字符串，但接受空格。
- **带签名的 thinking** 仍需先开启[上文](#signed-reasoning-from-anthropic-backends)的选项，才能到达这两类后端。

### 存储的补全 {#stored-completions}

Chat Completions 客户端用 `store: true` 要求提供方保存补全。Messages 后端不保存补全：

- **`store: false`** 所要求的，此类后端本来就是这样做的，因此请求到达时不含该成员。
- **`store: true`** 会以 `unsupported_capability`（`request_storage`）失败，因为后端无法保存补全。

在 `global.router.allow_lossy_translation` 中列出 `store` 时，此类请求会不带 `store` 发送，并在 `x-vsr-warnings` 中为 `store` 报告一条 `dropped` 诊断。Chat Completions 和 Responses 后端仍按客户端发送的原样收到 `store`。

### 思考预算 {#thinking-budgets}

客户端可以用 token 数说明模型最多思考多少：Messages 的 `thinking: {type: enabled, budget_tokens: 8192}`，或 Chat 的 `reasoning_budget_tokens`。接受数字的模型很少，每个模型按自己的方式得到它：

| 模型 | 得到什么 |
| --- | --- |
| vLLM 服务器上的 Chat 模型 | vLLM 的 `thinking_token_budget`。公开的 Chat 端点只接受客户端发送中性字段。 |
| 推理家族含有 `enabled` 模式，或没有家族的 Messages 模型 | 客户端发送的 `thinking.budget_tokens` 原样 |
| 从 `reasoning_efforts` 或推理家族得知接受 effort 的其他模型 | 它接受的最近一级 effort，在 Claude 上配合 `thinking.type: adaptive`。`x-vsr-warnings` 把预算报告为 `approximated`。 |
| 两者都不得而知的模型 | 请求以 `lossy_translation` 被拒绝。在 `global.router.allow_lossy_translation` 中列出 `reasoning_budget_tokens` 时，模型按默认方式思考，预算报告为 `dropped`。 |

智能体的这个数字来自用户选择的级别。Router 按 Pi、OpenClaw 和 OpenCode 使用的数字还原级别：1024 个 token 为 `minimal`，2048 为 `low`，8192 为 `medium`，16384 为 `high`，32768 为 `max`。与预算同时设置的 effort 保持不变；在 [`reasoning_effort_policy: always`](model-reasoning#replace-or-keep-a-clients-effort) 下，决策的推理设置会取代两者。

### 客户端能看到的推理 {#what-a-client-sees-of-the-reasoning}

除非请求要求摘要，Claude 和 GPT 模型不会返回任何推理内容。每种 API 都有自己的说法，Router 会把客户端的意愿换成后端 API 的说法：

| 客户端 | 它的意愿 |
| --- | --- |
| Messages | `thinking.display: summarized`，或 Claude Code 发送的 `updates` |
| Responses | `reasoning.summary: auto`、`concise` 或 `detailed`；Codex 和 GitHub Copilot CLI 发送 `auto` |
| Chat Completions | `reasoning_display: summarized`，这是 Router 自己的字段 |

| 后端 | Router 发送的内容 | 返回的内容 |
| --- | --- | --- |
| Responses | `reasoning.summary: auto`，或 Responses 客户端自己的值 | 摘要 |
| Messages | `thinking.display: summarized`，或 Messages 客户端自己的值 | 摘要 |
| Chat Completions | 无，因为该 API 无法请求 | 模型自行返回的内容 |

Messages 客户端以 thinking 读取它，Chat 客户端以 `reasoning_content` 读取。Responses 客户端在推理条目的 `summary` 中读到摘要，Codex 会显示它；其他推理则在 `content` 中，Codex 会隐藏它。

- **向哪些模型请求。** 有推理家族、并且在这次请求中进行推理的模型；决策或客户端关闭推理时不请求。对 Messages API 上的模型，只有其家族具有 `adaptive` 模式时才请求。默认就会思考的 Claude 模型此时会随 display 收到 `thinking.type: adaptive`；只在被要求时才思考的模型不会因此被要求思考。
- **这是一项偏好。** 不会因为它而跳过任何模型；每个回退候选都按自己 API 的说法收到请求，影子模型不会收到。后端无需请求时没有警告。设为 `omitted` 或没有提出意愿时，什么也不请求。
- **拒绝它的后端。** OpenAI 不向未经验证的组织提供摘要，并返回 400。这样的后端会再收到一次不带该意愿的相同请求，此后不再向它请求。`x-vsr-warnings` 把该意愿报告为 `dropped`，日志记为 `reasoning_summary_refused`。在 Envoy 之后，那第一个请求会失败。

### Responses 状态、自定义工具和详略程度 {#responses-state-custom-tools-and-verbosity}

- **存储的状态。** Responses 客户端仍然可以在 Chat Completions 或 Messages 后端上使用 `previous_response_id`。Router 会取回并展开保留的历史，移除 Router 自己负责的对象控制，然后以所选后端格式编码无状态请求。存储输入开头的 developer 和 system 条目作为指令返回，位于当前请求顶层的 `instructions` 之后。当前输入跟在存储的轮次之后，因此其 developer 和 system 条目保留在那里原来的位置，无论在开头还是之后。之前请求的顶层 `instructions` 不会被带过来。
- **存储 Response 的访问。** 续接必须使用创建 Response 时的同一入口别名，`store: false` 的请求也遵守此规则。共享 recipe 或密钥的两个别名各自拥有独立的历史。直接向模型发起的请求可以通过同一个模型名续接。客户端要求跳过处理时，Router 也会检查历史归属。读取 Response、列出输入项和删除操作都按创建别名的当前策略鉴权。移除别名后，原有记录仍按 TTL 到期，访问会返回 `401`。如果在记录过期前重新声明该别名，则可按新策略访问。严格路由模式不影响对象访问。历史缺失或过期返回 `404`，存储不可用返回服务端错误。
- **存储的 Response 与已认证用户。** 由带有已认证用户的请求（可信的用户 ID 请求头，即 `global.services.authz.identity.user_id_header`，默认为 `x-authz-user-id`）存储的 Response 归该用户所有。只有同一用户可以用 `previous_response_id` 续接它、读取它、列出其输入项或删除它，续接链中的每条记录都会检查。其他用户以及没有已认证用户的请求得到的是未知 ID 的答复（`previous_response_not_found`，对象路径上为 `404`），因此 Response ID 不会透露其他用户的任何 Response。记录中保存的是用户的摘要，而不是用户 ID。用户只从可信请求头读取，从不读取请求体；独立部署的监听器只有设置了 `listeners[].identity.trust_headers` 才会保留该请求头。没有已认证用户时存储的 Response，或由旧版 Router 存储的 Response，按上述入口规则处理。
- **升级与回滚。** Router 将创建来源保存在现有 JSON 记录中。旧版本写入的记录没有来源，仅在所有入口均公开时可访问。回滚到旧版本会恢复旧的访问行为，旧程序重写记录时还可能丢弃来源字段。公开配置将在后续步骤开放 `entrypoints[].client_auth`。
- **Conversations。** Router 不保存 Conversations 对象，因此它既不能加载会话的条目，也不能把响应加入其中。指定了 `conversation`（无论是 ID 还是对象）的请求会在到达后端之前以 `400` `unsupported_conversation` 和 `param: "conversation"` 失败；`conversation: null` 表示未指定。请改用 `previous_response_id` 延续存储的响应。
- **自定义工具。** Responses 自定义工具使用 `type: custom`，带有扁平化的 `format` 对象。它们的 `custom_tool_call` 和 `custom_tool_call_output` 条目在 Chat 或 Responses 后端上保留自由格式的输入、工具结果和调用 ID，无论非流式还是流式。Messages 后端以 `unsupported_capability` 拒绝它们。
- **详略程度。** Responses 的 `text.verbosity` 映射为 Chat 的 `verbosity` 字段。Messages 没有对应字段，因此 Router 会丢弃这一提示，并在 `x-vsr-warnings` 中报告 `text.verbosity`。
- **响应对象。** 响应对象（非流式，以及每个流式 `response.*` 事件中的）按客户端发送的原样重复请求的 `instructions`、`tools`、`tool_choice`、`parallel_tool_calls`、`max_output_tokens`、`temperature`、`top_p`、`text`、`reasoning`、`metadata`、`truncation`、`user` 和 `prompt_cache_key`，无论路由为后端做了什么改动。请求省略或设为 `null` 的成员保持其默认值。`created_at` 是后端的创建时间；后端没有报告时（Messages 后端就不报告）为 Router 的时间。当输出上限结束回答时，其消息条目为 `incomplete`，体现在 `response.output_item.done` 和终止响应中。
- **流式条目。** 流在下一个输出条目开始之前关闭当前条目，与 OpenAI 的流相同：条目的 `response.output_text.done` 或 `response.reasoning_text.done`、它的 `response.content_part.done` 和 `response.output_item.done` 都出现在下一个 `response.output_item.added` 之前，`response.completed` 或 `response.incomplete` 包含每个条目。Chat Completions 后端只在其流结束时才结束各个输出，因此当后端转向另一个条目时，Router 会关闭当前条目：从推理转到回答、从回答转到函数调用、从一个调用转到下一个。参数尚未构成 JSON 对象的函数调用会保持打开，直到构成为止，因此交错输出多个调用的后端仍能以流式发送它们；回到已关闭条目的内容（例如在其后的推理之后出现的回答文本）会进入同类的新条目。Responses 和 Messages 后端自己结束每个条目，并保持其顺序。
- **推理文本。** 推理文本是其推理条目的一个内容部分：无论后端是什么格式，带有 `reasoning_text` 部分的 `response.content_part.added` 和 `response.content_part.done` 都包围着它的 `response.reasoning_text.delta` 和 `response.reasoning_text.done` 事件。推理摘要（包括 Claude 模型的）有自己的 `response.reasoning_summary_part.added` 和 `response.reasoning_summary_part.done` 事件。

### 结构化输出与工具 {#structured-output-with-tools}

vLLM 等模型服务器会把输出格式（Chat 的 `response_format`、Responses 的 `text.format`、Messages 的 `output_config.format`）应用于整个补全。于是，同时拿到可调用工具和 JSON Schema 的模型无法调用工具，只会按 schema 回答编造的 JSON。对于这样的轮次，Router 保持 OpenAI 的契约：模型可以调用工具，只有不含工具调用的最终回答才需要符合 schema。

这适用于带有 `json_schema` 或 `json_object` 输出、至少一个工具，且 `tool_choice` 不是 `none` 的请求：

- **第一次调用不带格式。** 后端收到该轮次，其工具和 `tool_choice` 按客户端发送的原样，但不带输出格式。
- **工具调用就是回答。** 调用了工具的回答按后端给出的原样到达客户端。拒绝回答或没有自行结束的回答（在输出上限处被截断、被过滤或失败）也是如此。
- **再次请求最终回答。** 对于不含工具调用的回答，Router 会向同一个后端发出第二次调用，使用相同的请求、`tool_choice: none` 和输出格式，并返回该调用的回答。Chat Completions 后端收到的这次调用不带工具，与任何 `tool_choice: none` 请求一样；Messages 和 Responses 后端保留工具。第一次回答的文本和推理会被丢弃。
- **用量计入两次调用。** 回答的用量、`x-vsr-cost`、支出、限流器的 token 计数和 Router Replay 记录都把两次调用相加。回放记录还带有一个 `structured_output` 结果，包含每次调用的输出 token。
- **流会等待回答。** 流式请求会被保持，直到第一次调用结束。随后，工具调用以后端发送的流到达，最终回答则作为第二次调用的回答一次性到达。这样的轮次不会增量流式输出。
- **失败。** 第二次调用失败时，客户端收到后端的错误及其状态；没有后端作答时收到 `503`（超时为 `504`）。流式请求把它作为流的错误事件收到。不会改为发送第一次回答，因为它不符合格式。
- **超时。** 第二次调用受决策和模型的 `reliability` 所设置的 `total_timeout` 或 `per_try_timeout` 中最短者限制，否则为 300 秒，并且始终受请求自身截止时间的限制。在 Envoy 之后，ext_proc 的 `message_timeout` 也会限制它。

每种后端格式都会采用这两次调用，包括已经允许在输出格式旁调用工具的 API，但 OpenAI 自己的 Responses API（`api.openai.com`、`chatgpt.com` 和 Azure OpenAI）除外。该 API 只要求最终回答符合格式，并且其 ChatGPT 登录方式会拒绝非流式的调用，因此它在一次调用中收到工具和格式。即使第一次调用不带格式，`x-vsr-warnings` 仍会报告该格式发往后端时损失的内容，例如发往 Messages 时的 `output_format.name`。后端无法携带的格式会在任何调用之前被拒绝，与没有工具时相同。

以下请求保持带格式的一次调用：`tool_choice: none`、没有工具、多个候选（`n` 大于 1）、回退候选、Looper 决策，以及传输由外部网关负责的仅元数据模型。

## 配置后端格式 {#configure-a-backend-format}

客户端可以使用任何受支持的面向客户端的端点；`api_format` 控制所选后端收到的内容：

```yaml
providers:
  models:
    - name: hosted/claude
      provider_model_id: claude-model-id
      api_format: anthropic
      backend_refs:
        - name: anthropic-primary
          endpoint: https://api.anthropic.com
          provider: anthropic
          auth: {api_key_env: ANTHROPIC_API_KEY}
          headers:
            anthropic-version: "2023-06-01"
          weight: 100
```

`api_format` 只选择后端编解码器；它并不意味着 Anthropic、OpenAI 或其他任何运行时提供方。由谁提供传输和凭据取决于部署：

| 部署 | 传输和凭据 |
| --- | --- |
| Router 自有的监听器 | 每个物理模型都必须声明 `backend_refs[].provider`。 |
| 仅元数据，`listeners: []` | 交给外部网关。 |
| 本地 `vllm-sr serve` | 由其独立前端或生成的 Envoy 配置负责，因此不接受没有后端的物理模型。这种拓扑请使用外部网关部署配置。 |

检查新后端：

1. 直接测试后端，使用其原生路径和一个最小请求。
2. 通过 Router 发送同样的请求，使用你的 agent harness 或其他客户端所需的客户端 API。

健康检查成功并不能验证请求 schema、流式、工具或错误翻译。

## 校验和失败行为 {#validation-and-failure-behavior}

- 即使客户端和后端格式相同，公开请求也会被解码为中性契约。未知或不受支持的请求字段会以 `400` `invalid_request_error` 失败关闭，并像 OpenAI 一样指出该字段：

  | 请求 | 错误码 | 消息 |
  | --- | --- | --- |
  | API 未定义的成员 | `unknown_parameter`，`param` 为该成员的路径 | `Unrecognized request argument supplied: new_field`；位于消息内时为 `messages[].new_field` |
  | 合法 JSON，但值的类型错误 | `invalid_type`，`param` 为该成员的路径 | `Invalid type for 'max_tokens': expected an integer, but got a decimal number instead.` |
  | 不是 JSON 的请求体 | `invalid_json` | `request JSON is invalid` |
  | Router 认识但无法携带的成员 | `unsupported_<field>` | 指出该字段 |

  Anthropic Messages 客户端在 Anthropic 的 `invalid_request_error` 中收到同样的消息，该错误没有错误码字段。
- 历史中含有之后没有任何工具结果作答的工具调用的请求，会以 `400` `unanswered_tool_call` 失败，不会到达任何后端，否则后端可能会代替工具作答。消息与客户端 API 对这种历史给出的消息相同，并指出该调用：

  | 客户端 API | `param` | 消息 |
  | --- | --- | --- |
  | Chat Completions | `messages` | `An assistant message with 'tool_calls' must be followed by tool messages responding to each 'tool_call_id'. The following tool_call_ids did not have response messages: call_1` |
  | Responses | `input` | `No tool output found for function call call_1.`，自定义工具则为 `custom tool call` |
  | Anthropic Messages | 无 | ``messages.1: `tool_use` ids were found without `tool_result` blocks immediately after: toolu_1. Each `tool_use` block must have a corresponding `tool_result` block in the next message.`` |

  历史中之后任意位置的结果都可以作答一个调用；中断或拒绝某个调用的客户端会以说明这一点的结果作答它。带有 `previous_response_id` 的 Responses 请求按存储的历史判断：存储的响应以之结尾的函数调用，由请求 `input` 中的 `function_call_output` 作答。
- 后端的 `4xx` 错误以客户端的错误格式到达客户端，使用 Router 的错误码和客户端发送的字段名；参见[请求预算错误](../api/router#request-budget-errors)。
- Chat 请求接受、但不转发客户端库添加到其重放的助手消息中的字段：LiteLLM 的 `provider_specific_fields`（保存其消息类型缺少的回复字段），以及 openai SDK 自己的解析结果 `parsed` 和 `tool_calls[].function.parsed_arguments`。与其他 Responses 输入条目一样，推理条目可以带有 `status`，openai SDK 的流辅助函数会设置它。
- `parameters` 为 `null` 的函数工具（类型化的 OpenAI 客户端对不接受参数的工具会这样发送），在 Responses 的 `tools[]` 和 Chat 的 `tools[].function` 中都按没有 `parameters` 的工具读取：每种后端都会收到 schema `{"type":"object"}` 代替 `null`。
- 后端回复会被解码为同一契约。其 `api_format` 未定义的回复字段不会使回复失败；参见 [Router 不建模的响应字段](#response-fields-the-router-does-not-model)。
- 跨协议请求保留共同的语义。无法表示的目标特定功能会返回类型化的协议错误。对于操作者可以接受的损失（例如 `tool_result.is_error`），`lossy_translation` 错误会指出可以接受它的 `global.router.allow_lossy_translation` 设置和入口自己的 `allow_lossy_translation`；`unsupported_tools_defer_loading` 错误和请求中签名 thinking 的 `unsupported_capability` 错误也是如此。文件、响应中的签名推理和存储补全的 `unsupported_capability` 错误不会指出设置；上文各自的章节给出了该设置。
- Anthropic 的 `tool_result.is_error: true` 在 OpenAI Chat 或 Responses 请求中没有对应字段。默认情况下，Router 以 `lossy_translation` 拒绝这种翻译，而值为 false 或缺失的标志仍受支持，Anthropic 后端会保留该标志。Claude Code 等编码 agent 会以这种方式标记每个失败的工具调用，并且不会重试被拒绝的请求，因此在 OpenAI 格式后端上的运行会在第一个失败的命令处结束。要为它们提供服务，请在 `global.router.allow_lossy_translation` 中列出该字段：

  ```yaml
  global:
    router:
      allow_lossy_translation: [tool_result.is_error]
  ```

  这样 Router 会省略该标志，保持工具结果内容不变，并在 `x-vsr-warnings` 和 `llm_translation_lossy_total` 中把这一损失报告为 `approximated`，字段为 `tool_result.is_error`。该列表还接受上文所述的 `messages[].role`（聊天模板拒绝的 system 和 developer 消息）、`content.file`（模型无法读取的文件）和 `tools.defer_loading`（延迟工具加载），以及 `reasoning.signature`（响应中或 Messages 请求历史中的签名 thinking，见上文的签名推理）、`store`（见上文的存储补全）、`reasoning_budget_tokens`（见上文的思考预算）和 `tools.web_search`（OpenAI 的托管网页搜索工具，见上文的 OpenAI 托管网页搜索）。其他每种有损翻译仍会失败关闭。入口自己的 `allow_lossy_translation` 会为指定它的请求替换全局列表，`[]` 表示不接受任何损失；参见[一个网关同时服务 Claude Code 和 Codex](agent-harness)。
- 响应保持客户端协议的 JSON 或 SSE 结构。提供方的传输错误和不完整的流与成功的模型响应分开翻译。不是可读错误的提供方错误体（例如空响应体）会带着提供方的 HTTP 状态码到达客户端，消息写明该状态码以及收到的内容；错误体的文本不会被转发，因为提供方可能在其中回显提示词，开启响应捕获时 Router Replay 会保留它。
- 对于 Anthropic 兼容的提供方，缺失的可空 `stop_sequence` 会按 null 读取。这适用于非流式 Messages、`message_start.message` 和 `message_delta.delta`。`stop_sequence` 停止原因仍然要求非空的匹配序列，终止增量仍然要求 `stop_reason`。
- 当 OpenAI 兼容的 Chat 提供方在 `choices[].stop_reason` 中给出匹配到的停止字符串时（vLLM 就是这样），Anthropic Messages 客户端会收到带有该序列的 `stop_sequence` 停止原因。Chat 和 Responses 客户端不受影响。
- vLLM 的服务元数据无论取什么值都不会使回复失败：回复或流块顶层的 `prompt_logprobs`、`prompt_token_ids`、`prompt_text`、`prompt_routed_experts`、`kv_transfer_params`、`ec_transfer_params` 和 `metrics`，以及其 choices 中的 `token_ids`、`routed_experts` 和 `weight_versions`。任何客户端都收不到它们，也收不到服务器的 `system_fingerprint`（它包含 vLLM 的版本、提交和并行布局）；Router 没有自己的稳定指纹可以代替发送，`x-vsr-config-version` 指出提供服务的配置。Chat 后端的 Chat 客户端按后端发送的原样收到回复的其余部分，无论非流式还是流式。在 vLLM-Omni 的流中，`modality` 不是 `text` 的块会以 `unsupported_upstream_audio`（或 `unsupported_upstream_modality`）失败，因为其 `delta.content` 携带的是编码后的媒体，而不是回答文本。
- `tool_choice` 为 `none` 的请求到达 Chat Completions 后端时不带其 `tools`、`tool_choice` 和 `parallel_tool_calls`，`x-vsr-warnings` 把 `tools` 报告为 `dropped`。vLLM 等模型服务器无论如何选择都会把声明的工具渲染进提示词，因此模型可能开始一个随后被服务器丢弃的调用，只留下调用之前的那句话。Messages 后端会收到工具（当历史中含有 `tool_use` 块时它们需要这些工具），Responses 后端收到工具并带有 `tool_choice: "none"`，Responses API 会强制执行它。
- Chat 提供方会以 `finish_reason: "stop"` 结束强制指定名称的工具调用。对于以这种方式结束且带有 `tool_use` 块的轮次，Anthropic Messages 客户端会收到 `stop_reason: "tool_use"`。在输出上限、停止序列或拒绝处结束的轮次保留各自的原因。
- 当输出上限在工具调用内部截断非流式回复时，客户端收到带有上限停止原因的回复：Chat 为 `finish_reason: "length"`，Responses 为原因 `max_output_tokens` 的不完整响应，Anthropic Messages 为 `stop_reason: "max_tokens"`。Chat 和 Responses 客户端按后端发送的原样收到调用的参数。由于 `tool_use.input` 必须是对象，Messages 客户端收到模型在截断前完成的成员，Router 为 `content.tool_use.input` 报告一条 `approximated` 诊断。只有回复的最后一个调用可以被截断。不以 JSON 对象开头的参数，或者之后还有更多输出的被截断调用，仍会使回复失败。
- 后端可能把被输出上限截断的调用报告为因其工具调用而停止：只要 vLLM 的工具解析器找到了调用，其非流式 Chat 回复就会给出 `finish_reason: "tool_calls"`，有些解析器还会把被截断的参数闭合为 `{}`。当因工具调用而停止的回复计入的输出 token 至少达到后端收到的上限（经决策的 `request_params` 处理后的请求 `max_tokens`、`max_completion_tokens` 或 `max_output_tokens`）时，Router 把它读作在该上限处停止：每个客户端都收到上限停止原因和上文所述的调用，回复的 `x-vsr-warnings` 为 `response.stop_reason` 报告一条 `approximated` 诊断。在达到这么多 token 之后以 `tool_calls` 结束的流（有些 vLLM 工具解析器会这样结束流）以同样的方式结束；Chat 后端的 Chat 客户端按后端发送的原样收到该流，只有那个 `finish_reason` 被改为 `length`。没有用量、低于上限，或者有多个选项（其用量把它们全部计入）时，保留后端的停止原因。
- Chat 或 Responses 客户端可以在下一个请求的历史中把这样被截断的调用发回，agent 会保留它。参数在其 JSON 对象闭合之前就停止的函数调用，如果是其助手轮次的最后一个调用，则会被接受：即助手消息 `tool_calls` 中的最后一个，或者位于工具结果、用户消息或输入结尾之前的最后一个 `function_call` 条目。每种后端都会收到模型在截断前完成的成员，与上文的 Messages 客户端相同，`x-vsr-warnings` 为 `tool_call.arguments` 报告一条 `approximated` 诊断。其轮次中之后还有其他调用或文本的被截断调用，以及不以 JSON 对象开头或在截断前就破坏了 JSON 的参数，仍会以 `invalid_tool_call` 失败。Messages 客户端的历史以对象形式携带 `tool_use.input`，因此其中永远不会有被截断的调用。
- Chat 流块可以携带多个 `index` 相同的 `tool_calls` 条目，vLLM 的工具解析器刷新调用的剩余部分时，其最后一个块就是这样。它们按顺序延续同一个调用，与 OpenAI 的 SDK 拼接它们的方式相同。索引相同但指向不同调用的条目会以 `duplicate_stream_tool_index` 失败。
- 当请求设置了 `stream_options.include_usage` 时，Chat Completions 流在其最终用量块之前的每个块上都带有 `"usage": null`，与 OpenAI 相同，无论后端是什么格式。最终块携带合计值和 `choices: []`。Chat 后端的块保留其他字节。没有 `include_usage` 时，任何块都不带 `usage`。
- Chat 流在 `finish_reason` 之后正常结束而没有 `data: [DONE]` 时，流视为完成，Bedrock Mantle 等部分 OpenAI 兼容提供商就会这样结束流。Responses 和 Anthropic Messages 客户端得到通常的完成事件，后端发送了用量块时也带有用量。Chat 后端的 Chat 客户端收到后端的块，设置 `include_usage` 时每个块按上文带有 `"usage": null`。后端两者都没有发送时，客户端收不到 `[DONE]`，也收不到用量块。在 `finish_reason` 之前结束的流仍以 `stream_incomplete` 失败。在帧中间结束或出现传输错误的流同样仍然失败。
- 后端中途断开的流式回答，在已到达的内容之后以客户端自身协议的错误事件结束：Messages 的 `event: error`、Responses 的 `error`，或带有 `error` 的 Chat 块。后端关闭连接、在协议的结束事件之前结束响应体，或在模型的 `idle_timeout` 内没有发送任何内容时都是如此。没有任何事件会表示回答是完整的。参数被截断的工具调用保持未完成，因为没有人知道模型还没写出什么；只有后端自己报告输出达到上限时，Router 才会补全它。在 Envoy 之后，连接关闭或超时则会重置客户端的流。中途断开的非流式回答得到 `502`，超时则得到 `504`。
- Anthropic 的 `model_context_window_exceeded` 停止以 `finish_reason: "length"` 到达 Chat 客户端，以原因 `max_output_tokens` 的不完整响应到达 Responses 客户端，与 vLLM 报告输出达到 `max_model_len` 的方式相同。Router 为 `response.stop_reason` 报告一条 `approximated` 诊断。对这些客户端，`pause_turn` 停止仍然失败。
- 当 OpenAI 兼容的 Chat 提供方在成功的流中报告错误、并以整数 HTTP 状态作为其 `code` 时（vLLM 就是这样），流式客户端会收到提供方的消息：
  - **Responses 和 Anthropic Messages 客户端**收到 Router 的错误帧，Responses 中状态以字符串 `code` 给出，Messages 中为映射后的错误类型。
  - **Chat 客户端**收到 Router 透传的流，直到该错误事件为止，然后是 Router 的错误帧，带有字符串 `code`，不带 `[DONE]`。无论流如何被拆分成多个 body 块，只要每一帧都在 Router 的 SSE 帧上限之内，都是如此。
- 省略输出上限的 Chat 或 Responses 请求：
  - 到达 `openai` 和 `responses` 后端时不带上限，因此由后端剩余的上下文限制输出；
  - 到达 `anthropic` 后端时带有 `max_tokens: 4096`，因为 Messages 要求设置上限，并把 `max_tokens` 报告为 `generated`。Thinking 计入该上限，决策的 `request_params.default_max_tokens` 中的正整数会替换 4096。
- 当输出上限在流式工具调用的参数内部，或者恰好在其名称之后、尚无参数时结束该调用，Router 会以上限停止原因把这个部分调用传递下去，与各提供方相同：Messages 为 `max_tokens`，Chat 为 `length`，Responses 为带有 `max_output_tokens` 的 `incomplete`。仅对于 Chat 到 Responses 的流式翻译，确认已正常结束、而参数被省略、为空或只有空白字符的函数调用会被规范化为 `{}`。拼接后的参数增量、参数完成事件、完成的条目和终止输出保持一致；只有空白字符的参数前缀会被保留，直到之后出现对象或调用结束。这是线路层面的保证，而不是工具 schema 校验：必填字段的校验仍由工具的使用方负责。线路上的 `arguments: null` 可能是流式占位符：之后出现的对象参数文本会被接受，但正常结束、只有 null 而没有任何非空白参数文本的调用会被拒绝。数组、其他非对象以及格式错误的非空 JSON 仍会以 `invalid_stream_tool_arguments` 结束流；其他翻译方向保留现有的校验。被截断的响应不会被缓存、存储，也不会作为回放响应体保存。
- Responses 推理条目在 `response.output_item.done` 中和 `response.completed` 或 `response.incomplete` 中对应的输出条目里，可以携带不同的非空 `encrypted_content` 字符串。Router 接受这种差异，同时检查其他每个条目字段、输出数量和输出顺序。非空字符串变为缺失、null 或空，仍会以 `stream_terminal_output_mismatch` 失败。对于 Responses 客户端，Router 保留条目完成事件中的密文，并在终止输出中复用它。其他客户端格式会省略它，并给出推理连续性诊断。
- `output` 列表为空的 Responses 终止事件会正常结束流。ChatGPT 的 Codex 后端会为携带 namespace 工具的请求发送这样的事件，而在它之前流式发送的条目就是回答，因此 Responses 客户端会在其终止事件中收到这些条目。列出部分而非全部已流式发送条目的终止输出，仍会以 `stream_terminal_output_mismatch` 失败。
- 适用时，`x-vsr-warnings` 以及 `x-vsr-trace` 的 `client_protocol` 和 `upstream_protocol` 成员会给出翻译细节。参见 [VSR 路由头](../api/headers)。在流式响应头发送之后才发现的诊断会记录在翻译警告指标和结构化 debug 日志中；它们无法再加入已发送的响应头。

仓库在编解码器测试中、在 Envoy ExtProc 边界上，以及在一个 18 格的部署矩阵中（三种客户端格式乘三种后端格式，再乘非流式或流式模式）两两验证全部三种协议。完整的验证和扩展契约，请参阅[已实现的编解码器设计](../proposals/multi-protocol-adaptor)。

## Codex CLI {#codex-cli}

Codex CLI 使用 Responses 端点，并发送多个兼容性字段。Router 的处理方式如下：

| 字段 | Router 的行为 |
| --- | --- |
| `prompt_cache_key` | 转发给 `openai` 和 `responses` 后端。路由到 `anthropic` 后端时会省略它，因为 Messages 按提示的文本查找缓存。决策的 `request_params.blocked_params` 可以在派发之前移除它。 |
| `include: ["reasoning.encrypted_content"]` | 转发给 OpenAI 托管的 Responses 目标。Responses 客户端在推理条目上（包括只有密文的条目）原样收到 `encrypted_content`。对其他设置了 `sealed_reasoning: [responses]` 的模型，[由 Router 填写](#reasoning-that-the-client-carries)。其他 `include` 值仍不受支持。 |
| `client_metadata` | 接受但不转发，因为它携带的是 Codex 遥测数据，而不是模型输入。 |
| `input[].internal_chat_message_metadata_passthrough` | 接受但不转发。Codex CLI 0.163 把它附加到每条输入消息上，以记录该消息携带了哪些指令；它是客户端元数据，而不是模型输入。 |
| `text.verbosity` | 转发给 `responses` 后端，对 `openai` Chat 后端映射为 `verbosity`，对 `anthropic` Messages 后端报告为 `dropped`。只接受 `low`、`medium` 和 `high`。 |
| 助手消息上的 `phase` | OpenAI 把它的消息标记为 `commentary`（工具调用之间的文本）或 `final_answer`，Codex CLI 会随历史把这些标记发回。Responses 客户端会收到 `responses` 后端发送的标记，无论是非流式还是流式，包括只在 `output_item.done` 上发送的标记；`previous_response_id` 轮次会把存储的标记发回。如果 `output_item.done` 改变了 `output_item.added` 携带的标记，客户端和存储的回答会使用 `output_item.done` 的标记。`responses` 后端会收到客户端发送的标记。Chat 或 Messages 客户端无法发送标记，因此对 OpenAI 以及列出 `reasoning_continuity` 的模型，Router 会自行设置：工具调用旁的文本为 `commentary`，其他为 `final_answer`。Chat Completions 和 Messages 没有这种标记：路由到 `openai` Chat 或 `anthropic` 后端时会省略它，且不发出警告，因为只有 GPT 会读取它；Chat 或 Messages 客户端收到的回答不带它。只接受 `commentary` 和 `final_answer`；其他值以 `invalid_input_phase` 失败，用户、系统或开发者消息上的标记以 `unsupported_input_phase` 失败。 |
| `strict: false` 的 `text.format` | Codex CLI 的 Approve for me 评审以这种方式请求其回答，所用的 schema 只要求部分属性。带着该标志转发给 `openai` 和 `responses` 后端。Messages 总是强制执行输出 schema，因此 `anthropic` 后端收到不带该标志的 schema，`x-vsr-warnings` 把 `output_format.strict` 报告为 `approximated`。Chat 的 `response_format` 同样如此。 |
| 省略的 `max_output_tokens` | Codex CLI 不发送输出上限，因此路由到 `anthropic` 后端时会如上文所述得到 `max_tokens: 4096`。推理模型可能在作答之前就把它全部用完，Codex CLI 会把这报告为 `Incomplete response returned, reason: max_output_tokens`。请在把 Codex CLI 发往 `anthropic` 后端的决策上设置正整数的 `request_params.default_max_tokens`。 |

Responses 推理的重放会针对每个所选后端分别投影，包括回退和影子请求。只有当模型池中的每个端点都具有提供方 `type: openai`，并且解析后的地址或配置的基础 URL 的主机恰好是 `api.openai.com` 或 `chatgpt.com`，或以 `.openai.azure.com` 结尾时，该模型才是 OpenAI 托管的 Responses 目标。影子请求只检查它自己的端点。托管目标收到 `content: []` 的加密推理条目；未签名、只有明文的推理条目会被省略。签名的 thinking 仍受签名能力检查的约束。其他目标收到现有的明文表示，省略 Responses 密文及其 `include`。内部 Chat 路径（包括 Looper、上下文恢复和记忆历史）也会丢弃 Responses 数据块和该 include。在无法携带它们的路径上，其他推理连续性格式仍会失败关闭。这些省略会通过翻译诊断报告。Router 的 `previous_response_id` 存储会随条目保留密文。数据块的格式并不能证明它来自哪个账户或模型；重放仍然需要兼容的提供方上下文。

每个被接受、但后端没有收到的字段都会以 `dropped` 条目出现在 `x-vsr-warnings` 中，只有两个没有后端会读取的字段除外：`client_metadata` 和 `internal_chat_message_metadata_passthrough`。

在 Responses 输出中，`usage.input_tokens_details.cached_tokens` 始终是整数，这是 Responses schema 的要求：不报告缓存读取计数的后端（例如未启用 `--enable-prompt-tokens-details` 的 vLLM Chat 服务器）给出 `0`，这也是 vLLM 自己的 Responses 服务器发送的值。后端不报告缓存写入计数时，`cache_write_tokens` 会被省略。报告的零值和正值会被保留。Codex CLI 遇到 `null` 计数（0.163.0 起针对 `cache_write_tokens`，0.166.0 起针对 `cached_tokens`）以及不含 `cached_tokens` 的 details 对象时，会使该轮次失败。

Codex 把其历史的每一步作为单独的条目发送：推理、助手消息和每个调用。发往 Chat 和 Messages 后端时，Router 会按这个顺序把相邻的条目合并为一个助手轮次，这正是那些格式表示一步的方式。这些消息不带条目 id：两种格式都没有存放它的字段，而 Fireworks、Groq 和 Mistral 等 Chat 提供方会拒绝带有未定义字段的消息。

如果每个条目发送一条消息，vLLM 等后端会把每个条目渲染为单独的轮次。模型看到以文本结尾、却没有调用的轮次，就可能以同样的方式结束自己的轮次，从而结束 Codex 的运行。

- **推理摘要。** Codex 会显示模型推理的摘要。Router 会[向 Responses 或 Messages 后端请求它](#what-a-client-sees-of-the-reasoning)。Chat Completions 后端的推理不是摘要：设置 `show_raw_agent_reasoning = true` 后 Codex 才会显示它。
- **不支持：** 托管的网页搜索。请在指向 Router 的 Codex `config.toml` 中关闭它：

```toml
web_search = "disabled"
```

请通过你自己的模型提供方把 Codex 指向 Router，而不是使用 `openai_base_url`：

- **原因。** 内置的 `openai` 提供方会先打开 Responses WebSocket，而 Router 不提供它。Codex CLI 0.163.0 会在每次运行开始时重试约六秒，然后才通过 HTTP 发送第一个轮次，并在之后的轮次之前再次尝试。在 `config.toml` 中定义的提供方从一开始就使用 HTTP，因为 `supports_websockets` 默认为 `false`。
- **模型。** 同时把 `model` 设为一个 Router 入口，例如 `vllm-sr/auto`；不匹配任何入口的名称会被发往同名的后端模型。
- **模型目录。** 使用 ChatGPT 登录时（`requires_openai_auth = true`，参见 [Agent harness 的 Router 设置](agent-harness-router#codex-on-its-own-chatgpt-login)），Codex 还会用 `GET /v1/models?client_version=…` 请求它自己的模型目录。Router 对该请求在模型列表旁回答一个空的 `models` 目录，因此 Codex 会保留其默认的模型元数据，而不会记录无法读取列表的日志。

```toml
model = "vllm-sr/auto"
model_provider = "vllm-sr"

[model_providers.vllm-sr]
name = "vLLM Semantic Router"
base_url = "http://localhost:8899/v1"
wire_api = "responses"
```

### Namespace 工具：多 agent 和 MCP {#namespace-tools-multi-agent-and-mcp}

Codex 把工具分组为 Responses 的 `namespace` 工具：启用 `multi_agent` 时，`multi_agent_v1` 包含 `spawn_agent` 和其他多 agent 工具；每个 MCP 服务器的工具默认放在名为 `mcp__<server>` 的 namespace 中。Router 接受它们，因此可以保持启用 `multi_agent`。

- 每种后端（包括兼容的 Responses 后端）都会把每个 namespace 中的工具作为一个名为 `<namespace>__<name>` 的工具收到，例如 `mcp__echo__echo` 或 `multi_agent_v1__spawn_agent`。namespace 的描述位于工具自身的描述之前。
- OpenAI 托管的 Responses 后端（位于 `api.openai.com`、`chatgpt.com` 或 Azure OpenAI 主机的提供方 `openai`）能读取 namespace，并按 Codex 声明的原样收到它们，与不经网关时相同。它的模型是在这种形式上训练的：通过扁平名称时，使用 ChatGPT 登录的 `gpt-6-luna` 没有使用 `vllm-sr connect codex --delegate claude-code` 注册的 `Agent` 工具，并表示该工具不可用。
- 扁平名称限制在 64 个字符以内，只包含字母、数字、`_` 和 `-`。更长的名称，或包含其他字符的名称，会被缩短，并通过 namespace 和名称的哈希保持唯一；之后轮次中的调用会映射到同一个名称。
- 如果请求中两个不同的工具会得到同一个扁平名称，请求会以 `tool_namespace_collision` 失败，无论这些工具是在输入历史中、还是在 `previous_response_id` 背后保留的历史中被声明或调用。例如，`mcp__a` 加 `b__c`，以及 `mcp__a__b` 加 `c`，都会扁平化为 `mcp__a__b__c`。namespace 中嵌套的 namespace、namespace 中的托管工具，以及按工具自身名称选择 namespace 中工具的具名 `tool_choice`，都会被拒绝。
- 模型的调用以 `namespace` 和工具自身的 `name` 到达 Codex，无论非流式还是流式。输入历史中的调用（包括 `previous_response_id` 背后保留的历史）以扁平名称发往后端，发往 OpenAI 托管的后端时则以其 namespace 发送。
- namespace 中的自定义工具遵循上文的自定义工具规则，因此它无法到达 Messages 后端。
- 工具过滤器、对话信号和 Router Replay 看到的是扁平名称。

多 agent 的子 agent 是一个单独的 Codex 请求。Codex CLI 0.166.0 发送它时带有父 agent 的 `session-id`、它自己的 `thread-id`、指明父线程的 `x-codex-parent-thread-id`，以及 `x-openai-subagent: collab_spawn`。它的工具保留 MCP namespace，但不含 `multi_agent_v1`。

`spawn_agent` 可以在另一个模型上启动子 agent。Codex 在发送子 agent 的请求之前，会用它自己的模型目录检查该模型名称，而对于其入口没有发布的名称，Router 会回答 `model_not_found`。请在入口的 `model_names` 中发布该名称：

```yaml
entrypoints:
  - model_names: [vllm-sr/auto, vllm-sr/cheap]
    recipe: default
```

然后在 `config.toml` 中用 `model_catalog_json` 为 Codex 提供一个列出它可能使用的每个名称的目录。Codex 还会根据目录条目决定请求的结构，因此请基于 Router 接受的条目编写每个条目。`codex debug models --bundled` 会打印内置目录。在 Codex CLI 0.166.0 中，复制其 `gpt-5.5` 条目，把 `slug` 和 `display_name` 设为 Router 的模型名称，并把 `supports_search_tool` 设为 `false`，否则 Codex 会用 Router 不支持的 `tool_search` 工具替换这些 namespace。对于 Messages 后端，还要把 `apply_patch_tool_type` 设为 `null`，否则 Codex 会把 `apply_patch` 作为自定义工具发送。`gpt-6` 条目会把工具放在带有 `reasoning.context` 的 `additional_tools` 输入条目中发送，Router 会拒绝这种请求。`vllm-sr connect codex` 会写入这样的目录：内置的条目，加上一个针对该配置模型的条目，无论后端是什么，`apply_patch_tool_type` 都设为 `null`；请为每个其他名称在其中添加一个条目。
