---
is_mtpe: false
translation:
  source_commit: "9156d5bc1ed9edff626b95a2b8260a77cb1712c5"
  source_file: "docs/api/router.md"
  outdated: true
---

# 路由器接口 {#router-api}

Router 数据面在配置的监听器上接收模型请求。默认的 standalone 模式下由 Router 自己服务这些请求；使用 `--gateway extproc` 时由 Envoy 服务，并通过 ext_proc 调用 Router。在标准本地栈中，监听器为 `http://localhost:8899`；配方可在 `listeners` 下选择不同地址或端口。

推理请使用数据面。健康检查、配置、诊断和回放查询请使用管理 API，通常绑定到 `127.0.0.1:8080`。见 [Router 管理 API](./apiserver)。

## 支持的推理路径 {#supported-inference-paths}

| 方法 | 路径 | 客户端格式 | 说明 |
| --- | --- | --- | --- |
| `POST` | `/v1/chat/completions` | OpenAI Chat Completions | 主要的路由推理端点 |
| `POST` | `/v1/responses` | OpenAI Responses | 需要启用 Responses 服务 |
| `GET` | `/v1/responses/{id}` | OpenAI Responses | 读取已存储的 response |
| `DELETE` | `/v1/responses/{id}` | OpenAI Responses | 删除已存储的 response |
| `GET` | `/v1/responses/{id}/input_items` | OpenAI Responses | 读取已存储的 input items |
| `POST` | `/v1/messages` | Anthropic Messages | 当所选后端使用其他协议时，Router 会做转换 |
| `POST` | `/v1/images/generations` | OpenAI Images | 与任何文本请求一样按提示词路由，只有 `output` 为图像的决策才会应答。参见 [Images API](#images-api) |
| `POST` | `/openai/deployments/{deployment}/chat/completions` | Azure OpenAI Chat Completions | URL 中的 deployment 是 Router 模型名；接受 `api-version` |
| `POST` | `/openai/responses` | Azure OpenAI Responses | 接受带日期的 `api-version`；模型名在请求体中，需要启用 Responses 服务 |
| `POST` | `/openai/v1/responses` | Azure OpenAI Responses | 模型名在请求体中，需要启用 Responses 服务 |
| `POST` | `/openai/v1/chat/completions` | Azure OpenAI Chat Completions | 模型名在请求体中 |
| `GET` | `/v1/models` | OpenAI Models | 列出当前 Router 配置暴露的模型 |
| `POST` | `/v1/systemone`、`/v1/decisions` | 原生 System One | standalone listener 上显式发布的决策模型回答问题 |
| `GET` | `/v1/systemone/models` | 原生模型发现 | 列出该 listener 发布的 System One 模型 |

模型发现返回调用者可见的模型。没有可见模型时，OpenAI 格式的响应返回 `200` 和 `data: []`。目录响应带有 `Cache-Control: no-store`。

Engine 模式关闭配方路由，并提供原生 System One 接口。在
listener 在 `apis` 中列出 `systemone`（`listeners[].apis.systemone`，可加 `models`）时提供原生 API；
LLM API 的 `models` 不会授权原生访问。所有 API 都使用 listener 的 API keys，`apis.systemone.schema`
设置 listener 使用的 System One schema（默认 `vllm-sr/5.0`，或 `vllm-sr/4.0`），见
[System One schema](../system-one/use/schemas.md)。完整请求见
[模型运行时快速开始](../model-runtime/get-started/quickstart.md)。

请求的模型超出 System One listener 的授权范围时，返回 `403 model_not_allowed`，并列出调用者可见的模型名称（如有）。

其他 `/v1/*` 路径默认拒绝。特别是 `/v1/files`、`/v1/vector_stores` 和路由回放路径在公网推理监听器上不可用。Router 自有的文件和向量存储操作使用管理监听器上的 `/api/v1/storage/files` 和 `/api/v1/storage/vector-stores`。其他 `/openai/*` 操作，例如 embeddings 和读取已存储的 response，返回 `404`。

客户端到后端的转换矩阵、后端 `api_format` 值以及字段级可移植边界，见[协议兼容性](../installation/protocol-compatibility)。

### System One API 稳定性 {#system-one-api-stability}

公开的 System One API 是 Router 监听器提供的接口：`POST /v1/systemone`、
`POST /v1/decisions` 和 `GET /v1/systemone/models`，以及 `/health` 和
`/ready`。它是唯一带兼容性承诺的 System One 接口：

- 在同一发布线内只做增量变更：新增可选请求字段、新增响应字段和新增错误码，每个错误码都注明其
  HTTP 状态码。
- 删除某项或改变其含义，至少提前一个版本在发布说明中公告。

Router 在模型读取请求的 `options` 之前，先按此 API 检查它们。可用选项为
`deadline_ms`（大于 0 的数）、`max_tokens`（不小于 1 的整数）和 `return_meta`
（`true` 或 `false`）；`null` 表示不设置任何选项。其他选项或类型不符的值返回
`400` 和 `invalid_request`，消息中会指出该项。`options.profile` 已在
[#5071](https://github.com/vllm-project/semantic-router/pull/5071) 中移除：请求按其
deployment 的[引擎参数](../model-runtime/deploy/engine-args.md)运行，`meta` 报告 `dtype` 和
`numerics`，不再报告 `profile`。

Router 调用的模型运行时 HTTP API 属于单个发布版本，不作此类承诺。Router 只接受恰好提供其契约版本的运行时；见
[挂到你自己跑的 runtime](../model-runtime/deploy/connect-the-router.md#attach-to-a-runtime-you-run)。

## 发送路由请求 {#send-a-routed-request}

希望 Router 选择后端时，使用 `vllm-sr/auto` 或显式声明的配方入口。希望绕过语义模型选择并直接打到某个模型时，使用具体模型名。

```bash
curl -sS http://localhost:8899/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "vllm-sr/auto",
    "messages": [
      {
        "role": "user",
        "content": "Write a Python function that merges two sorted lists."
      }
    ]
  }'
```

响应保持客户端协议的形状。其模型、内容、token 用量以及可选的 Router 头取决于所选后端和配方。稳定的可观测性契约见 [VSR 路由头](../api/headers)。

Router 接受的模型名来自规范 provider 条目。`name` 是决策和客户端使用的逻辑别名，`provider_model_id` 发送给上游 provider，`providers.models[].backend_refs[]` 标识物理端点：

```yaml
providers:
  models:
    - name: local-small
      provider_model_id: served-model
      api_format: openai
      pricing:
        currency: USD
        prompt_per_1m: 0
        completion_per_1m: 0
      backend_refs:
        - name: local-vllm
          endpoint: model-server:8000
          protocol: http
          provider: vllm
          weight: 1
```

定价是运维提供的部署元数据，不是实时报价。它保留在 `providers.models[]` 上；`providers.models` 只描述语义能力。`currency` 可选，省略时记账解析为 `USD`。若设置，必须是大写三字母代码。所有每百万 token 费率必须为有限且非负。`cached_input_per_1m` 和 `cache_write_per_1m` 可选，显式零表示免费费率。

`api_format` 声明上游线路契约：`openai` 对应 Chat Completions，`responses` 对应 OpenAI Responses API，`anthropic` 对应 Anthropic Messages。客户端可以使用任何受支持的推理路径；Router 在 provider 边界转换一次，并返回客户端原来的线路格式。

### Responses API {#responses-api}

```bash
curl -sS http://localhost:8899/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "vllm-sr/auto",
    "input": "Summarize the trade-offs of retrieval-augmented generation."
  }'
```

创建、检索和删除 Responses API 对象需要其配套服务和存储。禁用 Responses API 支持时，集合端点返回 `404`，已存储对象的处理也不可用。已配置的服务按其自身的存储和保留设置保留对象。

### Anthropic Messages {#anthropic-messages}

```bash
curl -sS http://localhost:8899/v1/messages \
  -H 'Content-Type: application/json' \
  -H 'anthropic-version: 2023-06-01' \
  -d '{
    "model": "vllm-sr/auto",
    "max_tokens": 256,
    "messages": [
      {
        "role": "user",
        "content": "Explain semantic routing in one paragraph."
      }
    ]
  }'
```

协议转换仅限于 Router 支持的字段。请求跨协议时，检查 `x-vsr-trace` 的 `client_protocol` 和 `upstream_protocol` 成员以及任何 `x-vsr-warnings` 响应头。

### Images API {#images-api}

```bash
curl -sS http://localhost:8899/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "vllm-sr/auto",
    "prompt": "Draw a lighthouse at dusk.",
    "size": "1024x1024"
  }'
```

Router 与任何文本请求一样，按 Images API 请求的提示词路由。请求必须到达
[输出约定](../tutorials/decision/output)为图像的决策，例如
`output: {kind: image, action: generate}`。由该决策的模型生成图像：无论模型在
Images API（`api_format: images`）上应答，还是在 Responses API 上通过托管的
`image_generation` 操作应答，客户端都会以 Images API 自身的格式收到图像：

```json
{"created": 1700000000, "data": [{"b64_json": "iVBORw0KGgo..."}]}
```

请求接受 `model`、`prompt`、`n`、`size`、`quality`、`background`、`moderation`、
`output_format` 和 `output_compression`。`response_format` 必须为 `b64_json`，且该
API 不支持流式输出。未到达图像决策的请求（没有匹配任何决策、匹配到以文本应答的决策，
或直接指定模型而非 `vllm-sr/auto` 这样的入口）会在调用任何模型之前收到 `400`
`image_route_required`。到达图像决策的 Chat Completions 或 Anthropic Messages 请求会收到
`400` `unsupported_capability`，因为这两种 API 都无法返回图像。一次 Responses API
调用只生成一张图像，因此 `n` 大于 1 时，决策中需要有一个在 Images API 上应答的模型；
如果决策的模型全部在 Responses API 上，请求会在调用任何模型之前收到 `400`
`unsupported_capability`，除非该决策的
[`request_params`](../tutorials/plugin/request-params) `max_n` 将 `n` 限制为 1，
或其 `blocked_params` 移除了 `n`。

### Azure OpenAI 客户端 {#azure-openai-clients}

deployment Chat 路径从 URL 读取模型名；Responses 和 v1 Chat 路径从请求体读取模型名。监听器配置 `api_keys` 时，Router 用客户端的 `api-key` 验证请求，并在转发给 provider 前移除该请求头。

GitHub Copilot CLI 使用 Azure 模式时，设置 `COPILOT_PROVIDER_TYPE=azure`、指向监听器的 `COPILOT_PROVIDER_BASE_URL`，以及作为 Router 模型名的 `COPILOT_PROVIDER_WIRE_MODEL`。设置 `COPILOT_PROVIDER_WIRE_API=responses` 后，CLI 使用 `/openai/v1/responses`；设置 `COPILOT_PROVIDER_AZURE_API_VERSION` 后使用 `/openai/responses`。Router 接受 Responses 请求中的 `reasoning.summary`：对 Responses 后端会转发该设置；对 Chat Completions 或 Messages 后端仍会处理请求，但丢弃摘要设置并在 `x-vsr-warnings` 中说明。

Chat Completions 支持 assistant 消息及流式 delta 中的 OpenRouter
`reasoning_details`。文本、摘要、加密和服务端工具调用块在响应及下一轮 Chat
请求中保留原顺序、ID、格式、索引和签名。工具调用返回结果时应回传原始块，
不要摘要或重排。缓冲响应以 `reasoning_content` 保留普通推理文本。同格式的 Chat
流式响应会原样透传上游的 delta，保留其字段名，OpenRouter 通常为 `reasoning`；由
Router 自行生成的 Chat 流（例如缓存重放）使用 `reasoning_content`。在下一轮请求中
类型化块优先，Router 不会把 `reasoning` 或 `reasoning_content` 中的文本再转发一次。
类型相同且索引或 ID 相同的流式片段按顺序累积；同一索引下出现另一种类型的片段时
会开始一个新块，例如 Gemini 模型为工具调用发送的加密签名。同时缺少索引和 ID 的块
保持独立，Router 不推断它们是否属于同一块。

只有 Chat Completions 能承载这些块。Responses 或 Messages 客户端使用 Chat 后端时
仍会得到响应：Router 丢弃这些块并保留推理文本。缓冲响应在
`x-vsr-warnings` 中以 `dropped;...;reasoning_details` 报告丢弃。流式响应
在发现丢弃时已发出响应头，因此丢弃只记录在 `llm_translation_lossy_total` 指标和
`translation_lossy` 调试日志事件中，流本身不携带提示。

历史中带有这些块的请求无法发送到 Responses 或 Messages 后端，会返回
`unsupported_capability`。除非 `candidate_requirements.capabilities` 设为
`declared`，候选选择不会主动避开这些后端。Looper 决策和上下文压缩恢复构造内部
调用时无法承载这些块，因此 Router 会拒绝执行这类内部调用，而不是在缺少这些块的
情况下发出。Looper 决策返回 400。被拒绝的上下文恢复按插件的 `failure_mode` 处理：
`fail_closed` 返回 502，默认的 `fail_open` 返回去掉检索调用的原始响应。

Chat Completions 也支持在缓冲的助手回复和流式 delta 中接收 Mistral
的结构化推理响应内容数组（`thinking` 和 `text` 块）。缓冲回复和流都会将
这些块规范化为 Chat 客户端的纯字符串 `content` 与独立的
`reasoning_content`，并为 Responses 和 Messages 客户端转换为各自原生的
推理和文本项或块。缓冲响应中不包含 `thinking` 块的内容数组仍会被拒绝，且客户端在
多轮请求的 `messages[].content` 中回传 Mistral `thinking` 块暂不支持。

## 路由错误 {#routing-errors}

Router 无法路由某个请求时，会直接应答该请求，不调用任何后端。错误采用客户端所用的协议。在 OpenAI Chat Completions 和 Responses 的错误中，`error.code` 是稳定的原因码，`error.message` 是简短消息。除预算错误、上下文长度错误和给出客户端所发模型的模型错误外，消息不包含模型、决策或请求内容：

```json
{"error":{"type":"invalid_request_error","code":"no_route","message":"no route matched the request","param":null}}
```

| 代码 | 状态码 | `error.type` | 含义 |
| --- | --- | --- | --- |
| `model_not_found` | 404 | `invalid_request_error` | 请求指定的模型在任何 listener 上都不由该 Router 提供：既不是入口名称，也不是 provider 模型或 LoRA 适配器。消息与 OpenAI 的相同：``The model `x` does not exist or you do not have access to it.``，OpenAI SDK 会将其识别为未知模型。Anthropic Messages 客户端收到 `not_found_error`。 |
| `model_not_allowed` | 403 | `permission_error` | listener 的[模型白名单](../installation/gateway-modes#model-allow-list)没有列出一个 Router 在其他 listener 上提供的模型。消息会给出该模型。 |
| `no_route` | 400 | `invalid_request_error` | 没有决策匹配，且没有可用的默认模型。配方入口会回退到已配置的 `providers.defaults.model`；Looper 入口遵循同样的配方规则，名称本身不会选择算法。 |
| `context_length_exceeded` | 400 | `invalid_request_error` | Router 的计数表明请求超出了每个可服务它的模型的 `context_window_size` 周围的区间（用模型自己的分词器时为 3%，用代理分词器时为 30%）：在信号运行的同时，对照请求能到达的每个模型，并取消仍在运行的信号；或在决策之后，对照其候选。`param` 为 `messages`，消息像 OpenAI 的那样给出最宽的窗口和请求的估算计数：`This model's maximum context length is 1048576 tokens. However, your request has an estimated 1100000 input tokens. Please reduce the length of the input.` Anthropic Messages 客户端收到 `prompt is too long: 1100000 tokens > 1048576 maximum`。见[上下文窗口检查](../installation/model-configuration#check-prompts-against-the-context-window)。[请求预算检查](#request-budget-errors)也以同一错误码应答。 |
| `max_output_tokens_exceeded` | 400 | `invalid_request_error` | 请求的输出超过了配置的模型上限。见[请求预算错误](#request-budget-errors)。 |
| `overloaded` | 429 | `rate_limit_error` | 请求的防护因决策模型过载而无法读取，且 `global.model_catalog.on_signal_overload` 为 `retry`。要么拒绝请求的只有在它上面失败即关闭的规则，要么某条无法读取的规则会拒绝该请求，失败即放行的规则也算在内。Anthropic Messages 客户端收到 `529` 和 `overloaded_error`。响应带有 `Retry-After` 和 `x-vsr-warnings: guard_overloaded`。见[决策模型过载时](../system-one/deploy/performance#when-the-decision-model-is-overloaded)。 |
| `decision_unresolved` | 503 | `server_error` | 某个决策所需的信号不可用，导致该决策无法评估，且其 `rules.on_unknown` 为 `fail_request`。`x-vsr-trace` 的 `on_unknown` 成员会给出该决策。 |
| `no_eligible_model` | 503 | `server_error` | 选择策略拒绝了匹配决策的所有候选模型。 |
| `image_route_required` | 400 | `invalid_request_error` | [Images API](#images-api) 请求未到达任何输出为图像的决策。 |
| `image_generation_forbidden` | 400 | `invalid_request_error` | 匹配的决策以生成的图像应答，而请求的 `tool_choice` 为 `none`。 |
| `tool_selection_failed` | 503 | `server_error` | 匹配决策的[工具选择](../tutorials/plugin/tools.md#选择)失败或超时，且其 `select.on_error` 为 `fail`。 |

Router 会以 `WARN` 级别记录每一次此类失败，带上请求的 `x-request-id`、原因码和 Router 自己的原因：请求指定的模型、到达的配方和决策，以及错误本身。Anthropic Messages 客户端会在 Anthropic 的错误信封中收到相同的状态码和消息；该信封没有 code 字段。

## 请求预算错误 {#request-budget-errors}

设置 `candidate_requirements.context: known_limits` 后，Router 会用候选模型配置的上限检查估算的输入加上有效输出额度。如果所有候选模型都只因预算检查失败，Router 返回 HTTP 400：

| 错误码 | 含义 |
| --- | --- |
| `context_length_exceeded` | 准备好的输入与请求的输出放不下。 |
| `max_output_tokens_exceeded` | 请求的输出超过了配置的模型上限。 |

缺少能力、上限未知、选择证据不可用以及混合失败，保持选择错误的行为，即 `no_eligible_model`。预算检查本身不会截断请求；需要时请启用[上下文压缩](../tutorials/plugin/context.md#compression-and-budget)。

这些计数是估算值。后端仍可能拒绝请求。其 HTTP 状态码会被保留，`4xx` 错误以客户端的错误格式、用 Router 的术语到达客户端：

- **超出窗口。** 后端以超出其窗口为由拒绝提示或输出上限时，得到 `context_length_exceeded`：vLLM 的 `param: input_tokens`、它的 `'max_tokens' or 'max_completion_tokens' is too large` 和 `max_completion_tokens=... cannot be greater than max_model_len=...` 错误、提到上下文长度、窗口或大小的消息，或 Anthropic 的 `prompt is too long`。
- **其他拒绝。** 其他 `400` 得到 `invalid_request`。其他 `4xx` 保留后端的错误码，但 vLLM 的整数状态码会换成 Router 对该状态码使用的错误码，例如 `not_found`。`5xx` 原样传递。
- **客户端的名称。** `param` 和消息给出客户端发送的字段：输出上限为 `max_tokens`、`max_completion_tokens` 或 `max_output_tokens`（尽管 Router 发给 Chat 后端的是 `max_completion_tokens`），提示为 `messages` 或 `input`。消息保留后端给出的数字，去掉后端自己的设置名（例如 `max_model_len`）和 vLLM 的 `(parameter=..., value=...)` 后缀。

对窗口为 262,144 个 token 的模型发送 `max_tokens: 5000000` 的 Chat 请求，会收到：

```json
{"error":{"type":"invalid_request_error","code":"context_length_exceeded","message":"max_tokens is too large: 5000000. This model's maximum context length is 262144 tokens, and your request has 12 input tokens. Please request fewer output tokens.","param":"max_tokens"}}
```

在生成开始前被拒绝的流式请求，收到的是同样的非 2xx JSON 错误，而不是成功的 SSE 流。启用回放时，回放会记录失败的状态码和响应体；Router 的预算拒绝使用 `terminal_reason: request_budget_exceeded`。

## 路由回放 {#router-replay}

路由回放记录路由决策和所选请求生命周期数据。它适用于调试、评测和路由学习，但读取记录本身不会改变路由。

除非 `router_replay` 插件启用它，否则回放默认关闭：

```yaml
global:
  services:
    router_replay:
      store_backend: memory
  plugins:
    - type: router_replay
      configuration:
        enabled: true
```

内存后端适合本地检查。记录必须在进程重启后保留时，使用已配置的持久后端，并按所捕获数据设置合适的保留期。

回放查询发往管理 API：

```bash
curl -sS 'http://localhost:8080/api/v1/observability/replays?limit=20' \
  -H "Authorization: Bearer ${VSR_MGMT_TOKEN}"
```

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| `GET` | `/api/v1/observability/replays` | 列出并过滤记录 |
| `GET` | `/api/v1/observability/replays/{id}` | 读取单条记录 |
| `GET` | `/api/v1/observability/replays/aggregate` | 聚合路由和成本元数据 |
| `GET` | `/api/v1/observability/replays/trajectory?session_id=...&recipe=...` | 重建指定配方的会话轨迹 |

列表和聚合请求接受 `recipe`、`decision`、`model`、`session_id`、`cache_status` 和 `search` 等过滤器。分页使用 `limit` 和 `offset`；`limit` 上限为 100。`showDetails=true` 会请求大体量字段，仅在需要这些字段时使用。

`harness` 只保留它列出的 Harness 发送的记录，多个值用逗号分隔：`claude_code`、`codex`、`opencode`、`deepseek_harness`、`cursor`、`openclaw`，以及表示没有 Harness 的请求（例如直接调用 API 的脚本）的 `api_client`；记录的 Harness 即其 `agent.harness`。列表响应带有 `harness_counts`：按 Harness 统计其他过滤器选出的记录，例如 `{"api_client": 51234, "claude_code": 1820, "codex": 977}`，因此只看一个 Harness 的记录时，仍能看到每个 Harness 发送了多少请求。

带 `since` 时，聚合请求还接受 `interval`：不小于 `1m` 的时长，例如 `5m` 或 `1h`，它把时间窗口切分为最多 1,000 个区间。此时响应带有 `traffic`：`since`、`interval_seconds`、窗口内已完成请求的 `latency_p50_ms` 和 `latency_p95_ms`（窗口较繁忙时根据 1,024 个样本估算），以及从 `since` 到当前时刻的 `buckets`，按从旧到新排列，空区间也包含在内。每个桶包含起始时间 `start`，`requests`、`cached` 和 `failed`（失败或中止）三项计数，该区间已完成请求的 `latency_p50_ms` 和 `latency_p95_ms`（没有已完成请求时省略，区间较繁忙时根据 256 个样本估算），以及 `cost`，即该区间按货币统计的花费，结构与 `by_currency` 相同。不带 `interval` 时，响应保持不变。

轨迹查询使用精确配方名。仅当会话记录属于一个配方时，才允许省略 `recipe`；同一会话跨配方时返回 `400`。显式空值 `recipe=` 选择旧的未分配配方记录。响应保留每次请求的路由、延迟和生命周期，包括同一轮次中的多次请求。

记录、轨迹中的路由和消息在具有显式对话身份时包含 `conversation_id`。消息按对话和轮次分组，因此同一会话内的不同对话都可以从第零轮开始。Dashboard 的 **Requests** 页面会显示对话边界和完整 ID。

Dashboard 的 **Requests** 页面将这些路由与已记录的信号、投影、候选分数和会话切换原因一并展示。在 `observe` 模式下，候选及保持模型的解释表示保护策略本来会如何处理；所选模型和路由历史仍表示实际派发。保护策略的 `candidate_models` 独立于分数列出合格模型；未记录的分数显示为 `—`，已记录的零分仍显示为零。缺少身份或证据会明确显示。回放使用 `global.services.router_replay` 的采集默认值，并应用已选 decision 的 `router_replay` 插件覆盖；`enabled: false` 可关闭该 decision 的采集。尚未选中 decision 的被拒绝请求使用全局默认值，并叠加其所属配方自身的插件。`prompt_capture` 决定记录在路由证据之外保留什么：默认的 `none` 不保留任何请求或响应文本；`raw` 保留采集开关允许的文本；`verified` 只在配方的 PII 规则确认提示词不含个人数据时保留提示词，检测到 PII 或无法确认 PII 状态时省略它。`capture_personal_data` 是它已弃用的写法：`false` 加载为 `verified`，`true` 加载为 `raw`。

`capture_request_body: false` 会让整条记录都不含请求文本：请求体、`prompt`、`tool_definitions`，以及 `tool_trace` 中每个请求步骤的文本、参数和结果。`capture_response_body: false` 对响应体、响应步骤、`hallucination_spans`，以及回退结果 `execution_record` 中提供方返回的内容同样处理；每个失败的尝试只保留状态码和固定的原因。这些步骤保留类型、工具名、调用 ID 和状态。被省略的文本直接缺失，不标记为 `content_redacted`；该标记仍只表示对读者角色隐藏的内容，以及 `capture_tool_results` 未保留的工具结果。`max_tool_trace_bytes` 也会截断步骤文本，此时轨迹中的用户和助手消息带有 `content_truncated`。没有任何一层设置它时，每个字段保留 65,536 字节（64 KiB），步骤的 `raw_arguments` 和 `raw_output` 也包括在内，被截断时带有 `raw_truncated: true`；此时 `max_tool_trace_total_bytes` 为 262,144 字节（256 KiB），限制所有步骤的总和：最旧的步骤被丢弃，`tool_trace` 带有 `steps_truncated: true` 和 `dropped_step_count`，与 `max_tool_trace_steps` 相同。

`prompt` 会在 UTF-8 字符边界处截断到它的上限：`max_prompt_bytes`；没有任何一层设置它时为某一层设置的 `max_tool_trace_bytes`；两者都没设置时为 65,536 字节（64 KiB）。`max_prompt_bytes: 0` 保留完整提示词。被截断的记录带有 `prompt_truncated: true`，并在 `prompt_original_bytes` 中记录完整提示词的字节数、在 `prompt_original_sha256` 中记录其 SHA-256。对没有 `replay.detail` 的调用者，这个哈希与提示词一起脱敏。

启用 bearer 认证时，回放调用者需要 `replay.read`。提示词、响应、工具及其他敏感细节保持脱敏，除非主体还拥有 `replay.detail`。所有回放读取路由使用同一套脱敏：没有 `replay.detail` 时，轨迹 `routes` 中的 `selection_reasoning` 和 `session_reason` 与记录的 `route_diagnostics` 一样返回为空。即使 API 通常返回脱敏视图，也应将回放存储视为可能敏感。

回放生命周期值描述记录器观察到的状态：

- `in_progress`：尚未记录到终止响应帧。
- `completed`：响应正常结束。
- `failed`：路由或上游响应失败。
- `aborted`：流在没有有效终止帧的情况下结束，例如断开或超时。

仅有 HTTP `200` 响应头并不会使流式记录变为 `completed`。

## 应使用哪个端口？ {#which-port-should-i-use}

| 任务 | 表面 |
| --- | --- |
| 发送模型流量 | 默认 standalone frontend，或 `--gateway extproc` 下的 Envoy；标准本地栈为 `8899` |
| 列出公开模型 | 推理监听器上的 `GET /v1/models` |
| 检查健康或就绪 | `8080` 上的管理 API |
| 读取或更改配置 | `8080` 上的管理 API |
| 检查回放记录 | `8080` 上的管理 API |
| 管理 Router 自有文件或向量存储 | `8080` 管理 API 下的 `/api/v1/storage/*` |

不要把管理端口当作公网推理监听器的替代品暴露出去。其端点可能泄露配置和运维数据，或发起会改变状态的请求。
