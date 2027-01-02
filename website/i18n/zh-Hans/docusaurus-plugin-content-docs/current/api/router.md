---
title: 路由器接口
description: Router 的推理 API：它在 listener 上提供的 OpenAI 与 Anthropic 端点、各自接受和返回的内容，以及错误。
is_mtpe: false
translation:
  source_commit: "6b78274bb542be21ea909726e72689d8fc6f86ab"
  source_file: "docs/api/router.md"
  outdated: false
---

# 路由器接口 {#router-api}

路由器数据面在配置的监听器上接收模型请求。在默认的独立模式下，由 Router 自己提供服务；使用 `--gateway extproc` 时，由 Envoy 提供服务并通过 ext_proc 调用 Router。在标准本地技术栈中，监听器为 `http://localhost:8899`；配方可以在 `listeners` 下选择其他地址或端口。

推理使用数据面。健康检查、配置、诊断和回放查询使用管理 API，它通常绑定在 `127.0.0.1:8080`。参见 [Router 管理 API](./apiserver)。

## 支持的推理路径 {#supported-inference-paths}

| 方法 | 路径 | 客户端格式 | 说明 |
| --- | --- | --- | --- |
| `POST` | `/v1/chat/completions` | OpenAI Chat Completions | 主要的路由推理端点 |
| `POST` | `/v1/responses` | OpenAI Responses | 需要启用 Responses 服务 |
| `GET` | `/v1/responses/{id}` | OpenAI Responses | 读取存储的响应 |
| `DELETE` | `/v1/responses/{id}` | OpenAI Responses | 删除存储的响应 |
| `GET` | `/v1/responses/{id}/input_items` | OpenAI Responses | 读取存储的输入条目 |
| `POST` | `/v1/messages` | Anthropic Messages | 所选后端使用其他协议时由路由器翻译 |
| `POST` | `/v1/messages/count_tokens` | Anthropic Messages | 在其 `count_tokens` 路径上，用指定模型（或最近为该会话提供服务的模型）的 Messages 后端计数；否则用 Router 自己的估算作答，该估算按类似分词器的片段而不是字节计算文本。不会路由或记录任何轮次。带有候选要求的配方，或者带有读取内容的决策（对话结构和上下文大小以外的任何信号）或插件的配方，总是得到估算值。限流（包括 token 预算）在转发计数请求之前，会按其输入对其进行准入 |
| `POST` | `/v1/images/generations` | OpenAI Images | 与任何文本请求一样按提示词路由，只由 `output` 为图像的决策作答。参见 [Images API](#images-api) |
| `POST` | `/v1/audio/speech` | OpenAI Speech | 按输入文本路由到 `api_format: speech` 的模型。音频响应原样转发。参见 [Speech API](#speech-api) |
| `POST` | `/openai/deployments/{deployment}/chat/completions` | Azure OpenAI Chat Completions | deployment 指定 Router 模型；`api-version` 被接受但不转发 |
| `POST` | `/openai/responses` | Azure OpenAI Responses | 接受带日期的 `api-version`；模型在请求体中，并且必须启用 Responses 服务 |
| `POST` | `/openai/v1/responses` | Azure OpenAI Responses | 模型在请求体中，并且必须启用 Responses 服务 |
| `POST` | `/openai/v1/chat/completions` | Azure OpenAI Chat Completions | 模型在请求体中 |
| `GET` | `/v1/models` | OpenAI Models | 列出当前路由器配置暴露的模型；在 Engine 模式下列出该监听器的 System One 模型，并为 System One SDK 以 `models: [{name, description, release_date}]` 形式再列出一次 |
| `POST` | `/v1/systemone`、`/v1/decisions` | 原生 System One | 独立监听器上的直接决策模型或显式发布的原生配方 |
| `GET` | `/v1/systemone/models` | 原生模型发现 | 列出该监听器发布的 System One 模型 |

模型发现返回调用者可见的模型。没有可见模型时，OpenAI 格式的响应返回 `200` 和 `data: []`。目录响应带有 `Cache-Control: no-store`。

`GET /v1/responses/{id}/input_items` 会把非空的存储 `instructions` 作为一个 system 消息条目，放在存储的输入条目之前。对于未改变的存储响应，重复读取时条目 ID、`first_id` 和 `last_id` 保持稳定。

Engine 模式在关闭配方路由的情况下提供原生 System One 路径。在 `apis` 中列出 `systemone` 的监听器（`listeners[].apis.systemone`，可选择带上 `models`）提供原生 API；LLM API 的 `models` 不授予原生访问权限。所有 API 都使用监听器的 API 密钥，`apis.systemone.schema` 设置监听器使用的 System One schema（默认为 `vllm-sr/5.0`，或 `vllm-sr/4.0`）；参见 [System One schema](../system-one/use/schemas.md)。请求示例参见[模型运行时快速开始](../model-runtime/get-started/quickstart.md)。

System One 路径可以读取经过一层 gzip 或 zstd 压缩的请求体（其他任何编码返回 `415` 和 `unsupported_media_type`），以及图像部分作为请求 `assets` 的 `multipart/form-data` 请求体。Router 在读取请求之前先解码它们，并把 JSON 请求（每个部分的图像以 `data_base64` 形式）转发给模型。在 `/v1/systemone` 上，含有失败问题的请求会整体以 `question_failed` 作答，带有该问题的 `question_error`、固定的 `reason` 和 ID（在批量请求中还带有其条目作为 `state`），而 `/v1/decisions` 会就地回答每个问题。请求的模型超出监听器的授权范围时，返回 `403` `model_not_allowed`，并列出调用者可见的模型名称（如有）。关于 assets、Box、track 和长上下文，参见 [System One 兼容性](../model-runtime/reference/http-api.md#system-one-compatibility)。

### 路由 System One 请求 {#route-a-system-one-request}

在 Router 模式下，发布一个 `api: systemone` 的 `entrypoints` 条目，并在 `listeners[].apis.systemone.models` 中授权其名称。Chat 默认的 `vllm-sr/auto` 不会自动发布原生入口。按照 [System One escalate 指南](../tutorials/algorithm/looper/escalate.md#on-system-one)连接本地部署或远程 Engine 以及兼容的 System One 服务。

```bash
curl -sS http://localhost:8899/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "vllm-sr/auto",
    "state": "Please explain how to reset my password.",
    "questions": {
      "task": {
        "type": "choice",
        "instructions": "Which team should handle this request?",
        "criteria": {
          "account": "Account access or authentication",
          "billing": "Payments, invoices or refunds"
        }
      }
    }
  }'
```

Auto 目前接受显式的 `choice`、`score` 和 `noul` 问题，包括多个具名状态。选中的原生响应保留其答案、概率、用量和其他字段。`model` 保持为公开入口；附加的 `routing` 对象标识这次执行。设置 `options.return_meta: true` 可以包含所选模型的运行时元数据。即使你关闭响应元数据，经过校准的升级也会在内部收集这些来源信息。

```json
{
  "recipe": "native-escalate",
  "decision": "classify",
  "algorithm": "escalate",
  "stage": "strong",
  "selected_model": "vega",
  "quality": "uncalibrated",
  "model_calls": 2
}
```

`model_calls` 统计信号评估和所选算法中的物理推理尝试次数，包括远程决策模型调用和传输重试。信号超时仍是共享请求截止时间内的上限。它不是 GPU 前向计算的次数。`usage` 属于返回的原生候选，并不是升级的总计费。`quality` 字段指出配置的接受方法；它不是准确率分数。原生发现把配方入口标记为 `routing: true`，把具体模型标记为 `routing: false`。

格式错误或不受支持的 auto 问题返回 `400` 和 `invalid_request`，消息说明 auto 无法路由什么。没有任何候选模型能回答的请求返回 `400` 和 `unsupported_capability`：例如，决策中没有任何模型能回答 box 问题或读取图像时的 `box` 问题。其消息指出缺少什么，以及每个候选缺少什么、这一信息从何而来（其模型卡、其后端的列表，或其部署声明的内容）；参见[按每个模型能回答的内容路由](../tutorials/algorithm/looper/escalate.md#route-by-what-each-model-answers)。如果没有完整的回答通过声明的接受规则，请求返回 `503` 和 `systemone_unresolved`。耗尽共享的物理调用上限返回 `503`；耗尽其截止时间返回 `504`。两种预算错误都使用 `systemone_budget_exhausted`，并包含原因和 `model_calls` 计数。认证方式为 `credential: delegated` 的模型，在请求不携带委托凭据时（例如 Dashboard 转发的请求）会在调用之前回答 `401`（`delegated_credential_missing`），在调用背后没有客户端请求时（例如操作者的路由诊断）回答 `403`（`delegated_router_call_refused`）。失败的候选永远不会变成空的成功回答。直接的模型请求保持其现有的原生 API 契约，不会运行升级。

远程 Engine 后端必须暴露一个具体模型。原生后端调用会携带 `X-VSR-SystemOne-Backend: 1`；如果该请求的目标是另一个配方或远程转发别名，接收方 Router 会返回 `409`（`systemone_nested_routing`）。这可以防止递归级联。该请求头不授予任何访问权限：接收方监听器仍会检查其 API 密钥和模型允许列表。外部兼容提供方的内部执行不在 Router 的调用账本之内。

Auto 执行按配置的算法、阶段和模型导出 `sr_systemone_stage_total` 和 `sr_systemone_stage_duration_seconds`，以及 `sr_systemone_auto_requests_total` 和 `sr_systemone_auto_duration_seconds`。它们区分接受、拒绝、无效和失败的尝试，以及因其模型无法回答该请求而被跳过的阶段（`outcome="incapable"`，没有任何候选能回答时这也是请求的结果）。它们衡量的是服务行为，而不是基于标签的评估质量。Auto 耗时涵盖算法；之前的配方信号不在该指标之内。

其他 `/v1/*` 路径失败关闭。特别是，`/v1/files`、`/v1/vector_stores` 和 Router Replay 路径在公开推理监听器上不可用。Router 自己负责的文件和向量存储操作在管理监听器上使用 `/api/v1/storage/files` 和 `/api/v1/storage/vector-stores`。其他 `/openai/*` 操作（例如 embeddings 和读取存储的响应）返回 `404`。

上面的每个 `POST` 路径都要求 JSON 请求体。请求体为空的请求会由 Router 返回 `400`，永远不会转发给后端。

客户端到后端的翻译矩阵、后端的 `api_format` 取值以及字段级的可移植性边界，参见[协议兼容性](../installation/protocol-compatibility)。

### System One API 稳定性 {#system-one-api-stability}

公开的 System One API 就是 Router 监听器提供的接口：`POST /v1/systemone`、`POST /v1/decisions` 和 `GET /v1/systemone/models`，以及 `/health` 和 `/ready`。它是唯一带有兼容性承诺的 System One 接口：

- 在一个发布线内，它只通过新增来变化：新的可选请求字段、新的响应字段和新的错误码，每一项都会连同其 HTTP 状态一起记录在文档中。
- 删除或改变含义会在生效前至少提前一个版本在发布说明中公布。

Router 在模型读取请求的 `options` 之前，会按这个 API 检查它们。选项包括 `deadline_ms`（大于 0 的数字）、`long_context`（`true` 或 `false`）、`max_tokens`（至少为 1 的整数）和 `return_meta`（`true` 或 `false`）；`null` 表示不设置。其他任何选项，或其他类型的值，都会返回 `400` 和 `invalid_request`，消息中会指出它。Router 直接发给其模型的请求会等待回答 30 秒，或者在其 `deadline_ms` 更长时等待 `deadline_ms`，最长为监听器的 `apis.systemone.max_deadline_ms`（默认 600000，即 10 分钟）；不带 `deadline_ms` 的 `long_context` 请求会等待整个上限。Router 不再接受 `options.profile`：请求按其部署的[引擎参数](../model-runtime/deploy/engine-args.md)运行，`meta` 报告 `dtype` 和 `numerics`，而不是 `profile`。

Router 调用的模型运行时 HTTP API 只属于一个版本，不做这样的承诺。Router 只接受恰好提供其契约版本的运行时；参见[连接你自己运行的运行时](../model-runtime/deploy/connect-the-router.md#attach-to-a-runtime-you-run)。

## 发送路由请求 {#send-a-routed-request}

希望由路由器选择后端时，使用 `vllm-sr/auto` 或显式声明的配方入口。希望绕过语义模型选择、直接指定某个模型时，使用具体的模型名称。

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

响应保持客户端协议的结构。其模型、内容、token 用量以及可选的路由器响应头取决于所选的后端和配方。由后端产生的回复按后端报告的方式给出模型名，无论是否流式，也无论后端使用什么格式。后端在第一个事件中没有给出模型名的流保留逻辑名称。由 Router 自己组成的回复（来自 Looper 算法或它自己的拒绝）给出逻辑模型名，即 `x-vsr-selected-model` 报告的名称。稳定的可观测性契约参见 [VSR 路由头](../api/headers)。

客户端可以在模型作答之前得知路由结果。请求带有 `x-vsr-early-hints: 1` 时，原生网关会在完成路由之后、调用提供方之前发送一个 `103 Early Hints` 响应。该响应带有 `x-vsr-selected-recipe`、`x-vsr-selected-decision` 和 `x-vsr-selected-model`，对获准的调用方还带有 `x-vsr-trace`。最终响应仍会写明实际提供服务的模型，回退可能会改变它。在 Envoy 之后，该请求头不起作用。

Router 接受的模型名称来自规范的提供方条目。`name` 是决策和客户端使用的逻辑别名，`provider_model_id` 发送给上游提供方，`providers.models[].backend_refs[]` 标识物理端点：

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

定价是操作者提供的部署元数据，而不是实时报价。它保留在 `providers.models[]` 上；`providers.models` 只描述语义能力。`currency` 是可选的，省略时在核算中解析为 `USD`。设置时，它必须是由三个大写字母组成的代码。所有每百万 token 的费率都必须是有限的非负数。`cached_input_per_1m` 和 `cache_write_per_1m` 是可选的，显式的零表示免费的费率。

`api_format` 声明上游的线路契约：`openai` 表示 Chat Completions，`responses` 表示 OpenAI Responses API，`anthropic` 表示 Anthropic Messages。客户端可以使用任何受支持的推理路径；Router 在提供方边界处翻译一次，并以客户端原来的线路格式返回。

### vLLM Chat 控制 {#vllm-chat-controls}

对于实现了这些 vLLM 扩展的 Chat 后端，Router 会在路由和请求编辑过程中保留以下字段：

| 字段 | 接受的值 |
| --- | --- |
| `top_k` | 整数：`-1` 或 `0` 关闭过滤；正值限制候选 token 数。 |
| `min_p` | 0 到 1 之间的数。 |
| `repetition_penalty` | 大于 0 的有限数。 |
| `cache_salt` | 1 到 128 个字符的字符串，不含 `@`、`/`、`\` 和 NUL。 |

`cache_salt` 在不改变提示词的情况下选择后端前缀缓存的命名空间。对可能共享缓存前缀的请求复用同一个 salt。Router 还会保留 `chat_template_kwargs`，例如 `enable_thinking`。当目标协议无法表示这两者时，它们会被拒绝。

`logit_bias`（把 token ID 映射到 -100 到 100 之间的偏置）以同样的方式到达 Chat 后端。`top_k`、`min_p`、`repetition_penalty` 和 `logit_bias`，与 `seed` 以及 frequency 和 presence 惩罚一样，都是[可选的采样控制](../installation/protocol-compatibility#optional-sampling-controls)：发往无法携带它们的 Responses 或 Messages 后端时，Router 会省略它们，并在 `x-vsr-warnings` 中把每一项报告为 `dropped`（Messages 可以携带 `top_k`，`-1` 除外）。运行推测解码的 vLLM 后端会拒绝 `min_p` 和 `logit_bias`；[在模型的 `unsupported_capabilities` 中列出它们](../installation/protocol-compatibility#sampling-controls-a-backend-rejects)，即可向该模型发送不含它们的请求。

### Responses API {#responses-api}

```bash
curl -sS http://localhost:8899/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "vllm-sr/auto",
    "input": "Summarize the trade-offs of retrieval-augmented generation."
  }'
```

创建、读取和删除 Responses API 对象需要其后端服务和存储。关闭 Responses API 支持时，集合端点返回 `404`，存储对象的处理也不可用。已配置的服务按其自身的存储和保留设置保留对象。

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

Router 与任何文本请求一样，按提示词路由 Images API 请求。请求必须到达[输出契约](../tutorials/decision/output)为图像的决策，例如 `output: {kind: image, action: generate}`。该决策的模型生成图像，无论它是在 Images API（`api_format: images`）上作答，还是在 Responses API 上通过托管的 `image_generation` 操作作答，客户端都会以 Images API 自己的结构收到图像：

```json
{"created": 1700000000, "data": [{"b64_json": "iVBORw0KGgo..."}]}
```

请求接受 `model`、`prompt`、`n`、`size`、`quality`、`background`、`moderation`、`output_format` 和 `output_compression`。`response_format` 必须为 `b64_json`，该 API 不支持流式。没有到达任何图像决策的请求（没有匹配任何决策、匹配的决策以文本作答，或者直接指定了模型而不是 `vllm-sr/auto` 这样的入口）会在调用任何模型之前得到 `400` `image_route_required`。到达图像决策的 Chat Completions 或 Anthropic Messages 请求会得到 `400` `unsupported_capability`，因为这两种 API 都无法返回图像。一次 Responses API 调用只生成一张图像，因此 `n` 大于 1 需要决策中有一个使用 Images API 的模型；模型全部使用 Responses API 的决策会在调用任何模型之前以 `400` `unsupported_capability` 作答，除非其 [`request_params`](../tutorials/plugin/request-params) 的 `max_n` 把 `n` 限制为 1，或其 `blocked_params` 移除了 `n`。

### Speech API {#speech-api}

```bash
curl -sS http://localhost:8899/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "tts",
    "input": "Hello from the Speech API.",
    "voice": "alloy"
  }' \
  --output speech.wav
```

Router 按 Speech API 请求的 `input` 文本路由它，与按用户文本路由其他任何请求的方式相同。所选模型必须提供 `api_format: speech`（目录协议 `openai/audio-speech@1`）。chat、Responses、Messages 或 Images 模型会在调用后端之前以 `unsupported_capability` 失败关闭。

响应是后端的音频字节和响应头，原样转发。它不是 JSON 补全。响应侧策略、响应缓存、token 限制和成本估算都不适用，请求以零 token 用量完成。非 2xx 的 JSON 错误保持现有的错误路径，包括后端的消息。

回退候选的回答由 Router 写出，因此其 `Content-Type` 来自请求的 `response_format`，而不是候选的响应头：`audio/wav`、`audio/mpeg`、`audio/pcm`、`audio/ogg`、`audio/flac` 或 `audio/aac`，即客户端请求的同一格式。

请求文本检查（例如 PII 检测和脱敏）仍会运行，但只针对 `input`。`input` 是 Router 解码进请求、再编码回去的文本，因此脱敏改写会到达后端。`instructions`、`ref_text` 和其他字段按发送的原样转发，不做检查。

`stream: true` 和任何 `stream_format` 都会被拒绝。未知的顶层字段返回 `400`。具名字段，包括 vLLM-Omni 的扩展对象 `extra_params`，按发送的原样转发。Router 只改写 `model`。

内置的虚拟模型不声明这个协议。请把 `model` 指向一个具体的语音模型。原生 vLLM 不提供 `POST /v1/audio/speech`；内置目录在 `vllm-omni` 提供方上列出了该协议。

### Azure OpenAI 客户端 {#azure-openai-clients}

为 Azure OpenAI 构建的客户端可以把 Router 当作 Azure 资源来调用。deployment 形式的 Chat 路径从 URL 中获取模型名称；Responses 和 v1 Chat 路径从请求体中获取。无论哪种形式，配方入口都会选择一条路由，具体的模型名称则直接指定该模型。设置了监听器的 `api_keys` 时，Router 会用它们检查客户端的 `api-key` 请求头，并在派发给提供方之前移除该请求头。

```bash
curl -sS 'http://localhost:8899/openai/v1/chat/completions' \
  -H 'Content-Type: application/json' \
  -H 'api-key: YOUR-LISTENER-KEY' \
  -d '{"model":"vllm-sr/auto","messages":[{"role":"user","content":"Explain semantic routing in one paragraph."}]}'
```

对于 GitHub Copilot CLI，设置 `COPILOT_PROVIDER_TYPE=azure`，把 `COPILOT_PROVIDER_BASE_URL` 指向监听器，并把 `COPILOT_PROVIDER_WIRE_MODEL` 设为 Router 的模型名称。设置 `COPILOT_PROVIDER_WIRE_API=responses` 时，CLI 使用 `/openai/v1/responses`；设置了 `COPILOT_PROVIDER_AZURE_API_VERSION` 时使用 `/openai/responses`。受支持的 Chat 路径是 `/openai/v1/chat/completions` 和 deployment 路由。Router 会把 Copilot 在 Responses 轮次上的 `reasoning.summary` 换成[后端 API 的说法](../installation/protocol-compatibility#what-a-client-sees-of-the-reasoning)。

协议翻译仅限于路由器支持的字段。请求跨协议时，请检查 `x-vsr-trace` 的 `client_protocol` 和 `upstream_protocol` 成员，以及 `x-vsr-warnings` 响应头。

Chat Completions 接受助手消息和流式增量上的 OpenRouter `reasoning_details`。在返回响应、或在后续 Chat 请求中重放时，文本、摘要、加密和服务端工具调用块会保留其顺序、ID、格式、索引和签名。请把原始的块与工具结果一起发回；不要对它们做摘要或重新排序。非流式回复以 `reasoning_content` 携带纯推理文本。同格式的 Chat 流会透传提供方的增量并保留其字段名，对 OpenRouter 通常是 `reasoning`；由 Router 自己渲染的 Chat 流（例如缓存重放）使用 `reasoning_content`。在后续请求中，这些块优先，Router 不会再次转发 `reasoning` 或 `reasoning_content` 文本。类型相同且共享索引或 ID 的流片段会按顺序累积。同一索引下另一种类型的片段会开始一个新块，Gemini 模型为工具调用的加密签名就是这样做的。两种标识符都没有的块保持独立；Router 不会推断它们的身份。

Chat Completions 还接受助手消息的工具调用上的 `extra_content`，并在非流式和流式回复中返回它。Gemini 把思考签名放在其中，即 `extra_content.google.thought_signature`；如果签名没有随调用一起返回，Gemini 3 会拒绝该工具结果。请原样发回这个对象。如果客户端丢弃了它，或者使用没有该字段的 Responses 或 Messages，Router 会从会话中恢复它。该对象会发给 Gemini 模型以及发出该调用的模型。Gemini 模型是指 `gemini` 或 `vertex-ai` 提供方的模型、后端 id 中包含 `gemini` 的模型（例如经由网关），或在 `capabilities` 中列出 `thought_signatures` 的模型。其他模型收到的调用不含该对象；如果客户端发送了它，Router 会在 `x-vsr-warnings` 中报告这个被丢弃的字段。带有此类工具调用的 Responses 或 Messages 回复不会写入响应缓存，因为缓存命中会让另一个会话得到没有签名的调用。Router 会把会话的记录（其中也包括调用由哪个模型发出）在最后一次使用之后至少保留一天。此后，只有 Gemini 模型会收到客户端发回的对象。助手消息本身也可以携带 `extra_content`，Gemini 把文本回答的签名放在其中。Router 会按客户端发送的原样把它发回 Gemini 模型，对其他所有模型则去掉它并以同样方式报告。Gemini 并不强制要求这个签名，因此如果客户端丢弃了它，Router 不会恢复。

Responses 以推理条目上的 `encrypted_content` 单独携带它自己的加密推理状态，包括没有文本的条目。发送 `include: ["reasoning.encrypted_content"]` 来请求它。非流式回复和流都会原样保留该数据块；流会在终止输出中复用条目完成事件中的密文。Router 的 Responses 存储会为 `previous_response_id` 重放保留它。

在派发之前，Router 会为每个后端、回退和影子请求投影 Responses 推理。只有当模型池中的每个端点都具有提供方 `type: openai`，并且解析后的地址或配置的基础 URL 的主机恰好是 `api.openai.com` 或 `chatgpt.com`，或以 `.openai.azure.com` 结尾时，模型才算 OpenAI 托管的 Responses 目标。影子请求检查它唯一的端点。托管目标收到 `content: []` 的加密条目和该 include。对这些目标，未签名、只有明文的推理条目会被省略；签名的 thinking 仍受签名能力检查的约束。其他目标保持现有的明文行为，省略 Responses 数据块和 include，并给出翻译诊断。Looper、上下文恢复和记忆历史的内部 Chat 路径也会丢弃 Responses 数据块和 include。其他连续性格式在那里仍会失败关闭。Chat 和 Messages 客户端会省略 Responses 数据块，并给出推理连续性诊断。数据块的格式并不能证明其他账户或模型可以使用它。

对于 Messages 客户端，Router 会转换两种 `format` 为 `anthropic-claude-v1` 的 OpenRouter 推理块。带签名的 `reasoning.text` 会转换为 `thinking`，保留原文和签名。如果 Claude 只返回签名，客户端会收到 `thinking: ""`，Router 在为 OpenRouter 重建该块时会省略 `text`。`reasoning.encrypted` 会转换为 `redacted_thinking`，保留原始数据。非流式回复、流式回复和缓存重放都支持这种转换。流式回复会收集分片，直到出现回答、工具调用或本轮结束，以便在 `redacted_thinking` 块开始时发送完整数据。

请在返回工具结果时原样带回这些块。如果目标是 OpenRouter Chat，Router 会按原顺序重建推理块。Messages 没有对应字段，因此重建时会省略 OpenRouter 的 `id` 和 `index`。Router 会分别检查每个回退候选模型，只有模型池中所有端点的提供方均为 `openrouter` 时才会重建。影子请求只检查其目标端点。其他模型签名的推理块仍遵循已有的会话规则。

Messages 会丢弃其余 OpenRouter 推理块，Responses 会丢弃所有此类块。两者都保留用于展示的推理文本。非流式回复在 `x-vsr-warnings` 中以 `dropped;...;reasoning_details` 报告丢弃。流式回复在发现丢弃时已经发送响应头，因此 Router 只在 `llm_translation_lossy_total` 指标和 `translation_lossy` 调试日志中记录丢弃。

历史中含有这些类型化推理块的 Chat 请求无法发往 Responses 或 Messages 后端，会以 `unsupported_capability` 失败。除非 `candidate_requirements.capabilities` 为 `declared`，候选选择不会避开这些后端。Looper 决策和上下文压缩恢复以无法携带这些块的形式构建其内部调用，因此 Router 会拒绝这些调用，而不是在不带这些块的情况下发送它们。Looper 决策返回 400。被拒绝的恢复遵循插件的 `failure_mode`：`fail_closed` 返回 502，默认的 `fail_open` 返回不含其检索调用的原始回复。

Chat Completions 还接受非流式助手回复和流式增量上的 Mistral 结构化推理响应内容数组（`thinking` 和 `text` 块）。非流式回复和流都会把这些块规范化：对 Chat 客户端规范化为纯字符串的 `content` 和单独的 `reasoning_content`，对 Responses 和 Messages 客户端规范化为原生的推理和回答条目或块。不含 `thinking` 块的非流式内容数组仍会被拒绝，在 `messages[].content` 中重放 Mistral `thinking` 块的多轮客户端请求也不被接受。

## 路由错误 {#routing-errors}

当 Router 无法路由请求时，它会自己回答该请求，不调用任何后端。错误使用客户端的协议。在 OpenAI Chat Completions 和 Responses 错误中，`error.code` 是稳定的原因码，`error.message` 是简短的消息。除了预算和上下文长度错误，以及会指出客户端发送的模型的模型错误之外，消息不会指出任何模型、决策或请求内容：

```json
{"error":{"type":"invalid_request_error","code":"no_route","message":"no route matched the request","param":null}}
```

| 错误码 | 状态 | `error.type` | 含义 |
| --- | --- | --- | --- |
| `model_not_found` | 404 | `invalid_request_error` | 请求指定的模型在本 Router 的任何监听器上都不提供：既不是入口名称、提供方模型，也不是 LoRA 适配器。消息与 OpenAI 的相同，即 ``The model `x` does not exist or you do not have access to it.``，OpenAI SDK 会把它读作未知模型。Anthropic Messages 客户端收到 `not_found_error`。 |
| `model_not_allowed` | 403 | `permission_error` | 监听器的[模型允许列表](../installation/gateway-modes#model-allow-list)不包含 Router 在其他监听器上提供的某个模型。消息会指出该模型。 |
| `no_route` | 400 | `invalid_request_error` | 没有匹配的决策，也没有适用的默认模型。配置了 `providers.defaults.model` 时，配方入口会回退到它。Looper 入口遵循同样的配方规则；它们的名称不会选择算法。 |
| `context_length_exceeded` | 400 | `invalid_request_error` | Router 的计数表明请求超出了每个可能为其提供服务的模型的 `context_window_size` 附近的容差带（使用模型自身的分词器时为 3%，使用代理分词器时为 30%）：要么在信号旁、针对请求能到达的每个模型（这会取消仍在运行的信号），要么在决策之后、针对其候选。`param` 为 `messages`，消息与 OpenAI 的一样给出最宽的窗口和请求的估算计数：`This model's maximum context length is 1048576 tokens. However, your request has an estimated 1100000 input tokens. Please reduce the length of the input.` Anthropic Messages 客户端收到 `prompt is too long: 1100000 tokens > 1048576 maximum`。工具循环超出[它所保持的模型](../tutorials/learning/protection#guards)的窗口时，也会收到该错误，其中给出该模型的窗口，即使决策还列出了窗口更大的模型。参见[上下文窗口检查](../installation/model-configuration#check-prompts-against-the-context-window)。[请求预算检查](#request-budget-errors)也会回答同一错误码。 |
| `max_output_tokens_exceeded` | 400 | `invalid_request_error` | 请求的输出超过配置的模型上限。参见[请求预算错误](#request-budget-errors)。 |
| `overloaded` | 429 | `rate_limit_error` | 由于决策模型过载，无法读取请求的防护规则，且 `global.model_catalog.on_signal_overload` 为 `retry`。要么只有在过载时失败关闭的规则拒绝该请求，要么一条无法读取的规则会拒绝它，即使这条规则是失败开放的。Anthropic Messages 客户端收到 `529` 和 `overloaded_error`。响应带有 `Retry-After` 和 `x-vsr-warnings: guard_overloaded`。参见[决策模型过载时](../system-one/deploy/performance#when-the-decision-model-is-overloaded)。 |
| `decision_unresolved` | 503 | `server_error` | 由于决策所需的某个信号不可用，且其 `rules.on_unknown` 为 `fail_request`，该决策无法被评估。`x-vsr-trace` 的 `on_unknown` 成员会指出该决策。 |
| `no_eligible_model` | 503 | `server_error` | 选择策略拒绝了匹配决策的每个候选模型。 |
| `image_route_required` | 400 | `invalid_request_error` | [Images API](#images-api) 请求没有到达任何输出为图像的决策。 |
| `image_generation_forbidden` | 400 | `invalid_request_error` | 匹配的决策以生成的图像作答，而请求的 `tool_choice` 为 `none`。 |
| `tool_selection_failed` | 503 | `server_error` | 匹配决策的[工具选择](../tutorials/plugin/tools.md#selection)失败或超时，且其 `select.on_error` 为 `fail`。 |
| `budget_exceeded` | 429 | `rate_limit_error` | [支出预算](../tutorials/global/api-and-observability.md#spend-budgets)不足以覆盖调用的估算成本，或者已经用完。消息给出预算及其上限、它当前还能留给这次调用的金额（与 `x-vsr-budget-scope` 和 `x-vsr-budget-remaining` 一致），然后是预算已花费的金额、进行中的调用所持有的金额，以及这次调用的估算。当预算已花费的金额没有留下空间时，消息以 `out of budget` 开头，回复带有 `x-should-retry: false`，用户预算还带有直到其窗口重新开始的 `Retry-After`；此时在 Responses API 上 `error.type` 为 `usage_limit_reached` 并带有 `resets_at`，在 Messages API 上回复带有 `anthropic-ratelimit-unified-overage-disabled-reason: budget_exceeded`。当只是进行中的调用占用了空间时，回复会以 `Retry-After: 5` 和 `x-should-retry: true` 请求重试。 |
| `budget_unpriced` | 403 | `permission_error` | 所选模型在支出预算的币种中没有价格，且 `budgets.unpriced` 为 `refuse`。回复带有 `x-should-retry: false`。 |

Router 以 `WARN` 级别记录每一种此类失败，记在请求的 `x-request-id` 下，带有错误码和它自己的原因：请求指定的模型、它到达的配方和决策，以及错误。Anthropic Messages 客户端在 Anthropic 的错误封装中收到同样的状态和消息，该封装没有错误码字段。

当路由决策处理超过其截止时间时，Router 返回 `504`、`request_timeout` 和消息 `request timed out`。如果连接仍允许响应，被取消的决策返回 `500`、`request_canceled` 和消息 `request canceled`。两者在 OpenAI Chat Completions 和 Responses 中都使用 `server_error`。Anthropic Messages 对截止时间使用 `timeout_error`，对取消使用 `api_error`。已断开的客户端可能收不到任何响应。

Router 生成的即时响应保留 Envoy 支持的 HTTP 状态码。不受支持或无效的状态码回退为 `500`；绝不会有意以成功状态发送错误体。

## 请求预算错误 {#request-budget-errors}

设置 `candidate_requirements.context: known_limits` 时，Router 会把估算的输入加上有效的输出额度，与候选配置的上限进行比较。当完整估算留下的候选少于决策所需时，Router 会在去掉估算中为结构化数据和媒体预留的部分后再次检查，并保留按该计数放得下的候选。如果所有候选仍然只是没有通过预算检查，它会返回 HTTP 400：

| 错误码 | 含义 |
| --- | --- |
| `context_length_exceeded` | 准备好的输入和请求的输出放不下。 |
| `max_output_tokens_exceeded` | 请求的输出超过配置的模型上限。 |

Anthropic 的错误信封没有错误码字段，因此 `context_length_exceeded` 在那里的消息以 `prompt is too long:` 开头，智能体见到这几个词就会压缩对话。

在派发之前，路由器会检查准备好的输入是否在所选模型的窗口中给回答留出空间，并[降低](../installation/model-configuration#check-prompts-against-the-context-window)窗口在输入之外容纳不下的输出上限。自动输出使用脱敏之后的最终 vLLM 渲染结果。确认的溢出可以按选择器的排序，在同一决策中选择另一个合格的模型。固定的模型保持固定。处于本地分词器不确定性容差带附近时，由后端决定请求是否放得下。

缺少能力、上限未知、选择证据不可用以及混合失败，都保留其选择错误行为，即 `no_eligible_model`。预算检查本身不会截断请求；在合适时，请选择启用[上下文压缩](../tutorials/plugin/context.md#compression-and-budget)。

这些计数都是估算值。后端仍可能拒绝请求。其 HTTP 状态会被保留，`4xx` 错误以客户端的错误格式、用 Router 的术语到达客户端：

- **超出窗口。** 对超出后端窗口的提示词或输出上限的拒绝，会得到 `context_length_exceeded`：vLLM 的 `param: input_tokens`、它的 `'max_tokens' or 'max_completion_tokens' is too large` 和 `max_completion_tokens=... cannot be greater than max_model_len=...` 错误、关于上下文长度、窗口或大小的消息，或者 Anthropic 的 `prompt is too long`。
- **其他拒绝。** 其他任何 `400` 都会得到 `invalid_request`。其他 `4xx` 保留后端的错误码，但 vLLM 的整数状态除外，它会变成 Router 对应该状态的错误码，例如 `not_found`。`5xx` 原样传递。
- **客户端的名称。** `param` 和消息使用客户端发送的成员名：输出上限为 `max_tokens`、`max_completion_tokens` 或 `max_output_tokens`（尽管 Router 发给 Chat 后端的是 `max_completion_tokens`），提示词为 `messages` 或 `input`。消息保留后端的数字，去掉它自己的设置名（例如 `max_model_len`）以及 vLLM 的 `(parameter=..., value=...)` 后缀。

向窗口为 262,144 个 token 的模型发送 `max_tokens: 5000000` 的 Chat 请求，会得到：

```json
{"error":{"type":"invalid_request_error","code":"context_length_exceeded","message":"max_tokens is too large: 5000000. This model's maximum context length is 262144 tokens, and your request has 12 input tokens. Please request fewer output tokens.","param":"max_tokens"}}
```

在生成之前被拒绝的流式请求会收到同样的非 2xx JSON 错误，而不是成功的 SSE 流。启用 Replay 时，它会记录失败的状态和响应体；Router 的预算拒绝使用 `terminal_reason: request_budget_exceeded`。

## 路由回放 {#router-replay}

Router Replay 记录路由决策和选定的请求生命周期数据。它对调试、评估和 Router Learning 很有用，但仅仅读取记录并不会改变路由。

没有 `router_replay` 插件时，Replay 会把每个请求的路由数据（不含任何请求或响应文本）记录到 `file` 存储中，该存储会[在重启之后保留记录](../tutorials/plugin/router-replay#keep-records-across-restarts)。`global.plugins` 中的 `router_replay` 插件会替换这个默认值，`enabled: false` 会关闭 Replay：

```yaml
global:
  plugins:
    - type: router_replay
      configuration:
        enabled: false
```

`memory` 后端适合本地查看。当保留文本的记录必须在进程重启后保留时，请使用配置好的持久化后端，并根据所采集的数据设置合适的保留期限。

Replay 查询发往管理 API：

```bash
curl -sS 'http://localhost:8080/api/v1/observability/replays?limit=20' \
  -H "Authorization: Bearer ${VSR_MGMT_TOKEN}"
```

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| `GET` | `/api/v1/observability/replays` | 列出和过滤记录 |
| `GET` | `/api/v1/observability/replays/{id}` | 读取一条记录 |
| `GET` | `/api/v1/observability/replays/aggregate` | 聚合路由和成本元数据 |
| `GET` | `/api/v1/observability/replays/trajectory?session_id=...&recipe=...` | 重建一个配方的会话轨迹 |
| `GET` | `/api/v1/observability/replays/runs` | 列出 agent 运行，每个会话一条摘要 |
| `GET` | `/api/v1/observability/replays/run?session_id=...` | 以其 agent 和调用构成的树读取一次 agent 运行 |
| `GET` | `/api/v1/observability/replays/models` | 列出配置的模型，以及 Dashboard **Requests** 页面为每个模型显示的标签，任意两个都不相同 |

运行列表接受列表的过滤条件、`limit` 和 `offset`，并读取一个时间窗口：`since` 是从现在往回的窗口（`24h`、`90m`、`7d`，最长到保留期限），或一个 RFC 3339 时间，按分钟读作回溯到该时间的窗口；默认为 `24h`。每次响应都来自该窗口最近一次完成的扫描，扫描超过 30 秒后 Router 会在后台刷新，因此只有在还没有人读过该窗口时，读取才需要等待；`refreshed_at` 表示该次扫描完成的时间，`since` 表示其窗口的起点。一次运行会读取其会话的每个配方，并来自 Router 对该会话最近一次的读取，以同样方式刷新，带有自己的 `refreshed_at`。对每次调用的工具轨迹，运行只读取该调用为对话新增的部分，因此长会话的运行也能很快读取。两种响应参见 [Agent 运行](../tutorials/plugin/router-replay)，标签参见[模型标签](../tutorials/plugin/router-replay)。

列表和聚合请求接受 `recipe`、`decision`、`model`、`session_id`、`turn_id`、`cache_status` 和 `search` 等过滤条件，对于 agent 审批评审，还接受 `request_kind=codex_approval_review`、`review_status`、`review_outcome` 和 `review_risk`。`turn_id` 匹配记录的 `turn_id` 或 `parent_turn_id`：即一个 Codex 轮次发出的调用，以及它启动的审批评审和子代理调用。`has_session=true` 保留属于某个会话的记录，即运行列表合并为 agent 运行的那些记录，因此合计值可以恰好涵盖会话视图列出的内容。`since` 保留时间等于或晚于某个 RFC 3339 时间戳（例如 `2026-11-15T15:00:00Z`，偏移量中的 `+` 请写作 `%2B`）的记录，因此列表和聚合覆盖同一个时间窗口；[`vllm-sr usage`](../tutorials/plugin/router-replay) 就是这样读取两者的。分页使用 `limit` 和 `offset`；`limit` 上限为 100。`showDetails=true` 会请求较大的正文字段，因此只在需要这些字段时使用。评审记录和聚合中的 `reviews` 摘要，参见 [Agent 审批评审](../tutorials/plugin/router-replay)。

`harness` 保留由其列出的 harness（以逗号分隔）发送的记录：`claude_code`、`codex`、`opencode`、`deepseek_harness`、`cursor`、`openclaw`，以及表示没有 harness 发送的请求（例如直接调用 API 的脚本）的 `api_client`；记录的 harness 是其 `agent.harness`，参见 [Agent 运行](../tutorials/plugin/router-replay)。列表响应携带 `harness_counts`，即其他所有过滤条件选中的记录按 harness 的计数，例如 `{"api_client": 51234, "claude_code": 1820, "codex": 977}`，因此只显示某一个 harness 记录的页面仍能显示每个 harness 发送了多少。

带有 `since` 时，聚合还接受 `interval`，即至少为 `1m` 的时长（例如 `5m` 或 `1h`），它把时间窗口划分为最多 1,000 个区间。此时响应携带 `traffic`：`since`、`interval_seconds`、窗口内已完成请求的 `latency_p50_ms` 和 `latency_p95_ms`（窗口较繁忙时根据 1,024 个样本估算），以及从 `since` 到现在、从早到晚排列、包含空区间的 `buckets`。每个 bucket 带有其 `start`、`requests`、`cached` 和 `failed`（失败或中止）计数，其已完成请求的 `latency_p50_ms` 和 `latency_p95_ms`（没有已完成请求时缺失，区间较繁忙时根据 256 个样本估算），以及 `cost`，即其按币种的花费，结构与 `by_currency` 相同。不带 `interval` 时，响应不变。

聚合和运行列表读取全部保留的历史。Router 对每种过滤条件组合只扫描一次来作答，在扫描期间到达的请求共享这次扫描，并把答案保留 30 秒，因此在此期间写入的记录从下一次扫描开始计入。读取会在其客户端断开时停止，最长持续 25 秒。PostgreSQL 存储自己应用过滤条件，因此带过滤条件的聚合（例如一个 `since` 窗口）只读取它计入的记录。

轨迹查询使用精确的配方名称。只有当会话的记录属于同一个配方时，才支持省略 `recipe`；有歧义的会话返回 `400`。显式的空 `recipe=` 选择较早的、没有范围的记录。响应包含每个请求的路由、耗时和生命周期，包括同一轮次索引上的多个请求。

当有显式的对话身份时，记录、轨迹路由和消息会包含 `conversation_id`。消息按对话和轮次分组，因此一个会话中的不同对话可以各自从第零轮开始。Dashboard 的 **Requests** 页面会显示它们的边界和完整 ID。记录和轨迹路由还携带 Codex 请求的 `turn_id` 和 `parent_turn_id`；参见 [Agent 轮次](../tutorials/plugin/router-replay)。

Dashboard 的 **Requests** 页面把这些路由与记录的信号、投影、候选分数和会话切换原因一起显示。在 `observe` 模式下，候选和保持的解释描述的是防护本会做的事；所选模型和路由历史仍描述实际的派发。防护的 `candidate_models` 独立于分数列出合格的模型；未记录的分数显示为 `—`，而记录的零值仍为零。缺失的身份或证据会明确显示。Replay 采集使用 `global.services.router_replay` 的默认值，并由所选决策的 `router_replay` 插件覆盖。没有选中决策的被拒绝请求，使用全局默认值，再叠加其配方自己的插件。`prompt_capture` 决定记录在路由证据之外还保留什么：默认的 `none` 不保留任何请求或响应文本；`raw` 保留采集开关允许的文本；`verified` 在配方的 PII 规则判定提示词干净时只保留提示词，在检测到个人数据或 PII 证据不可用时则不保留。`capture_personal_data` 是它已弃用的形式：`false` 加载为 `verified`，`true` 加载为 `raw`。

只有在 `prompt_capture: raw` 下设置 `capture_tool_results: true` 时，才会存储客户端工具结果。此时 `client_tool_result` 步骤在 `output` 中携带结果文本，`content_redacted: false`，截断到 `max_tool_trace_bytes`，被截断时标记 `truncated`；轨迹中的工具消息以 `content` 携带它，并带有 `content_truncated`。否则，该步骤只保留其调用 ID 和 `status`。没有 `replay.detail` 权限时，无论哪种情况，输出、请求体和轨迹内容都以脱敏形式返回。

`capture_request_body: false` 会在整条记录中省略请求文本：请求体、`prompt`、`tool_definitions`，以及 `tool_trace` 中每个请求步骤的文本、参数和结果。`capture_response_body: false` 对响应体、响应步骤、`hallucination_spans` 以及回退结果的 `execution_record` 中的提供方回复做同样的处理，其中每次失败的尝试保留其状态码和一个固定的原因。这些步骤保留其类型、工具名称、调用 ID 和状态。被省略的文本是缺失的，而不是标记为 `content_redacted`；后者仍用于标记对读者角色隐藏的内容，以及 `capture_tool_results` 排除的工具结果。`max_tool_trace_bytes` 也会截断步骤文本，此时轨迹中的用户和助手消息会带有 `content_truncated`。没有任何层设置它时，每个字段保留 65,536 字节（64 KiB），步骤的 `raw_arguments` 和 `raw_output` 也包括在内，被截断时带有 `raw_truncated: true`；此时 `max_tool_trace_total_bytes`（262,144 字节，即 256 KiB）限制所有步骤的总量：最早的步骤会被丢弃，`tool_trace` 带有 `steps_truncated: true` 和 `dropped_step_count`，与 `max_tool_trace_steps` 相同。

`prompt` 会在 UTF-8 字符边界处截断到其上限：`max_prompt_bytes`；没有层设置 `max_prompt_bytes` 时为某个层设置的 `max_tool_trace_bytes`；两者都没有设置时为 65,536 字节（64 KiB）；`max_prompt_bytes: 0` 保留完整的提示词。被截断的记录带有 `prompt_truncated: true`，并在 `prompt_original_bytes` 中给出完整提示词的大小，在 `prompt_original_sha256` 中给出其 SHA-256。对于没有 `replay.detail` 权限的调用方，该哈希会与提示词一起被脱敏。

每个 Replay 读取路由都应用同样的脱敏。没有 `replay.detail` 权限时，轨迹 `routes` 返回空的 `selection_reasoning` 和 `session_reason`，与记录的 `route_diagnostics` 相同。

### 按配置费率的成本估算 {#configured-rate-cost-estimates}

Dashboard 的 **Requests** 页面使用记录的 token 用量，以及配置的输入、缓存输入、缓存写入和输出费率。这些是估算值，而不是发票或 GPU 运行成本；不包括基础设施费用和计费调整。提供方报告了自身收费的调用，改按该收费记录。

| 字段 | 含义 |
| --- | --- |
| `actual_cost` | 调用的成本：提供方的用量报告了它自身的收费时为该收费，否则为所选模型针对记录的用量的估算（`cost_accounting.cost_source`）。 |
| `baseline_cost` | 基线模型针对同样用量的估算：请求的 `router_replay` 插件设置了 `cost_baseline_model` 时为该模型，否则为所选配方模型池中同币种的最高估算。 |
| `baseline_model` | 用于该比较的模型。成本相同时按模型名称排序。 |
| `cost_savings` | 基线估算与实际估算之差。基线更便宜时为负值。 |
| `currency` | 记录的估算所用的币种；不做汇率换算。 |
| `cost_accounting` | 这些数字的来源，以及它们没有包含的内容（见下文）。 |

`cost_accounting` 为每条新记录标注：

| 字段 | 含义 |
| --- | --- |
| `pricing_source` | 使用模型的 `providers.models[].pricing` 时为 `configured`；没有设置、而内置目录为该模型的提供方列出了价格时为 `catalog_list_price`。目录价格是估算值。 |
| `cost_source` | 当 `actual_cost` 是提供方为该调用收取的费用（按其用量中 `total_cost` 的报告，以模型的定价币种读取；模型没有定价时为 USD）时为 `billed`；当它是记录的用量按模型费率计价的结果时为 `priced`。响应缓存命中没有发出调用，因此没有该字段。 |
| `caller_login` | 模型的后端使用客户端自己的登录凭据（`auth.credential: caller`）。其成本是这些 token 按 API 价格计算的费用，而不是客户端套餐实际收取的费用。 |
| `unpriced_reason` | 缺少 `actual_cost` 的原因：`no_usage`、`pricing_not_configured`，或者对于 Looper 跳转自己的记录为 `counted_in_parent`。 |
| `partial_usage` | 该用量是流在被其客户端或后端截断之前报告的用量：提示词是完整的（与 Anthropic 在 `message_start` 中的计数一致），输出只计到流已经计入的部分。`actual_cost` 按这么多计价，该记录在 `summary.coverage` 和运行视图中计为已计价，支出预算按这个价格计费（`settlement: partial_usage`）。结束之前没有报告任何用量的流（OpenAI 流最后才发送用量）不保留任何用量。 |
| `baseline_source` | `configured_model`、`recipe_most_expensive`（默认），或者对于直接请求为 `selected_model`。 |
| `baseline_unavailable` | 已计价的记录没有基线的原因：`pricing_not_configured` 或 `currency_mismatch`。无法使用的已配置基线永远不会回退到默认值。 |
| `router_calls` | Router 为回答该请求自己发出的模型调用，按任务 `kind` 和 `model` 列出条目。 |
| `budget` | 请求最紧的[支出预算](../tutorials/global/api-and-observability.md#spend-budgets)：其 `scope`（`run` 或 `user/<name>`）、`currency`、`limit`、请求之后它的 `remaining`、调用预留的 `estimate`、请求连同其 Router 调用被计费的 `charged`（Looper 请求包含其运行的每次调用，跳转只包含它自己的调用），以及 `settlement`：`usage`；`partial_usage` 表示被截断的流按它报告的用量计费（见上文的 `partial_usage`）；`estimate` 表示没有可计价用量的回复；`released` 表示没有提供方作答。被拒绝的请求只按其 Router 调用的成本计入 `charged`，这些调用没有成本时则没有 `charged`。`unpriced_calls` 统计没有价格、因而没有花费的调用。 |

Looper 请求的成本就是其调用的成本，因此其记录没有 `actual_cost`，而有一个类型为 `looper` 的 `router_calls` 条目：`calls`、请求的 `prompt_tokens` 和 `completion_tokens`、有价格的调用的 `cost` 和 `currency`，以及其他调用的 `unpriced_calls` 和 `unpriced_reasons`。当调用的模型没有价格、没有报告用量或用量不完整、币种与第一次已计价调用不同，或者没有任何尝试追踪保留它时（`attempt_not_traced`：超出追踪上限 100 次调用或 64 KiB 的调用），该调用为未计价。每种 Looper 算法都会追踪其调用，因此每次调用都按其自身模型的费率计价。未计价的调用永远不会被当作免费。被[支出预算](../tutorials/global/api-and-observability.md#spend-budgets)拒绝的尝试没有到达任何模型：其追踪原因为 `budget_exceeded` 或 `budget_unpriced`，并且不计入 `calls`。

请求范围内的运行时调用也会出现在这里：原生问题和选择的 `decision_model`、远程 System One 交互的 `systemone`，以及其他模型任务的 `embeddings`、`classify` 或 `rerank`。这些条目包含 `model`、输入（`prompt_tokens`）和输出（`completion_tokens`）用量。每个已派发的任务只计一次，包括融合的任务；结果缓存命中、启动、预热和后台工作不会增加请求花费。没有部署作答的调用（其连接在任何回复之前失败、被重置或超时）不计费并被省略，与没有提供方作答的请求被排除在已计价和未计价计数之外（`unanswered_records`）的方式相同。随失败的决策一起返回的用量会被保留。聚合的路由器调用花费和覆盖率包括这些调用，即使请求失败也是如此。聚合的节省会扣除为其所比较的已完成请求发出的调用（见下文）；记录自身的 `cost_savings` 仍只是模型之间的比较。

部署定价为 `global.model_catalog.deployments.<name>.pricing`，使用与提供方模型定价相同的每百万 token 费率。显式的块优先（空块表示零费率）；否则部署的 `model` 可以指定一个已定价的提供方模型，两者都没有的 `model_runtime` 部署不产生成本。币种默认为 USD。没有用量或费率的调用分别带有 `no_usage` 或 `pricing_not_configured`。这些按 token 费率的估算不衡量本地计算成本。

默认基线涵盖配方在其所有决策中的模型：模型引用、显式的候选迭代模型和路由目标。允许的默认模型回退只对能使用它的决策计入；辅助的规划器和评判器不会扩大模型池。其他配方、未定价的模型和不同的币种都被排除。没有配方的直接请求与自身比较。不会重新评估备选模型的资格和分词；这是费率比较，而不是另一次推理。

缺失的用量、价格、币种或基线保持未知，并在 Dashboard 的 **Requests** 页面上显示原因。显式配置的免费费率保持为零。缓存命中没有额外的模型推理成本；不包括缓存存储和查找的成本。已有的记录保留其采集时的价格和基线。**Price not recorded** 表示历史记录没有价格；今天配置费率不会回填它。

### 提供方提示词缓存明细 {#provider-prompt-cache-breakdown}

新的 Replay 记录在列表和详情 API 中都提供 `provider_cache`。Dashboard 的 **Requests** 页面在 **Provider Prompt Cache** 下显示它，与 Router 响应缓存命中和模型路由节省分开。

`uncached_input`、`cache_read`、`cache_write` 和 `output` 中的每一项都包含 `tokens`、`provenance`，以及以记录的币种表示的可选 `cost`。`cache_write_5m` 和 `cache_write_1h` 保留可用的保留档位证据；它们的成本已经包含在 `cache_write.cost` 中，不能再次相加。对于完整的用量，四个主要组成部分的成本之和等于 `actual_cost`。

`state` 为 `complete`、`partial`、`unavailable` 或 `invalid`。来源信息保留 `authoritative`、`derived`、`estimated` 和 `unknown` 证据。缺失的 token 和成本保持缺失；显式报告或计价的零值仍为零。估算的用量不用于计算缓存节省。缺少价格不会抹去 token 证据，历史记录也不会重新计价。

在用量完整且配置了价格时：

- `no_cache_cost` 把全部输入按**所选模型的标准输入费率**计价，再加上记录的输出按该模型的输出费率计价。
- `cache_savings = no_cache_cost - actual_cost`。当缓存写入的溢价超过缓存读取的节省时，它可能为负值。
- 已有的 `baseline_cost` 和 `cost_savings` 继续使用观测到的缓存用量比较模型选择。它们是不同的反事实比较，而不是额外的提供方缓存节省。

例如，10 个未缓存输入、10 个缓存读取、30 个五分钟写入、50 个一小时写入和 2 个输出 token，按每百万 2、1、4、8 和 10 的费率计算，成本为 `0.00057`。同一模型不使用缓存的成本为 `0.00022`，因此提供方缓存节省为 `-0.00035`。输入合计仍为 100；各档位的计数划分了 80 个缓存写入 token。

部分、不可用或无效的用量不会产生不使用缓存的估算或缓存节省。Router 响应缓存命中不会发出新的提供方请求，因此其记录没有 `provider_cache`；**Requests** 页面会单独标识它，而不是把重放的提供方用量显示为新的提供方节省。

聚合使用 `summary.by_currency`，这是一个排序后的数组，每个币种包含 `currency`、`total_saved`、`gross_saved`、`netted_router_call_spend`、`baseline_spend`、`actual_spend`、`router_call_spend`、`total_spend` 和 `cost_record_count`。只有一个币种时，扁平的摘要字段与该组一致。有多个币种时，扁平的 `currency` 被省略，扁平的金额为零占位值：请使用 `by_currency`，而不是这些占位值。不存在跨币种的合计。

`gross_saved`、`baseline_spend` 和 `actual_spend` 涵盖 `cost_record_count` 条已完成、并与基线比较过的记录。`gross_saved` 为 `baseline_spend - actual_spend`，即仅模型选择带来的节省。Dashboard 显示的节省 `total_saved` 扣除了 Router 为这些记录自己发出的调用：`total_saved = gross_saved - netted_router_call_spend`。例如，某个请求所选模型的成本为 `0.00010`，基线为 `0.00100`，毛节省为 `0.00090`；为它发出的一次计价为 `0.00012` 的 System One 调用使净节省为 `0.00078`。

被比较记录的每种 `router_calls` 类型都会被扣除，`coverage.netted_router_calls` 按类型统计它们。Looper 请求永远不会与基线比较，因为它没有所选模型的成本：它的调用就是它的回答，留在 `router_call_spend` 中。发往 `review_model` 或 `memory_model` 入口的 Codex 审批评审和记忆请求不是 Router 调用：它们由客户端发送，每一个都是一条与基线比较的记录，与其他任何请求相同。带有没有价格（或以其他币种计价）的 Router 调用的记录，会被排除在毛节省和净节省之外，并计入 `coverage.net_unavailable`：未知的成本永远不会按零扣除。按零费率计价的调用按零扣除。

`total_spend` 加总每一笔已计价的成本，无论有没有基线，包括 `router_call_spend`，即 Router 自己发出的已计价调用。失败或尚未结束的请求仍会计入它已付费的调用，例如之后失败的升级中的各次尝试。`excluded_record_count` 包括未完成的请求，以及缺少节省比较所需数据的记录；它并不意味着每个被排除的请求都缺少定价。

`summary.coverage` 说明这些金额遗漏了多少：

| 字段 | 含义 |
| --- | --- |
| `priced_records` | 每一笔成本都有价格的记录。 |
| `partly_priced_records` | 部分成本有价格的记录，例如带有未计价调用的 Looper 请求。 |
| `unpriced_records` | 完全没有价格的记录。 |
| `unpriced_reasons` | 部分计价和未计价的记录，按其第一个缺失价格的原因分类，例如 `pricing_not_configured`、`no_usage`；`not_completed` 表示在提供方作答之后失败或尚未结束的请求，除非 Router 拒绝了某次已计价调用的回答，或者它是用量已计价的被截断流（`cost_accounting.partial_usage`），否则这类请求永远不会完全计价；`price_not_recorded` 表示在 Router 记录原因之前写入的记录。 |
| `looper_hop_records` | Looper 跳转的记录，不计入上面三项计数，因为发出每次跳转的请求的记录已经计入了其调用。 |
| `refused_records` | `disposition` 为 `refused` 的记录：在任何模型作答之前由 Router 自己拒绝的请求，例如拦截（包括流在其 `200` 之下作为错误事件携带的拦截）、Router 写出的 `4xx` 或支出预算的拒绝，不计入上面三项计数，因为它们没有成本。 |
| `unanswered_records` | `disposition` 为 `unanswered` 的记录，即没有提供方作答的请求：上游连接在任何响应之前失败、被重置或超时（`terminal_reason` 为 `upstream_reset`、`upstream_connect_failure`、`upstream_timeout` 等，且没有用量），不计入上面三项计数，因为没有产生任何费用。提供方自己的错误回复（`upstream_error_response`），以及在其 `200` 开始之后被截断的流，都得到了响应，仍为未计价。 |
| `list_price_records` | 费率为目录价格的已计价记录。 |
| `caller_login_records` | 使用客户端自己的登录凭据提供服务的记录，无论是否计价。 |
| `router_calls`、`unpriced_router_calls` | Router 自己发出的调用，以及其中没有价格的数量。没有部署作答的调用不计入。 |
| `baseline_sources` | 与基线比较过的记录，按 `baseline_source` 分类（较早的记录为 `unrecorded`）。 |
| `baseline_unavailable` | 没有基线的已计价已完成记录，按原因分类。 |
| `netted_router_calls` | 从节省中扣除的 Router 调用，按 `kind` 分类。 |
| `net_unavailable` | 有基线、但因其发出的某次 Router 调用在其币种中没有价格而被排除在节省之外的记录，按第一次此类调用的原因分类，例如 `pricing_not_configured`、`no_usage` 或 `currency_mismatch`。 |

### 提供方提示词缓存的净节省 {#net-provider-prompt-cache-saving}

聚合中的 `provider_cache` 对匹配请求过滤条件的记录，汇总同一模型不使用缓存的比较：

| 字段 | 含义 |
| --- | --- |
| `no_cache_spend` | `provider_cache.no_cache_cost` 之和。 |
| `actual_spend` | 同一组记录的实际提供方成本之和。 |
| `net_savings` | `no_cache_spend - actual_spend`。 |
| `priced_records` | 计入合计的记录。 |
| `excluded_records` | 匹配但未计入合计的记录。 |

只包含已结算的记录：已完成、不是由 Router 响应缓存提供、用量为 `complete`，并且采集到了不使用缓存的成本。合计不是把每个请求的节省截断到零之后再相加。缓存写入成本高于其缓存读取节省的请求会降低 `net_savings`，合计可能为负。例如，一个节省 `0.00009` 的请求和另一个损失 `0.00035` 的请求，净节省为 `-0.00026`，而不是 `0.00009`。成本是每条记录结算时采集的价格；记录不会按今天的费率重新计价。

`by_currency`、`currency` 和扁平金额遵循与 `summary` 相同的规则。`by_decision` 和 `by_selected_model` 按决策或模型以及币种拆分合计，不做前 N 截断，因此每个币种的条目加起来等于其合计。

启用 bearer 认证时，回放调用方需要 `replay.read`。除非主体还拥有 `replay.detail`，提示词、响应、工具和其他敏感细节都保持脱敏。即使 API 通常返回脱敏视图，也应把回放存储视为可能敏感的数据。

Replay 生命周期取值描述记录器观察到的情况：

- `in_progress`：尚未记录任何终止响应帧。
- `completed`：响应正常结束。
- `failed`：Router 拒绝了请求、Router 失败，或上游响应失败。记录保留客户端收到的状态，`terminal_reason` 说明原因，如下表所示。
- `aborted`：流在没有有效终止帧的情况下结束，例如在断开连接或超时之后，或者在 Envoy 之后，出现了 Router 永远看不到的 Envoy 自己的本地回复之后。

列表和记录端点返回的每条已结算记录都带有其 `disposition`，聚合的计数、运行视图的拦截标记、`vllm-sr usage` 和 Codex 插件都会读取它：`refused` 表示在任何模型作答之前由 Router 自己拒绝的请求（`terminal_reason` 为 `request_rejected` 或支出预算、拦截了它或以快速响应作答的防护，或者 Router 写出的、原因不是 `upstream_` 开头的 `4xx`），`unanswered` 表示没有提供方作答，其他情况为 `answered`，包括提供方自己的错误回复。进行中的记录没有该字段。Router 在提供记录时读取它；存储不保存它。

仅有 HTTP `200` 响应头并不会使流式记录成为 `completed`。到达终止帧的流会成为 `completed`，即使记录无法保留其回答，例如全部是客户端要求省略的 thinking 的回答。

| `failed` 记录的 `terminal_reason` | 何时出现 |
| --- | --- |
| `request_rejected` | Router 在路由请求之后以 `4xx` 拒绝了它：要么在把请求发给后端之前，例如所选模型的线路格式缺少某种能力，或者 `fast_response` 设置了 `block: true`；要么代替回答，例如 `response_guard` 拦截。流的拒绝（无论是被保持的流还是 Looper 回答的流）作为其错误事件到达，并保留 `200`。防护过载是客户端会重试的拒绝，无论是 `429` 还是 `529`；需要请求中不携带的委托凭据的回退候选也是如此。 |
| `request_budget_exceeded` | 请求不符合任何候选的[请求预算](#request-budget-errors)。 |
| `budget_exceeded`、`budget_unpriced` | [支出预算](../tutorials/global/api-and-observability.md#spend-budgets)在调用发出之前拒绝了它。 |
| `request_processing_failed` | Router 在路由之后失败。它以自己的 `5xx` 作答，例如 RAG 检索失败、失败关闭的上下文压缩、无法提供的缓存回答、无法编码的快速响应或失败的上下文恢复后续调用；或者请求因内部错误而失败。在独立模式下，此类错误的记录保留网关的 `500`。在 Envoy 之后，由 ext_proc 过滤器的 `failure_mode_allow` 决定客户端收到什么，因此记录没有状态。 |
| `upstream_invalid_response` | Router 无法读取或传递上游的回答，例如被截断的响应体，或者没有输出、而其停止原因也无法解释这一点的回答（以无话可说结束其轮次的回答是空补全；参见[空回答](../installation/protocol-compatibility#empty-answers)），于是以 `502` 代替上游的 `200` 作答，对于后端以单个响应体而不是流作答的流式客户端也是如此。在独立模式下，这包括后端在其声明的长度之前就关闭的响应体；在 Envoy 之后，Envoy 会在 Router 读取之前以自己的 `502` 回答这样的响应体，因此该记录以 `aborted` 结束。读到结尾、但无法从中重建回答的被保持流，也以这种方式结束，并保留其 `200`。 |
| `upstream_error_response` | 上游以错误状态作答，或者其流携带了错误事件，此时保留流开始时的 `200`。在两种模式下，没有成功就结束的回退链都保留其最后一次尝试的回答。 |
| `upstream_stream_incomplete` | 上游中途断开了流式回答：它关闭了连接，或者在协议的结束事件之前结束了响应体。客户端收到错误事件，状态保留流开始时的 `200`。在 Envoy 之后，连接关闭会重置客户端的流，Router 看不到这一点，因此该记录以 `aborted` 结束。 |
| `upstream_<failure>` | 没有后端作答：在独立模式下，是回退链尝试过其候选之后网关的 `503` 或 `504` 本地回复，例如 `upstream_connect_failure` 或 `upstream_reset`；在两种模式下，是最后一个候选（由 Router 自己调用）没有作答的回退链。在独立模式下，被超时中途打断的回答以 `upstream_timeout` 结束：非流式回答带有 Router 的 `504`，流式回答以错误事件结束并保留其 `200`。在 Envoy 之后，没有得到回答的第一次尝试之后不会再有候选：客户端收到 Router 永远看不到的 Envoy 本地回复，记录以 `aborted` 结束，带有 `stream_ended_before_terminal_response` 且没有状态，与在回答开始之前离开的客户端相同。 |

## 应使用哪个端口？ {#which-port-should-i-use}

| 任务 | 接口 |
| --- | --- |
| 发送模型流量 | 独立前端，或使用 `--gateway extproc` 时的 Envoy；标准本地技术栈中为 `8899` |
| 列出公开模型 | 推理监听器上的 `GET /v1/models` |
| 检查健康或就绪状态 | `8080` 上的管理 API |
| 读取或修改配置 | `8080` 上的管理 API |
| 查看回放记录 | `8080` 上的管理 API |
| 管理 Router 自己负责的文件或向量存储 | `8080` 上管理 API 的 `/api/v1/storage/*` |

不要把管理端口当作公开推理监听器的替代品暴露出去。它的端点可能泄露配置和运维数据，或者发起改变状态的请求。
