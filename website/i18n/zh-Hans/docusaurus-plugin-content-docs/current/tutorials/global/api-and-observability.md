---
title: API 与可观测性
description: 整台 Router 的设置：暴露 Router 的 API、指标、追踪、路由回放和花费预算。
is_mtpe: false
translation:
  source_commit: "eddfada667fb2fe53fba98f42c02c596d33e6590"
  source_file: "docs/tutorials/global/api-and-observability.md"
  outdated: false
---

# API 与可观测性

## 概览 {#overview}

本页介绍用于暴露接口和遥测的共享运行时块。

这些设置作用于整台路由器，应放在 `global:` 下，而不是路由局部的插件片段中。

## 主要优势 {#key-advantages}

- 让可观测性与接口控制在各路由间保持一致。
- 避免在路由局部配置中重复指标或 API 设置。
- 将回放与 Response API 明确为共享服务。
- 把运维控制集中在一层路由器级配置中。

## 解决什么问题？ {#what-problem-does-it-solve}

如果按路由分别配置 API 和遥测，运维面会碎片化，难以推理。

`global:` 的这一部分把共享接口和监控设置收拢到一处。

## 何时使用 {#when-to-use}

在以下情况使用这些块：

- 路由器应暴露共享 API
- 整台路由器应启用 Response API
- 指标和 tracing 只需配置一次
- 回放采集应作为共享运维服务保留

## 配置 {#configuration}

### 路由器配置校验 {#router-config-validation}

管理 API 会校验并规范化候选配置，但不会写入：

```http
POST /api/v1/config/validate
Content-Type: application/json

{"yaml":"version: v0.5\n..."}
```

成功响应包含 `valid: true` 以及规范化后的规范 YAML。校验使用与 `PATCH /api/v1/config` 和 `PUT /api/v1/config` 相同的解析器和语义检查，但会原样保留 `${ENV_VAR}` 引用，而不是读取进程密钥。该端点需要 `config.read`；不意味着可以查看明文密钥。

### API {#api}

```yaml
global:
  services:
    api:
      routing_preview:
        request_timeout_seconds: 120
        max_concurrency: 16
      batch_classification:
        max_batch_size: 100
```

`max_batch_size` 限制每次 `/api/v1/diagnostics/classify/batch` 请求的 `texts` 数量。超过上限会返回 `400 INVALID_INPUT`。

`routing_preview` 作用于 `POST /api/v1/routing/preview`：

| 设置 | 含义 | 默认值 | 修改方式 |
| --- | --- | --- | --- |
| `request_timeout_seconds` | 推理时限，从请求体解析完成后开始计算；1 至 3600 秒。请根据实际输入长度和部署硬件的测量结果设置。 | 120 | 热更新 |
| `max_concurrency` | 正整数的并发上限，不提供等待队列：名额用完后，新的 Preview 返回 `429 OVERLOADED`。 | 16 | 重启；热更新会拒绝该变更 |

达到时限后，API 返回 `504 REQUEST_TIMEOUT`，并取消该 Preview 的模型调用：模型运行时跳过尚未开始的工作，已在运行的一次计算会完成。这些调用返回后，并发名额即被释放。其他 HTTP 路由保留各自的超时设置。

响应写入另有 5 秒余量，用于发送结果或超时响应。Dashboard Topology 使用配置的 Preview 时限加上该余量，并传递客户端取消信号。Recipe 探测仍使用 `probes.yaml` 中独立的 `evaluation.request_timeout_seconds` 客户端时限；应按实际测试配置。如果外部 HTTP 客户端或代理需要收到 Router 的超时响应，其时限应至少多留 5 秒。

### Authz {#authz}

```yaml
global:
  services:
    authz:
      fail_open: false
      identity:
        user_id_header: x-authz-user-id
        user_groups_header: x-authz-user-groups
      providers:
        - type: header-injection
        - type: static-config
      delegated_credential:
        enabled: false
        header: x-vsr-delegated-credential
```

`identity` 指定认证网关为用户及其所属组设置的请求头。`providers` 是上游提供方密钥的凭据链，首个匹配者生效：

- `header-injection` 读取 ext_authz 服务注入的每用户密钥。
- `static-config` 回退到所选后端的 `api_key`。

`fail_open: true` 允许请求在没有任何密钥时通过。

`delegated_credential` 指定一个请求头，部署的认证组件会在其中附上它为发起请求的用户签发的凭据：

- **只有委托上游会收到它。**认证方式为 `credential: delegated` 的上游（`backend_refs` 条目或部署）会在自己的认证头中收到它，且只在为该请求发出的调用中收到。
- **缺少该凭据的请求**会在调用前收到 `401`。

参见[安全加固](../../installation/security-hardening#delegate-the-users-credential-to-an-upstream)。

### 支出预算 {#spend-budgets}

`budgets` 限制模型调用可以花费的金额，对所有路由统一设置一次：按每次 agent 运行设置，以及按每个用户在一个时间窗口内设置。不设置时不做任何限制。

```yaml
global:
  services:
    budgets:
      currency: USD
      unpriced: refuse
      output_reserve_tokens: 4096
      run:
        limit: 5.00
        idle_timeout_seconds: 86400
      users:
        - name: daily
          match:
            group: eng
          limit: 50.00
          window: day
```

- **一次运行**是一个用户的会话：携带 Router Replay 所记录的 session id 的每个请求（`x-vsr-session-id`、某个 `session_id_headers` 请求头、`learning.protection.identity.headers.session`，或受支持的 harness 发送的会话），因此 harness 的子代理共享同一次运行。为这些请求发出的 Looper 跳转、回退尝试和 Router 模型调用（例如决策模型的调用）也计入其中。没有会话的请求自成一次运行。一次运行在 `idle_timeout_seconds`（默认一天）内未被使用时，会在其下一个请求从零重新开始。
- **用户预算**适用于 `match` 选中的每个用户，与限流规则相同：为空或为 `*` 的 `user` 或 `group` 匹配所有人。用户是 `authz.identity.user_id_header` 的值，只有当监听器信任身份请求头时才会保留它。没有该值的请求在每条规则下共享一个预算。`window` 为 `hour`、`day`、`week`（从周一开始）或 `month`，按 UTC 计算。入口的 `client_auth` 不指定用户，因此按密钥设置预算，需要前置的认证组件把密钥的身份作为用户发送。
- **在调用发出之前**，Router 会在请求所属的每个预算上预留其估算成本：它统计的输入按模型最高的输入费率计价，加上请求允许的输出（`max_tokens`，否则为模型的 `max_output_tokens`，再否则为 `output_reserve_tokens`）按其输出费率计价。只有当它在每个预算内都放得下时，调用才会发出。同时进行的调用各自持有自己的预留，因此它们合起来也不能超出预算。
- **回复之后**，其成本（`x-vsr-cost`）会替换预留：提供方的用量报告了收费时为该收费，否则为其计价后的用量。每次 Looper 调用按其模型的价格计入自己的用量，与请求记录的计价方式相同，因此一次运行花费的金额与 Insights 和 `vllm-sr usage` 为它报告的一致。没有可计价用量的回复按其估算计费；中途被截断的流（例如被其客户端截断）按它停止前报告的用量计费（结算 `partial_usage`）；没有任何提供方回答的调用不计费。实际成本超过估算的调用可能使预算低于零。
- **达到上限时**，调用会以 `429` 和错误码 `budget_exceeded` 被拒绝。预算已经用完的请求会在其信号运行之前被拒绝。放不下的回退候选会被跳过，转而尝试下一个。由于某次调用被拒绝而失败的 Looper 运行，会以该调用的拒绝作答。在该运行的尝试追踪中，被拒绝的调用的原因为 `budget_exceeded` 或 `budget_unpriced`，并且不计入记录的成本。
- **错误消息**会给出预算名称、其上限，以及它当前还能留给一次调用的金额：上限减去预算已花费的金额和进行中的调用所持有的金额，即 `x-vsr-budget-remaining` 报告的数值。随后它会单独给出已花费金额和被持有的金额，以免把上限减去剩余金额误当成已花费金额，例如 `out of budget: the run spend budget of 1.750000 has 1.734367 left (0.000600 spent, 0.015033 held by calls in flight), and this call is estimated at 1.920015`。没有进行中的调用时，只给出已花费金额。
- **Out of budget（预算耗尽）**表示预算已花费的金额没有给这次调用留下空间，因此在窗口重新开始之前，任何重试都不会成功。消息以 `out of budget` 开头，回复带有 `x-should-retry: false`；用户预算的拒绝还带有 `Retry-After`，直到其窗口重新开始，并在消息中写明该时间。在 Responses API 上，错误的 `type` 为 `usage_limit_reached`，带有 `resets_at`（窗口开始时间，Unix 秒），并由 `x-codex-promo-message` 重复该消息：Codex 遇到该错误会结束当前轮次并显示消息。在 Messages API 上，回复在 `anthropic-ratelimit-unified-overage-disabled-reason` 中带有 `budget_exceeded`，与 Anthropic 标记支出上限拒绝的方式相同：没有它时，使用 Claude 登录或网关登录的 Claude Code 会把任何 429 显示为 `Server is temporarily limiting requests (not your usage limit)`。
- **Held by calls in flight（被进行中的调用占用）**表示仅看已花费金额还有空间，但其他进行中调用的预留占用了它。消息会说明这一点，并请求在它们完成后重试，带有 `Retry-After: 5` 和 `x-should-retry: true`。如果一次 Looper 运行因其中某次调用被这样挡下而失败，它会在其他调用结算后重新读取该拒绝：若它们花费的金额已不留空间，就以预算耗尽作答，否则按届时预算剩余的金额请求重试。
- **在 `currency` 中没有价格的模型**，在默认的 `unpriced: refuse` 下会以 `403` `budget_unpriced` 被拒绝。`unpriced: allow` 会发出调用，不为它计入花费，并在 Replay 中记录它。

一旦请求进入预算检查，对它的每个回复都会为该请求最紧的预算带上 `x-vsr-budget-remaining` 和 `x-vsr-budget-scope`（`run` 或 `user/<name>`）：提供方的回复、拒绝，以及 Router 自己的回答，例如 Looper 的回答、所有候选都失败的回退链，或它无法读取的回复。非流式回复报告扣除调用成本后的预算，失败调用的回复报告其预留结束后的预算，流报告其预留之后的预算。Looper 的回答还带有 `x-vsr-cost`，即在每次调用都有价格时其所有调用的价格。Replay 记录在 `cost_accounting.budget` 中保存同样的内容，其中 Looper 请求的记录计入其运行的每次调用，每个跳转的记录只计入它自己的调用。被拒绝的请求是一条 `failed` 记录，`terminal_reason` 为 `budget_exceeded`，记在客户端请求的模型下。参见 [Router API 错误](../../api/router.md#routing-errors)。

各 harness 对拒绝的处理方式：

| 拒绝 | Claude Code | Codex | Pi |
| --- | --- | --- | --- |
| 预算耗尽，运行或用户窗口 | 立即结束当前轮次。使用 API 密钥时显示 `API Error: Request rejected (429) ·` 和消息；使用 Claude 登录或网关登录时只显示消息。 | 立即结束当前轮次：显示 `You’ve hit your usage limit.` 和消息，然后是 `or try again at` 加窗口开始时间，运行预算则为 `or try again later.`。 | 立即结束当前轮次，并打印带消息的错误。 |
| 被进行中的调用占用 | 重试，间隔至少 5 秒。 | 每 5 秒重试一次，共五次，然后打印 `exceeded retry limit, last status: 429 Too Many Requests`。 | 分别在 2、4 和 8 秒后重试，然后打印带消息的错误。 |

Router 把预算保存在自己的内存中。配置重载会保留已花费的金额；重启则会清空。每个 Router 独立计数，因此在多个副本之后，一个预算可能在每个副本上各被花费一次：请把每个用户和会话的请求发往同一个 Router。

### Response API {#response-api}

```yaml
global:
  services:
    response_api:
      enabled: true
      store_backend: redis
      redis:
        address: "redis:6379"
```

`store_backend` 控制响应和对话历史的持久化位置。可用后端：

| 后端 | 持久性 | 适用场景 |
|---------|-----------|----------|
| `redis` | 路由器重启后仍保留，可在副本间共享 | 生产 |
| `memory` | 路由器重启后丢失 | 本地开发（未指定 Redis 服务器时的默认值） |

未指定存储的配置，在其 `redis` 块指定了服务器（`address`、`cluster_addresses` 或 `config_path`）时使用 `redis`，与 `redis` 还是默认值时编写的配置一样；否则使用 `memory`，因此无需其他服务即可使用 Responses API。`vllm-sr serve` 会为其技术栈运行 Redis，并在配置未指定存储时选择它。

`redis` 存储需要 `redis.address`（集群模式下为 `cluster_addresses`）。存储无法启动时，路由器仍会启动，记录 `response_api_store_init_failed`，并对每个 `/v1/responses` 请求返回 503 和错误码 `response_store_unavailable`。如果存储已配置，但在路由器加载配置之后一直没有应答，则只有需要它的请求会得到这个结果：要保留的响应（`store` 为 `true` 或未设置）、带有 `previous_response_id` 的请求，以及读取或删除已保留的响应。`store: false` 且自带完整对话的请求（Codex 就是这样发送的）仍会得到服务。启动中的路由器会在 `/ready` 等到存储首次应答；此后它保持就绪，即使在存储不可用时加载了新配置。设置 `enabled: false` 则完全不提供 Responses API，请求返回 404。

保留存储设置不变的配置重载会保留所有已存储的响应（两种后端皆然），因此 `previous_response_id` 链可以跨越重载继续。

#### 加密已存储的 Responses

已存储的响应包含对话文本。若不想让这些文本以明文存放在 Redis 中，可以在写入前对每条响应和会话记录进行加密封装：

```yaml
global:
  services:
    response_api:
      store_backend: redis
      encryption:
        key_env: RESPONSES_ENCRYPTION_KEY
        previous_key_env: RESPONSES_ENCRYPTION_KEY_PREVIOUS # 可选，轮换期间使用
```

- 每个字段填写一个环境变量名，该变量保存 32 字节密钥，可用 base64 或 hex 表示（例如 `openssl rand -base64 32`）。密钥本身不会出现在配置、日志或 dashboard 中。
- 记录使用 AES-256-GCM 加密，并绑定到各自的 Redis 键，复制到其他键的记录无法解开。
- 开启加密前写入的记录仍可读取，并会在下次写入时被加密，因此开启加密无需迁移。
- 轮换密钥时，把当前密钥移到 `previous_key_env`，再设置新的 `key_env`；旧记录过期（`ttl_seconds`）后即可删除 `previous_key_env`。
- 指定的变量未设置或不是 32 字节密钥时，存储会失败（503 `response_store_unavailable`），路由器绝不会退回写入明文记录。
- 加密只作用于 `store_backend: redis`；内存存储从不离开进程。

### 可观测性 {#observability}

```yaml
global:
  services:
    observability:
      metrics:
        enabled: true
      tracing:
        enabled: true
        provider: opentelemetry
        exporter:
          type: otlp
          endpoint: jaeger:4317
          insecure: true
        sampling:
          type: probabilistic
          rate: 0.1
```

推荐的 tracing 采样类型是 `probabilistic`。已有配置若使用 `traceidratio` 或 `trace_id_ratio`，仍可作为兼容别名继续工作。

一次 agent 运行是一个 trace。携带 `traceparent` 的请求留在其 harness 的 trace 中；不携带它但指定了会话的请求，会挂在 Router 为该运行创建的 `semantic_router.run` 根 span 之下，每个子代理各有一个 `semantic_router.agent` span，因此该运行的所有调用共享同一个 trace。参见 [Agent 运行](../plugin/router-replay)。

常见 Prometheus 指标族：

| 指标族 | 示例指标 |
|--------|-----------------|
| 请求终态 | `llm_request_outcomes_total`, `llm_request_duration_seconds` （按有界的 `traffic_kind` 和 `outcome`） |
| 后端派发与错误事件 | `llm_model_requests_total`, `llm_request_errors_total` （不能用作已完成客户端请求的分母） |
| 耗时 | `llm_model_completion_latency_seconds`, `llm_model_first_response_observation_seconds`, `llm_model_response_duration_per_output_token_seconds`, `llm_model_routing_latency_seconds` |
| Token 与成本 | `llm_model_tokens_total`, `llm_model_prompt_tokens_total`, `llm_model_completion_tokens_total`, `llm_model_cost_total` |
| 路由 | `llm_model_routing_modifications_total`, `llm_routing_reason_codes_total` |
| 选择 | `llm_model_selection_total`, `llm_model_selection_duration_seconds`, `llm_model_inflight_requests` |
| Looper | `llm_looper_attempts_total`, `llm_looper_attempt_duration_seconds`, `llm_looper_attempt_first_byte_seconds`, `llm_looper_attempt_tokens_total`, `llm_looper_attempt_cost_total`, `llm_looper_execution_duration_seconds` |
| 请求图 | `llm_request_graph_node_duration_seconds` （按 `node_type` 和 `template`） |
| 缓存 | `llm_cache_plugin_hits_total`, `llm_cache_plugin_misses_total`, `llm_cache_warmth_estimate` |
| RAG | `rag_retrieval_attempts_total`, `rag_retrieval_latency_seconds`, `rag_cache_hits_total`, `rag_cache_misses_total` |
| Router Memory | `llm_memory_retrieval_total` （`backend`、`status`）, `llm_memory_retrieval_latency_seconds`, `llm_memory_retrieval_results`, `llm_memory_store_operations_total`, `llm_memory_cache_hits_total`, `llm_memory_cache_misses_total`, `llm_memory_extraction_total` |
| 会话 | `llm_session_model_transitions_total`, `llm_session_turn_prompt_tokens`, `llm_session_turn_completion_tokens`, `llm_session_turn_cost` |
| 翻译与请求参数策略 | `llm_translation_lossy_total`（按 `reason`，其中的数量写作 `N`）, `llm_thinking_left_out_total`（按 `model` 和 `changed`），见[前文发生变化的 thinking](../../installation/protocol-compatibility#thinking-whose-prefix-changed)和[后端无法读取的加密推理](../../installation/protocol-compatibility#encrypted-reasoning-a-backend-cant-read), `sr_request_params_blocked_total` |
| 信号 | `llm_signal_extraction_total`, `llm_signal_match_total`, `llm_signal_extraction_latency_seconds` |
| 配置生命周期 | `llm_config_updates_total` （`source`、`result`、`stage`）, `llm_config_update_duration_seconds`, `llm_config_active_version`, `llm_config_active_info` （`version`、`hash`）, `llm_config_last_rejection_timestamp_seconds` |
| 远程模型调用 | `llm_remote_connector_requests_total` （按 `operation`、`outcome`）, `llm_remote_connector_request_duration_seconds`, `llm_remote_connector_retries_total` |
| Recipe 路由 | `llm_entrypoint_requests_total`, `llm_recipe_selections_total`, `llm_routing_stage_duration_seconds` （阶段 `signals`、`decision`、`algorithm`、`prompt_compression`）, `llm_prompt_compression_total` （按 `recipe` 和 `outcome`：`compressed`、`skipped_disabled`、`skipped_min_length`、`skipped_max_tokens`） |
| 上下文窗口 | `llm_context_window_checks_total` （按 `count`：`exact` 或 `proxy`，以及 `verdict`：`fits`、`in_band` 或 `exceeds`）, `llm_context_window_refusals_total` （按 `count`）, `llm_context_window_margin` （按 `count`）, `llm_context_window_wait_seconds`, `llm_context_window_tokenizer_loaded` （按 `tokenizer`），来自[上下文窗口检查](../../installation/model-configuration#check-prompts-against-the-context-window) |
| 路由输入 | `llm_routing_input_removed_total` （按 `kind`：`skipped_message`、`stripped_block`），即[路由文本](../signal/overview#choose-the-user-text-signals-read)略去的内容：智能体 harness 自己的消息，以及 `global.router.routing_input` 指定的内容 |
| 流式请求体 | `llm_streamed_body_arrival_seconds`, `llm_streamed_body_bytes`, `llm_streamed_body_chunks` （按 `recipe`；仅 STREAMED 和 FULL_DUPLEX_STREAMED 模式） |
| 投影 | `llm_projection_score` （按配置中的 Recipe 和投影名称） |
| Trace 导出 | `llm_trace_export_spans_total` （按导出批次结果） |

Router Memory 计数器只使用有界标签。参见 [Router Memory Prometheus 标签发布说明](../../release-notes/router-memory-prometheus-labels)。

请求指定了配置中不提供的模型时，`llm_request_errors_total` 以 `model="unknown"`、`reason="model_not_found"` 计数；
`specified_model_not_found` 日志事件保留请求中发送的模型名。

`llm_request_graph_node_duration_seconds` 为请求图的每个步骤计时，例如 Looper 模板的算法步骤和响应步骤；包含其他步骤的步骤也会计入它们的耗时。`template` 是图的名称（例如 `looper.fusion`），`node_type` 是步骤的注册类型。

`llm_request_outcomes_total{traffic_kind="inference"}` 在每个公开推理请求到达终态时只计数一次：

- **流量类型。** 已认证的内部 Looper 请求使用 `inference_internal`；模型目录、Response 对象和健康检查使用各自的类型。
- **结果**区分成功、客户端和服务端错误、取消、超时、不完整响应以及其他失败。
- **一个请求只计一次。** 后端选择或错误事件不等于另一个已完成的公开请求。

模型耗时指标按实际观测命名：

| 指标 | 测量 |
| --- | --- |
| `llm_model_first_response_observation_seconds` | 首个流式响应块，或非流式响应的响应头，仅统计成功响应 |
| `llm_model_response_duration_per_output_token_seconds` | 完整响应耗时除以上报的输出 token 数 |

两者都不等同于首 token 延迟或仅解码阶段的逐 token 延迟。可选的窗口指标每个模型最多汇总 10,000 次已完成的响应，不估算利用率、队列深度或提供方错误率。

`semantic_router.request` span 覆盖整个 ExtProc 请求，包括流式响应和取消：

- **有界的标签。** 它的 `traffic.kind` 和路由模板区分推理、目录与健康轮询，不存储 URL 查询参数或资源 ID。
- **子阶段：** 信号评估、决策评估、算法选择、插件，以及实际的上游请求。
- **路由属性。** 可用时，`routing.entrypoint`、`routing.recipe`、`decision.name` 和 `routing.algorithm` 标识路由边界。
- **选择与耗时。** `routing.backend.resolved` 事件记录选择证据；上游 span 测量提供方的耗时。
- **状态。** 如果本地响应防护拦截了上游的 HTTP 200，上游 span 仍记录 200，根 span 记录最终返回给客户端的状态。

上游 span 还带有 OpenTelemetry GenAI 属性，便于支持 GenAI 语义的 trace 后端展示每次提供方调用：

| 属性 | 值 |
| --- | --- |
| `gen_ai.operation.name` | `chat` |
| `gen_ai.provider.name` | 提供方 |
| `gen_ai.request.model` | 发往上游的提供方模型 ID |
| `gen_ai.usage.input_tokens`、`gen_ai.usage.output_tokens` | 按提供方的上报；未上报时保持为空，绝不估算 |
| `gen_ai.response.model` | 仅非流式响应 |

`model.name` 仍为 Router 的逻辑模型名。GenAI 约定在上游仍处于 Development 状态，属性名可能变化。

- **信号证据事件**分别记录有限的实测值和置信度，保留真实零值；缺失的证据保持缺失，聚合的信号评估也绝不虚构置信度。
- **投影事件**记录实际的分数和配置的名称。
- **trace 中绝不包含：** 原始提示词、信号错误文本和检索异常原文。旧的 trace 无法事后补全。

本地 `vllm-sr serve` 在 Grafana 中预置 **vLLM Semantic Router** 仪表盘：

- **主要分组：** 公开推理结果、Recipe 流程、后端使用量、插件与响应缓存，以及遥测健康。
- **成本和 MoM 面板**区分模型上报的用量与已支持的 Looper attempt 证据。
- **均值，而不是分位数。** Recipe 阶段耗时和模型耗时面板展示观测均值；投影计数展示评估次数，单次分数可在 Dashboard 的 **Requests** 页面查看。
- **数据来源。** Prometheus 抓取 Router 和 Jaeger 的内部管理指标。

:::note
缺少序列表示没有观测，不能当作零流量或采集器健康。导出成功只表示 SDK 批次导出完成，不证明所有请求都被采样或保存。
:::

本地遥测存储：

| 存储 | 位置 | 保留时间 |
| --- | --- | --- |
| Jaeger | 固定版本的 all-in-one 镜像，非 root 的 Badger 存储，位于挂载到 `/tmp` 的 `<jaeger-container-name>-data` 卷 | 7 天 |
| Grafana | 数据库与偏好保存在 `/var/lib/grafana` 对应的 `<grafana-container-name>-data` 中，使用镜像的非 root 用户 | — |
| Prometheus | 本地 TSDB | 15 天 |

- 替换容器会保留这些存储，删除某个存储则开始新的历史。遥测的清理操作应与 benchmark、认证、Learning 和配置存储分开。
- 把旧的内存 Jaeger 切换为 Badger 不会迁移原有的内存数据。
- 采样仍由 Router 配置控制，搜索上限不是已保留 trace 的总数。
- 多节点的 trace 存储应使用外部 collector 和存储部署，不要共享这个单节点 Badger 卷；参见 [Jaeger 1.76 存储文档](https://www.jaegertracing.io/docs/1.76/deployment/#badger---local-storage)。

Looper 指标标签仅包含有界的算法、阶段、状态、原因、token 类型和货币。请求 ID、trace ID、序号、决策名、模型名、分数和阈值通过 trace 或详细 Router Replay 查看，不作为这些 Prometheus 指标的标签。当前详细 attempt 指标覆盖 Confidence 算法；缺少 attempt 证据不能解释为零次调用或完整成本核算。

### 性能分析 {#profiling}

Router 可在专用监听器上暴露 Go `pprof` 端点，用于 CPU、堆、goroutine 和执行跟踪调查。

```yaml
global:
  services:
    observability:
      profiling:
        enabled: false        # default; opt in only while investigating
        port: 6060            # default
        bind: 127.0.0.1       # default; loopback only
```

性能分析默认关闭。启用后绑定 `127.0.0.1:6060`，因此 profile 仅可从 Router 容器或主机访问；除非显式更改 `bind`，否则不会发布到可路由接口。

```bash
go tool pprof http://127.0.0.1:6060/debug/pprof/heap
```

说明：

- `bind` 必须是 IP 地址或 `localhost`。空值或主机名会被拒绝，并跳过 profiling 监听器。
- 显式设置 `port: 0` 会请求临时端口；实际地址会写在启动日志行 `profiling_server_starting` 中。
- 端口不得与 ExtProc、指标或管理 API 端口冲突。冲突或无法绑定的监听器会被记录并跳过，不会中止 Router 启动。
- 该开关仅在启动时读取一次。更改后需要重启 Router；配置热重载不会接管 profiling 监听器。

### 跳过处理请求头 {#skip-processing-header}

`global.router.skip_processing.enabled` 是部署级开关，决定路由器是否尊重 `x-vsr-skip-processing` 请求头。开关打开且上游过滤器将该请求头设为 `true` 时，路由器对该单次请求变为 no-op：每个 Envoy ext_proc 回调都返回 CONTINUE，不进行分类、路由、改写、缓存或检查请求与上游响应。开关关闭时（默认）会完全忽略该请求头。

```yaml
global:
  router:
    skip_processing:
      enabled: false        # default; flip to true to honor the header
```

Helm chart 通过顶层值（`router.skipProcessing.enabled`）暴露同一开关，因此可在安装时启用，而无需编辑嵌入的规范配置：

```bash
helm install vsr oci://ghcr.io/vllm-project/charts/semantic-router \
  --version 0.0.0-latest \
  --set router.skipProcessing.enabled=true
```

仅当由已认证的上游过滤器（Envoy AI Gateway、ext_authz、路由级过滤器等）负责按信任依据设置或剥离该请求头时，才应启用此开关。促成该开关的 AI Gateway 互操作模式背景见 [issue #1808](https://github.com/vllm-project/semantic-router/issues/1808)。

### 调试头 {#debug-headers}

`global.router.headers.debug` 决定谁可以用 `x-vsr-debug: true` 打开调试响应头 `x-vsr-trace`。trace 会列出请求命中的信号规则和防护规则，因此默认关闭：

| 值 | 接受谁发来的 `x-vsr-debug` |
| --- | --- |
| `none`（默认） | 任何客户端都不接受 |
| `any` | 所有客户端；用于开发和测试 |
| `authenticated` | 只接受 `debug_principals` 中的用户和组，以你的认证组件设置的身份头为准 |

```yaml
global:
  router:
    headers:
      debug: authenticated
      debug_principals:
        groups: [platform-sre]
```

追踪头包含哪些内容，见 [VSR 路由头](../../api/headers#the-trace)。

### 路由回放 {#router-replay}

```yaml
global:
  services:
    router_replay:
      store_backend: postgres     # explicit durable, SQL-queryable audit storage
      async_writes: true
      postgres:
        host: postgres
        port: 5432
        database: vsr
        user: router
        password: ${ROUTER_REPLAY_POSTGRES_PASSWORD}
  plugins:
    - type: router_replay
      configuration:
        enabled: true
```

路由回放默认记录路由数据：

- **整台路由器。** 任何地方都没有 `router_replay` 插件时，每个请求都会保留一条记录，包含其路由数据，但不包含任何文本。`global.plugins` 中的 `router_replay` 插件设置采集的默认值，在那里设置 `enabled: false` 会关闭 Replay。
- **按配方或决策。** 配方或决策的 `router_replay` 插件会覆盖它：`enabled: false` 在该处关闭采集，默认关闭时 `enabled: true` 可单独开启。
- **存储。** 没有配置后端时，记录写入 `file` 存储，它会[在重启之后保留记录](../plugin/router-replay#keep-records-across-restarts)。

`store_backend` 控制路由决策回放记录的持久化位置。可用后端：

| 后端 | 持久性 | 适用场景 |
|---------|-----------|----------|
| `postgres` | 完整 SQL 可查询，长期审计保留 | 生产审计存储 |
| `redis` | 路由器重启后仍保留，可在副本间共享 | 已运行 Redis 的轻量部署 |
| `milvus` | 可向量检索的回放记录 | 语义回放搜索 |
| `qdrant` | 可向量检索的回放记录 | 在 Qdrant 部署中进行语义回放搜索 |
| `file` | 在单个 Router 上重启后仍保留；只包含路由数据、运行名称和工具名称 | 本地和单 Router 部署的默认值 |
| `memory` | 路由器重启后丢失；在保持 `ttl_seconds` 不变的配置重载之后仍保留 | 仅用于本地开发 |

其他任何 `store_backend` 都无法通过校验，在 `vllm-sr config validate` 中和 Router 加载文件时都是如此。配置 schema 列出了这六种，Dashboard 的 Router Replay 卡片也提供同样的选项。

## 数据与安全 {#data-and-security}

- Response API 和路由回放可能持久化提示词、响应、路由结果和工具 traces。启用前请设置 TTL、采集上限、租户/用户范围和读取权限。
- 将管理 API 绑定到私有接口，或在远程暴露前启用基于角色的 token 认证。
- traces 和指标标签应携带有界标识符，而不是原始请求内容或密钥。
- `pprof` 端点会暴露命令行参数、goroutine 栈和堆内容。调查之外请保持关闭，并将 `bind` 留在回环上，除非有意将可访问的监听器置于已认证的访问控制之后。
- 完整服务配置见 [`config/config.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/config.yaml)。
