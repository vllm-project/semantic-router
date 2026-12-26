---
is_mtpe: false
title: 配置
description: 理解 canonical v0.5 YAML 文档，以及 providers、配方、entrypoints、服务和密钥应放在哪里。
translation:
  source_commit: "474b8b30d50e598774fd25e700dfe52104130dcc"
  source_file: "docs/installation/configuration.md"
  outdated: false
---

# 配置 {#configuration}

Semantic Router 在 CLI、Dashboard、Helm 和 Operator 之间使用同一份 canonical YAML 文档。顶层结构为：

```yaml
version:
listeners:
providers:
evaluation:
recipes:
entrypoints:
global:
```

- **从小处开始。** 大多数部署从 `version`、`listeners`、`providers` 和一个配方开始。
- **一个配方不需要入口。** 它服务 `vllm-sr/auto`。多个配方需要 `entrypoints`，且恰好一个 chat 入口标记 `default: true`。
- **只在需要时添加 `global`：** 用于共享服务、默认插件，或与内置默认值不同的运行时行为。

## 各节的职责 {#what-belongs-where}

| 节 | 拥有 |
| --- | --- |
| `version` | Canonical schema 版本。使用 `v0.5`。 |
| `listeners` | 公共 Router listener：地址、端口、超时、客户端 API key、模型允许列表、TLS 和信任的身份来源。见 [Listener](#listeners)。 |
| `providers` | 逻辑 provider 模型：后端端点、定价、默认值，以及路由读取的模型事实（`capabilities`、`modalities`、上下文窗口、LoRA 适配器）。 |
| `evaluation` | 可选的、由运维人员维护的基准定义、带版本的索引 DAG，以及与模型关联的记录。 |
| `recipes` | 隔离的路由配置：每个配方的信号、投影、决策、strategy、fallback、候选要求、模型绑定和默认插件。 |
| `entrypoints` | 映射到配方的公共虚拟模型名；有多个配方时，恰好一个 chat 入口是默认入口。 |
| `global` | Router 服务、存储、集成、可观测性、学习、每个请求运行的默认插件（`global.plugins`），以及 Router 询问的模型（`global.model_catalog`）。 |

保持这些边界清晰：

- 信号检测事实；
- 投影组合证据；
- 决策定义资格和路由策略；
- 算法选择或协调候选模型；
- 插件在路由特定的钩子处添加行为；以及
- provider 把逻辑模型名绑定到推理端点。

[路由流水线](../overview/signal-driven-decisions)解释了这一设计；**能力**下的各页面分别介绍每个信号、投影、决策、算法、插件和全局块。

### Listener {#listeners}

| 字段 | 含义 | 默认值 |
| --- | --- | --- |
| `timeout` | 整个调用的时长，包括流式响应；它同时限制停滞的流。`0s` 取消这两个限制。若只想取消某个模型的调用时长限制，请为该模型设置 `total_timeout: 0s`。 | `300s` |
| `api_keys` | listener 要求的客户端 API key。 | 无 |
| `api_key_files` | 仅所有者可读的文件绝对路径，每个文件保存一个额外的客户端 key，每次加载都会读取。standalone 模式会读取它们；`--gateway extproc` 会拒绝。见[将凭据排除在配置之外](security-hardening#keep-credentials-out-of-configuration)。 | 无 |
| `apis` | listener 提供的 API，按 API 名称：`chat_completions`、`responses`、`messages`、`images` 和 `systemone`（`openai` 和 `anthropic` 是 `chat_completions` 和 `messages` 的别名）。其他 API 路径返回 `404`，`detail` 中写明 listener。`systemone` 由 standalone 模式提供；`--gateway extproc` 拒绝提供它的 listener。 | 四个 LLM API，不含 `systemone` |
| `apis.<api>.prefix` | API 同时对外提供的路径根，正如 AI Gateway 注册某个 provider 的端点：在 `messages` 上设置 `prefix: /anthropic` 时，`/anthropic/v1/messages` 和 `/anthropic/v1/messages/count_tokens` 也按 `/v1/messages` 提供。API 自身的路径仍然可用，上游请求从不携带该前缀。只接受路径段，需带前导斜杠且没有尾随斜杠。 | 无 |
| `apis.<api>.models` | 某个 API 只接受的请求模型。 | 该类全部模型 |
| `apis.<api>.unserved_models` | `chat_completions`、`responses` 和 `messages` 如何处理它们不接受、或 Router 不提供的模型请求：`{policy: reject}` 返回 `403 model_not_allowed` 或 `404 model_not_found`；`{policy: route, route_to: <model>}` 会像请求里写了 `route_to` 一样路由，其中 `route_to` 是该 API 中指向某个 entrypoint 的模型。Replay 记录在 `requested_model` 中保留客户端给出的名字，`x-vsr-trace` 同样在 `requested_model` 中。standalone 模式会应用；`--gateway extproc` 会拒绝。见 [Model names the harness picks itself](agent-harness-router#model-names-the-harness-picks-itself)。 | `reject` |
| `apis.systemone.schema` | listener 对客户端使用的 System One schema：`vllm-sr/5.0`，或 `vllm-sr/4.0`（同时接受旧契约的全部请求形式）。见 [System One schema](../system-one/use/schemas.md)。 | `vllm-sr/5.0` |
| `apis.systemone.max_deadline_ms` | System One 请求等待模型的最长时间。 | 10 分钟 |
| `apis.systemone.vsr` | 指向该 listener 的 vSR 智能体插件的行为：`redact`、`shield`、`guard`、`check`、`escalate`、`router` 和 `router_turns` 的开关，以及 `router_goal`（`quality`、`balanced` 或 `save`）。listing（`GET /v1/systemone/models`）把它交给插件，这里设置的每个字段优先于插件自己的选项。Dashboard 在 Settings › Router settings › vSR agent plugins 中将每个字段编辑为 Default（省略）、On 或 Off。 | 插件自己的选项 |
| `tls.cert_file`、`tls.key_file` | 单向 TLS。 | 关闭 |
| `identity.trust_headers`、`identity.trusted_peers` | listener 在 standalone 模式下信任的身份来源。 | 无 |

### Provider 与模型事实 {#providers-and-model-facts}

- **事实。** 路由读取的模型事实放在模型的 `providers.models[]` 条目上。
- **定价。** `providers.models[].pricing` 接受可选的大写三字母 `currency`，以及非负的 `prompt_per_1m`、`completion_per_1m`、`cached_input_per_1m`、`cache_write_per_1m` 和 `cache_write_1h_per_1m` 费率。没有该块的模型在目录列出价格时，采用其 provider 的[`目录价`](catalog-backed-models)。显式写出的块总是优先，并把 `currency` 默认为 `USD`，因此把费率都写成零即表示该模型免费。
- **后端格式。** [协议兼容性](protocol-compatibility)帮助你选择后端的 `api_format`。在 Docker、Helm、Operator 和 Dashboard 之间迁移绑定之前，请查看[后端目标兼容性](backend-target-compatibility)。

### Router 自己的模型 {#the-routers-own-models}

回答信号的决策模型和召回使用的嵌入模型，都是 `global.model_catalog.deployments` 下的部署。它们在[模型运行时](../model-runtime/get-started/overview.md)中运行，或指向远程 API。

- **一个默认值。** 除非另有指定，决策模型回答每一个由模型判断的信号。
- **覆盖顺序，越具体越优先：** 规则自己的 `deployment`，然后是 `recipes[].model_bindings.<type>`，再然后是 `global.model_catalog.bindings.<type>`。
- **上限。** 远程部署的 `limits.max_request_bytes` 和 `limits.max_response_bytes` 限制与它的一次交换。

[为信号选择模型](choose-a-model-for-a-signal.md)说明这条规则，[模型目录参考](model-catalog.md)列出部署的全部字段。

### 评估记录 {#evaluation-records}

测量数据放在 `evaluation.records[]` 中，并通过 `model` 引用 canonical Model Card 身份。内置基准 ID 可以直接使用；新的基准和索引在记录旁边定义。见[自定义评估](../benchmarking/custom-evaluations)。

:::note 调试接口默认关闭
`global.services.observability.profiling` 只在启用时提供 Go `pprof` 端点，除非修改 `bind`，否则只监听 `127.0.0.1:6060`。Router 只在启动时读取一次该设置，因此修改后需要重启。见 [API 与可观测性](../tutorials/global/api-and-observability)。
:::

## 能力目录 {#capability-catalog}

使用此目录选择可复用的构建块，然后打开其指南了解配置细节。清单来自 `config/fragments/`；每一行目标来自匹配指南的 **概览**。文档构建会重新生成此块，如果签入的目录已漂移则会失败。

<!-- BEGIN GENERATED CONFIGURATION CATALOG -->
<!-- Generated by website/scripts/generate-configuration-catalog.mjs. Do not edit this block by hand. -->

### 信号

| 家族和类型 | 用于 | 可复用片段 | 指南 |
| --- | --- | --- | --- |
| `agent` — 启发式信号 | `agent` 匹配请求所属的 agent：主 agent 还是子 agent、发送它的 harness、harness 给子 agent 的类型，以及请求的类别（例如压缩）。 | [`config/fragments/signal/agent/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/signal/agent/) | [指南](../tutorials/signal/heuristic/agent) |
| `authz` — 启发式信号 | `authz` 将身份和策略绑定转换为 `recipes[].signals.role_bindings` 下可复用的路由输入。 | [`config/fragments/signal/authz/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/signal/authz/) | [指南](../tutorials/signal/heuristic/authz) |
| `complexity` — 应用信号 | `complexity` 评估一个请求要回答好有多难：easy、medium 或 hard。 | [`config/fragments/signal/complexity/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/signal/complexity/) | [指南](../tutorials/signal/application/complexity) |
| `context` — 启发式信号 | `context` 检测需要更大有效上下文窗口的请求。 | [`config/fragments/signal/context/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/signal/context/) | [指南](../tutorials/signal/heuristic/context) |
| `conversation` — 启发式信号 | `conversation` 按聊天结构和协议事实路由，例如消息数、开发者指令、可用工具、显式工具使用约束，或活动工具循环。 | [`config/fragments/signal/conversation/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/signal/conversation/) | [指南](../tutorials/signal/heuristic/conversation) |
| `domain` — 应用信号 | `domains` 按请求所属的学科路由，学科由决策模型从 14 个中选出。 | [`config/fragments/signal/domain/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/signal/domain/) | [指南](../tutorials/signal/application/domain) |
| `fact-check` — 应用信号 | `fact_check` 识别答案依赖于需要核查的事实陈述的请求。 | [`config/fragments/signal/fact-check/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/signal/fact-check/) | [指南](../tutorials/signal/application/fact-check) |
| `hallucination` — 应用信号 | `hallucination` 找出模型答案中其依据上下文不支持的陈述。 | [`config/fragments/signal/hallucination/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/signal/hallucination/) | [指南](../tutorials/signal/application/hallucination) |
| `input-modality` — 启发式信号 | `input_modality` 确定性匹配解析后的请求中存在哪些输入种类——`text`、`image`、`audio` 或 `video`。 | [`config/fragments/signal/input-modality/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/signal/input-modality/) | [指南](../tutorials/signal/heuristic/input-modality) |
| `jailbreak` — 应用信号 | `jailbreak` 在路由之前的请求中、或在模型的答案中检测提示注入和越狱企图。 | [`config/fragments/signal/jailbreak/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/signal/jailbreak/) | [指南](../tutorials/signal/application/jailbreak) |
| `keyword` — 启发式信号 | `keyword` 匹配请求中的显式单词和短语。 | [`config/fragments/signal/keyword/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/signal/keyword/) | [指南](../tutorials/signal/heuristic/keyword) |
| `language` — 启发式信号 | `language` 检测请求语言，并将其作为路由信号暴露。 | [`config/fragments/signal/language/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/signal/language/) | [指南](../tutorials/signal/heuristic/language) |
| `metadata` — 启发式信号 | `metadata` 匹配调用方在请求元数据中提供的有界字符串值。 | [`config/fragments/signal/metadata/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/signal/metadata/) | [指南](../tutorials/signal/heuristic/metadata) |
| `modality` — 应用信号 | `modality` 读取请求要求的输出：文本、图片、文本加图片、语音、音频或视频。 | [`config/fragments/signal/modality/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/signal/modality/) | [指南](../tutorials/signal/application/modality) |
| `pii` — 应用信号 | `pii` 定位请求中的个人数据，并给出每个 span 的确切字符。 | [`config/fragments/signal/pii/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/signal/pii/) | [指南](../tutorials/signal/application/pii) |
| `refusal` — 应用信号 | `refusal` 询问决策模型，模型的答案是否拒绝了请求。 | [`config/fragments/signal/refusal/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/signal/refusal/) | [指南](../tutorials/signal/application/refusal) |
| `safety` — 应用信号 | `safety` 检测请求或模型答案中的有害内容，可选地按指定的危害类别检测。 | [`config/fragments/signal/safety/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/signal/safety/) | [指南](../tutorials/signal/application/safety) |
| `systemone` — 原语信号 | `systemone` 向决策模型提出一个你编写的类型化问题，再把答案变成一个路由事实。 | [`config/fragments/signal/systemone/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/signal/systemone/) | [指南](../tutorials/signal/systemone) |
| `turn-relation` — 应用信号 | `turn_relation` 询问决策模型，当前用户轮次与之前的对话是什么关系。 | [`config/fragments/signal/turn-relation/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/signal/turn-relation/) | [指南](../tutorials/signal/application/turn-relation) |
| `user-feedback` — 应用信号 | `user_feedbacks` 读取当前用户轮次对上一个答案的反馈。 | [`config/fragments/signal/user-feedback/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/signal/user-feedback/) | [指南](../tutorials/signal/application/user-feedback) |

### 选择器

| 家族和类型 | 用于 | 可复用片段 | 指南 |
| --- | --- | --- | --- |
| `latency-aware` — 选择器 | 要选出最快的合格候选，只按延迟为 Multi Factor 设置权重。 | [`config/fragments/algorithm/selection/latency-aware.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/algorithm/selection/latency-aware.yaml) | [指南](../tutorials/algorithm/selection/latency-aware) |
| `multi-factor` — 选择器 | `multi_factor` 从质量、延迟、成本和负载中选择一个候选。 | [`config/fragments/algorithm/selection/multi-factor.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/algorithm/selection/multi-factor.yaml) | [指南](../tutorials/algorithm/selection/multi-factor) |
| `random` — 选择器 | `random` 从决策的合格候选中均匀随机选择一个模型。 | [`config/fragments/algorithm/selection/random.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/algorithm/selection/random.yaml) | [指南](../tutorials/algorithm/selection/random) |
| `static` — 选择器 | `static` 提供确定性的模型选择，无需指标或已学习状态。 | [`config/fragments/algorithm/selection/static.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/algorithm/selection/static.yaml) | [指南](../tutorials/algorithm/selection/static) |
| `systemone` — 选择器 | `systemone` 询问 System One 模型，路由决策的哪个 `modelRefs` 应该回答请求。 | [`config/fragments/algorithm/selection/systemone.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/algorithm/selection/systemone.yaml) | [指南](../tutorials/algorithm/selection/systemone) |

### 执行器

| 家族和类型 | 用于 | 可复用片段 | 指南 |
| --- | --- | --- | --- |
| `escalate` — 执行器 | `escalate` 按顺序逐个调用决策的候选，返回它接受的第一个答案。 | [`config/fragments/algorithm/looper/escalate.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/algorithm/looper/escalate.yaml) | [指南](../tutorials/algorithm/looper/escalate) |
| `fusion` — 执行器 | `fusion` 让多个模型回答请求，并由评判模型合成一个最终答案。 | [`config/fragments/algorithm/looper/fusion.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/algorithm/looper/fusion.yaml) | [指南](../tutorials/algorithm/looper/fusion) |
| `ratings` — 执行器 | `ratings` 调用每个候选模型，并为每个成功的模型返回一个 OpenAI 兼容 choice。`max_concurrent` 限制并行工作；它不限制执行的候选总数。 | [`config/fragments/algorithm/looper/ratings.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/algorithm/looper/ratings.yaml) | [指南](../tutorials/algorithm/looper/ratings) |
| `remom` — 执行器 | `remom` 在有界轮次中运行多个候选模型，并将它们的响应合成为一个答案。 | [`config/fragments/algorithm/looper/remom.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/algorithm/looper/remom.yaml) | [指南](../tutorials/algorithm/looper/remom) |
| `workflows` — 执行器 | `workflows` 在一个 OpenAI 兼容模型名称背后运行有界的多步 Router Flow。 | [`config/fragments/algorithm/looper/workflows.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/algorithm/looper/workflows.yaml) | [指南](../tutorials/algorithm/looper/workflows) |

### 插件与包

| 家族和类型 | 用于 | 可复用片段 | 指南 |
| --- | --- | --- | --- |
| `content-safety` — 插件包 | 内容安全将受支持的路由局部安全插件组合成一个可复用策略。 | [`config/fragments/plugin/content-safety/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/plugin/content-safety/) | [指南](../tutorials/plugin/content-safety) |
| `context` — 路由插件 | `context` 是组装请求上下文的插件。 | [`config/fragments/plugin/context/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/plugin/context/) | [指南](../tutorials/plugin/context) |
| `fast-response` — 路由插件 | `fast_response` 是立即返回确定性回退消息的路由局部插件。 | [`config/fragments/plugin/fast-response/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/plugin/fast-response/) | [指南](../tutorials/plugin/fast-response) |
| `header-mutation` — 路由插件 | `header_mutation` 是添加、更新或删除下游标头的路由局部插件。 | [`config/fragments/plugin/header-mutation/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/plugin/header-mutation/) | [指南](../tutorials/plugin/header-mutation) |
| `masking` — 路由插件 | `masking` 是一个路由局部插件：在请求编码并发往模型提供方之前，检测发往提供方的请求中的个人数据（邮箱、电话号码、姓名及其他配置的实体类型），并把每处替换为确定性的占位符，例如 `[EMAIL_ADDRESS_0]`。 | [`config/fragments/plugin/masking/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/plugin/masking/) | [指南](../tutorials/plugin/masking) |
| `prompt-cache` — 路由插件 | `prompt_cache` 是在匹配的路由上插入 Anthropic prompt-cache 断点的路由局部插件。 | [`config/fragments/plugin/prompt-cache/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/plugin/prompt-cache/) | [指南](../tutorials/plugin/prompt-cache) |
| `request-params` — 路由插件 | `request_params` 是在转发到后端之前校验并裁剪 OpenAI Chat Completions 请求正文的路由局部插件。 | [`config/fragments/plugin/request-params/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/plugin/request-params/) | [指南](../tutorials/plugin/request-params) |
| `response-cache` — 路由插件 | `response_cache` 是复用精确或语义兼容的先前响应的路由局部插件。 | [`config/fragments/plugin/response-cache/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/plugin/response-cache/) | [指南](../tutorials/plugin/response-cache) |
| `response-guard` — 路由插件 | `response_guard` 是一个路由局部插件，按它所检查的信号拦截或标注模型的回答。 | [`config/fragments/plugin/response-guard/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/plugin/response-guard/) | [指南](../tutorials/plugin/response-guard) |
| `router-replay` — 路由插件 | 使用 Router Replay 在 Dashboard 的 **Requests** 页面检查请求：所选路由、模型、token 用量、响应和工具轨迹。 | [`config/fragments/plugin/router-replay/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/plugin/router-replay/) | [指南](../tutorials/plugin/router-replay) |
| `system-prompt` — 路由插件 | `system_prompt` 是在匹配流量上插入或修改系统提示词的路由局部插件。 | [`config/fragments/plugin/system-prompt/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/plugin/system-prompt/) | [指南](../tutorials/plugin/system-prompt) |
| `tools` — 路由插件 | `tools` 是允许、阻止或移除请求工具，并由决策模型过滤或添加请求所需工具的路由局部插件。 | [`config/fragments/plugin/tools/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments/plugin/tools/) | [指南](../tutorials/plugin/tools) |

<!-- END GENERATED CONFIGURATION CATALOG -->

## 最小示例 {#minimal-example}

```yaml
version: v0.5
listeners:
  - name: http-8899
    address: 0.0.0.0
    port: 8899
    timeout: 300s
providers:
  defaults:
    model: local/general
  models:
    - name: local/general
      provider_model_id: my-served-model
      backend_refs:
        - name: primary
          endpoint: host.docker.internal:8000
          protocol: http
          provider: vllm
      capabilities: [chat]
recipes:
  - name: default
    strategy: priority
    signals:
      keywords:
        - name: needs_explanation
          operator: OR
          keywords: ["explain", "walk me through"]
    decisions:
      - name: explanatory_answer
        description: Prefer an explanatory answer when the request asks for one.
        priority: 100
        rules:
          operator: AND
          conditions:
            - type: keyword
              name: needs_explanation
        modelRefs:
          - model: local/general
global:
  services:
    observability:
      metrics:
        enabled: true
```

### 模型配置 {#model-configuration}

模型可以从内置目录继承身份和推理，或在本地定义私有模型。此目录支持的示例让所选 Provider 映射提供原生模型 ID、协议、推理传输和请求路径：

```yaml
providers:
  defaults:
    model: production
    reasoning_effort: medium
  models:
    - name: production
      catalog: openai/gpt-5.6-sol
      backend_refs:
        - provider: openai
          auth: {api_key_env: OPENAI_API_KEY}
```

`name` 仍是本地 Router 别名。私有或新发布的模型省略 `catalog`，并可以在该别名下定义自己的 Model Card 和推理契约。

- [配置模型](model-configuration)是起点。
- [模型配置模式](model-configuration-patterns)比较目录、自定义、推理、provider 和副本组合。
- [模型与 provider Day-0 指南](../community/model-provider-day-0-support.md)面向向仓库目录添加支持的贡献者。

:::tip 信号失败时
默认情况下，失败或迟到的信号所对应的条件不匹配。在决策上设置 `rules.on_unknown` 可以改变这一行为；见[决策](../tutorials/decision/overview)。
:::

## 校验并启动服务 {#validate-and-serve}

```bash
vllm-sr config validate --config config.yaml
vllm-sr serve --config config.yaml
```

校验会在 Router 启动之前捕获 schema 错误、未解析的引用、不兼容的配方边界、无效的 provider 绑定，以及不支持的插件或算法设置。

:::tip 可移植的配方
对于不带模型共享的配方，请把 `recipes[].decisions[].algorithm.minimum_candidates` 设为该决策所需的最小模型池。空配方仍然有效；发布入口时，如果分配的模型数量不足，发布会失败。
:::

## 环境引用和密钥 {#environment-references-and-secrets}

将凭据保留在 YAML 文件之外：

```yaml
api_key: ${MODEL_API_KEY}
```

| 形式 | 展开为 |
| --- | --- |
| `${VAR}`、`$VAR` | `VAR` 的值 |
| `${VAR:-default}` | `VAR` 未设置或为空时取 `default` |
| `${VAR-default}` | `VAR` 未设置时取 `default` |
| `$$` | 字面的 `$` |

- `VAR` 是大写名称：由 `A`-`Z`、数字和 `_` 组成，且不以数字开头。其他 `$` 文本保持原样，例如 `$100`、模板中的 `{{range $i := ...}}` 或 `${user_content}` 占位符。
- 自定义配方必须用 `--recipe-env NAME` 显式授权它需要的主机变量。
- 在 Kubernetes 上，把敏感值放入 Secret，而不是 ConfigMap 或 Helm values。见[安全加固](security-hardening)。

## 入口与配方 {#entrypoints-and-recipes}

- **一个配方：** 不需要入口。该配方就是默认配方，并以 `vllm-sr/auto` 发布。
- **多个配方：** `entrypoints` 映射它们的公共模型名，且恰好一个 chat 入口标记 `default: true`。只有当某个入口命名了 `vllm-sr/auto` 时，它才会被发布。

名字没有隐含含义：名为 `MoM` 的配方只是一个名字。

```yaml
recipes:
  - name: balanced
    decisions: []
  - name: private
    decisions: []
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: balanced
    default: true
  - model_names: [acme/private]
    recipe: private
```

| 字段 | 含义 |
| --- | --- |
| `entrypoints[].model_names` | 公共模型别名。 |
| `entrypoints[].recipe` | 这些别名进入的配方。 |
| `entrypoints[].default` | 标记默认的 chat 入口。 |
| `entrypoints[].review_model` | 同一 API 命名空间内另一个入口的模型名，用于 agent 审批审查。目标入口不能有自己的 `review_model` 或 `memory_model`。见[代我审批](agent-harness-features#approve-for-me-reviews)。 |
| `entrypoints[].memory_model` | 同一 API 命名空间内另一个入口的模型名，用于 agent 记忆的提取与整合。目标入口不能有自己的 `review_model` 或 `memory_model`。见[Codex 记忆](agent-harness-features#codex-memories)。 |
| `entrypoints[].allow_lossy_translation` | 允许此 chat 入口的请求接受的有损转换，替代 `global.router.allow_lossy_translation`；`[]` 表示不接受任何损失。见[一个网关服务 Claude Code 和 Codex](agent-harness-router#one-gateway-for-claude-code-and-codex)。 |
| `entrypoints[].protection.identity` | 可选。此 chat 入口请求的防护身份请求头，整体替代 `global.router.learning.protection.identity.headers`；`{}` 读取各 harness 自己发送的请求头。`identity.body` 和 `identity.synthesize` 保持全局设置。见[一个网关服务 Claude Code 和 Codex](agent-harness-router#one-gateway-for-claude-code-and-codex)。 |
| `recipes[]` | 一个配方的策略：信号、投影、决策、算法、插件、缓存、学习和路由状态。 |

Provider、存储和模型目录中的部署可以共享，而不会让策略状态跨越配方边界。具体的 provider 模型名会跳过配方：它绕过信号、决策、插件、缓存、学习和会话路由。

## 默认值与覆盖 {#defaults-and-overrides}

默认值位于 `global`；配方覆盖它们，决策再覆盖所属配方：

| 设置 | 默认值所在 | 覆盖者 |
| --- | --- | --- |
| Strategy 和 fallback | `global.router.strategy`、`global.router.fallback` | 每个配方的 `strategy` 和 `fallback`；决策的 fallback |
| 插件 | `global.plugins` | 配方的 `plugins`，然后是决策的 `plugins` |
| 回答信号的部署 | `global.model_catalog.bindings` | 配方的 `model_bindings`，然后是规则的 `deployment` |

- **配方之间互不继承。** 每个配方都根据 `global` 解析自己的设置。
- **部分覆盖。** `fallback: {enabled: false}` 保留其余 fallback 默认值。运行时的 strategy 默认值为 `priority`。
- **插件按类型逐字段合并。** 映射逐键合并；列表或标量会替换下层的值。
- **未匹配的请求。** 没有匹配决策的请求运行其配方分层后的插件；请求具体模型时运行 `global.plugins`，但跳过需要配方的部分：响应缓存、context 插件的检索、`response_guard` 和 masking。
- **模型事实。** `capabilities`、`modalities`、`context_window_size`、`max_output_tokens` 和 `loras` 放在模型的 `providers.models[]` 条目上。

如果没有决策匹配，配方使用 `providers.defaults.model`。虚拟入口名永远不会到达后端。

- [模型、入口与服务](../tutorials/global/models-entrypoints-serving)介绍内置虚拟模型、CLI 服务、后端绑定、分叉、打包和迁移。
- [虚拟模型](../tutorials/global/entrypoints-and-recipes)提供完整的 schema。

### 配方候选要求 {#recipe-candidate-requirements}

可在配方上声明以下可选候选要求：

```yaml
candidate_requirements:
  capabilities: declared
  context: known_limits
```

| 要求 | 候选在以下情况下合格 |
| --- | --- |
| `capabilities: declared` | 它声明支持请求的任务（包括工具和图像输入），并且提供方协议兼容。 |
| `context: known_limits` | 估算的输入加上输出预留不超过它声明的上限。只有在去掉估算中为结构化数据和媒体预留的余量后仍放不下时，请求才会被拒绝。 |

省略某个字段会保留该维度默认的兼容行为。

- **必须有输出上限。** 请求要么自己设置上限，要么由决策把 `request_params.default_max_tokens` 设为正整数或 `auto`。该默认值只在调用方未设置上限时生效，`max_tokens_limit` 仍会限制它。
- **缺少事实会使候选不合格**，缺少输出上限也一样。模型的最大输出从不用作请求默认值。
- **输入是估算的**，多模态内容尤其如此。这不是对提供方 token 容量的精确保证。

例如，决策可以通过现有插件提供输出上限：

```yaml
plugins:
  - type: request_params
    configuration:
      default_max_tokens: 4096
      max_tokens_limit: 8192
```

若希望在调用方未设置上限时使用每个模型可用的输出容量：

```yaml
algorithm:
  type: multi_factor
  multi_factor:
    expected_output_tokens: 4096
plugins:
  - type: request_params
    configuration:
      default_max_tokens: auto
```

使用 `auto` 时，Router 请每个候选的后端渲染完整的提供方请求（不生成回答），并在请求最终改动后再检查一次。随后它根据真实的输入长度分配 `min(max_output_tokens, context_window - input_tokens)`。

:::warning `auto` 需要支持渲染的 vLLM 后端

- 显式的 `vllm` provider、每个模型一个后端、OpenAI Chat 格式，以及声明的上下文和输出上限；
- 后端的 `/v1/chat/completions/render` API，需在支持它的 vLLM 版本上用 `vllm serve --enable-scale-out` 启用；
- 仅支持文本和工具请求：不支持多模态输入、提供方截断、LoRA、Looper 或影子派发。

后端上限小于声明值属于配置错误。渲染 API 不可用或无效时，会明确报错。
:::

- **调用方的上限优先。** 调用方显式设置的上限保持原有行为，不需要渲染调用；`max_tokens_limit` 仍会限制预算。
- **`expected_output_tokens` 是成本预测，不是上限。** `multi_factor` 与 `auto` 一起使用时需要它，其值受调用方上限或每个候选的容量约束。没有它时，其他请求沿用通常的成本计算。
- **溢出。** 能放下的请求绝不会因为长度估算而被截断。如果所有兼容候选都溢出，Router 会应用一次已配置的上下文压缩，再用后端检查结果；没有压缩策略时，溢出仍是错误。
- **Preview。** 它报告 `execution_required`，因为它没有完整的提供方请求。

对于 `multi_factor`，`latency_metric: ttft` 比较首 token 延迟，`tpot` 比较每个输出 token 的耗时；见 [Multi Factor](../tutorials/algorithm/selection/multi-factor)。

用 `vllm-sr config schema --section recipes.candidate_requirements` 查看当前契约。DSL 的 `ROUTING` 块支持同样的对象，Kubernetes CRD 也为每个配方保留它。

### 回放采集默认值与决策覆盖 {#replay-capture-defaults-and-decision-overrides}

| 位置 | 设置什么 |
| --- | --- |
| `global.services.router_replay` | 共享存储和保留时间。 |
| 任何层都没有 `router_replay` 插件 | 记录每个请求的路由数据，不含请求或响应文本，只含运行的名称和它的工具名。 |
| `global.plugins` 中的 `router_replay` 插件 | 是否开启采集，以及采集默认值。 |
| 配方或决策的 `router_replay` 插件 | 只覆盖它设置的字段。`enabled: false` 在该处关闭采集；默认关闭时，`enabled: true` 可单独开启。 |

- **提示词文本。** `prompt_capture` 说明记录在路由证据之外保留什么。默认的 `none` 不保留任何请求或响应文本，也不读取任何内容检查个人数据。`raw` 不经检查地保留采集开关允许的文本。`verified` 只在 PII 规则确认提示词不含个人数据后保留提示词，检测到 PII 或状态未知时省略它；没有 PII 检测器时，提示词会被省略，而不是阻止启动。`capture_personal_data` 是已弃用的写法：`false` 加载为 `verified`，`true` 加载为 `raw`，并给出警告。
- **工具结果**保持脱敏，除非设置 `capture_tool_results: true`，而它只在 `prompt_capture: raw` 下存储结果。
- **会话名。** 运行的名称（harness 的标题或 `/rename`）无论 `prompt_capture` 如何设置都会保留。无头运行的首个提示词截断到 120 字符后，仅在记录保留该提示词时用作名称。`capture_session_name: false` 则不保留。
- **工具历史。** 每次工具调用的名称和结果状态、每个请求提供的工具名，以及每个子 agent 的类型，无论 `prompt_capture` 如何设置都会保留，但不含参数、结果、schema 或描述；`capture_tool_names: false` 则不保留。
- **被拒绝的请求**如果还没有选中决策，使用其配方的采集默认值。

这些设置不控制其他存储或后端的数据保留。全部字段见 [Router Replay](../tutorials/plugin/router-replay)，或运行 `vllm-sr config schema --section global.services.router_replay`。

## 配置工作流 {#configuration-workflows}

Canonical 文档可以通过本地 CLI 和 YAML、Dashboard、Helm 或 `vllm-sr serve --target k8s`、Kubernetes Operator，或路由 DSL 编写和应用。

| 页面 | 内容 |
| --- | --- |
| [配置工作流](configuration-workflows) | 哪个界面负责文档的哪一部分，以及如何避免相互竞争的事实来源。 |
| [配置契约](configuration-contract) | 生成的 schema、Router 的发现与校验 API，以及工具和 Agent 的安全编写循环。 |
| [配置管理](configuration-management) | 变更如何在运行中的 Router 上生效、拒绝如何报告，以及如何回滚。 |

## 参考来源 {#reference-sources}

- [`config/config.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/config.yaml) 是详尽的 canonical 示例。
- [`config/fragments/`](https://github.com/vllm-project/semantic-router/tree/main/config/fragments) 包含可复用的信号、决策、算法和插件片段。
- [Providers 与路由教程](./global-settings)描述共享运行时配置。
- [统一配置契约 v0.3](../proposals/unified-config-contract-v0-3) 记录 v0.5 结构所基于的设计。
- [配置契约](configuration-contract) 是当前 Router 构建的实时发现和校验契约。

避免将详尽示例复制为应用配置。从描述部署的最小文档开始，然后仅添加它使用的能力和服务。
