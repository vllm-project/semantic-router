---
is_mtpe: false
translation:
  source_commit: "bc5c6bfb747ffe9c5f35d98b203427dada8c4c56"
  source_file: "docs/tutorials/plugin/router-replay.md"
  outdated: false
---

# 路由回放

## 概览 {#overview}

使用路由回放在 Dashboard 的 **Requests** 页面检查请求：选中的路由、模型、token 用量、响应和工具轨迹。存储在 `global.services.router_replay` 中配置，开关和采集默认值在 `global.plugins` 的 `router_replay` 插件中配置；配方或决策的 `router_replay` 插件只需覆盖不同的采集字段。

## 解决什么问题？ {#what-problem-does-it-solve}

回放把请求级的证据集中在一起，便于理解一次路由选择，并跨请求追踪一段对话。

## 何时使用 {#when-to-use}

需要请求历史来检查或排查问题时，启用回放。请根据允许保留的数据，选择保留期限和采集上限。

## 配置 {#configuration}

### 重启后保留记录 {#keep-records-across-restarts}

五个内置 MoM 配方（包括 Vault）都默认启用 PostgreSQL 回放。本地 `vllm-sr serve` 会管理 PostgreSQL 及其持久卷。使用其他部署方式时，请在[共享的回放服务](../learning/memory-and-replay#configuration)中配置 PostgreSQL 连接。

通用的 `memory` 存储适合临时检查，但 Router 重启或重新加载配置时会丢失记录。需要持久的历史时，请使用 PostgreSQL 或 Redis，并为打算保留的数据设置保留期限。

### 设置共享的采集默认值 {#set-shared-capture-defaults}

```yaml
global:
  services:
    router_replay:
      store_backend: postgres
  plugins:
    - type: router_replay
      configuration:
        enabled: true
        prompt_capture: none
        capture_request_body: true
        capture_response_body: true
        capture_tool_results: false
        max_records: 10000
        max_body_bytes: 4096
        max_tool_trace_steps: 100
```

没有 `router_replay` 插件时，回放保持关闭。`global.plugins` 中的插件保存共享的采集默认值；配方的插件覆盖它们，决策的插件再覆盖其配方的插件，逐字段生效。存储、保留期限和异步写入属于全局服务设置。

| 采集设置 | 默认值 |
| --- | --- |
| `prompt_capture` | `none`：只保留路由数据 |
| 请求体和响应体 | 在 `raw` 下采集 |
| 工具结果 | 脱敏 |
| `max_records` | 10,000 |
| `max_body_bytes` | 每个 body 4,096 字节 |
| `max_prompt_bytes` | 未设置时：设置了 `max_tool_trace_bytes` 则提示词沿用它的上限，否则 65,536 字节（64 KiB），在 `raw` 和 `verified` 下 |
| `max_tool_trace_bytes` | 未设置时：每个工具文本字段 65,536 字节（64 KiB），包括原始副本，在 `raw` 下 |
| `max_tool_trace_total_bytes` | 未设置时：每条记录的轨迹步骤共 262,144 字节（256 KiB），前提是 `max_tool_trace_bytes` 也未设置 |
| `max_tool_trace_steps` | 100 |

### 选择记录保留的内容 {#choose-what-a-record-keeps}

`prompt_capture` 决定记录在路由数据之外还保留什么。路由数据包括决策、模型、信号、分数、耗时、token 用量和各类 ID。

| 模式 | 记录保留 | 是否读取提示词检查个人数据 |
| --- | --- | --- |
| `none`（默认） | 只保留路由数据 | 否 |
| `raw` | 采集开关允许的请求和响应文本，原样保存 | 否 |
| `verified` | 只保留提示词，且要等配方的 `pii` 规则完整读过并确认不含个人数据 | 是，在决策模型上读取 |

- **`none`** 不保留任何请求或响应文本，无论 `capture_request_body`、`capture_response_body`、`capture_tool_results` 和影子的 `capture.enabled` 如何设置；它也不读取任何内容检查个人数据，因此回放不会给决策模型增加工作。
- **`raw`** 不经检查就保留采集开关允许的内容，因此记录可能包含密钥和个人数据。请用 `replay.read` 和 `replay.detail` 限制谁能读取，并选择保留期限。记录保留的提示词以[它的上限](#bound-the-prompt)为限；除非设置了 `max_prompt_bytes` 或 `max_tool_trace_bytes`，上限为 64 KiB。请求的工具轨迹也会保留每个用户轮次，以[轨迹的上限](#bound-the-trace)为限：除非另行设置，每个字段 64 KiB，每条记录的步骤共 256 KiB。
- **`verified`** 见[不把个人数据写入回放](#keep-personal-data-out-of-replay)。

`capture_personal_data` 是这项设置已弃用的写法。Router 会把它当作 `prompt_capture` 加载，并给出 `renamed_field` 警告；`vllm-sr config migrate` 会改写它：

| 原来的写法 | 加载为 |
| --- | --- |
| `capture_personal_data: false` | `prompt_capture: verified` |
| `capture_personal_data: true` | `prompt_capture: raw` |
| 两个字段都没写 | `prompt_capture: none`：记录只保留路由数据。要保留这类配置以前保留的文本，请设置 `prompt_capture: raw`。 |

### 限制某个决策的采集 {#limit-capture-on-a-decision}

把这个片段加入决策的 `plugins`，记录有上限的请求摘录，不记录响应文本：

```yaml
plugins:
  - type: router_replay
    configuration:
      enabled: true
      prompt_capture: raw
      capture_request_body: true
      capture_response_body: false
      max_body_bytes: 4096
      max_tool_trace_bytes: 4096
      max_tool_trace_steps: 100
```

上限的计算方式：

- **按 UTF-8 字节计算**，适用于 body 和结构化文本。摘录在完整字符处结束，因此可能比上限略短。
- **被截断的原始 body** 可能不再是完整的 JSON；请检查它的截断标志。
- **提示词**有自己的上限 `max_prompt_bytes`；没有任何一层设置它时，沿用 `max_tool_trace_bytes` 的上限，见[限制提示词](#bound-the-prompt)。上面的片段中，提示词按 `max_tool_trace_bytes` 保留 4,096 字节。被截断的提示词带有 `prompt_truncated: true`，并在 `prompt_original_bytes` 中记录完整提示词的字节数、在 `prompt_original_sha256` 中记录其 SHA-256，因此记录仍能标识它。
- **工具轨迹**有自己的上限，与请求体和响应体分开。`max_tool_trace_bytes` 限制每个结构化文本字段：工具定义，以及每个轨迹步骤的文本、参数和输出。`max_tool_trace_total_bytes` 限制一条记录所有步骤的总和。被截断的步骤带有 `truncated: true`。像上面的片段这样设置 `max_tool_trace_bytes` 时，步骤的原始副本保持完整，轨迹也没有总上限；见[限制轨迹](#bound-the-trace)。

在 `raw` 和 `verified` 下，body 开关覆盖的范围如下（在 `none` 下，记录不保留任何文本）：

- **`capture_request_body: false`** 让记录不含任何请求文本：请求体、提示词、工具定义，以及工具轨迹中的每个请求步骤，包括用户轮次、工具参数和工具结果。
- **`capture_response_body: false`** 对响应同样处理：响应体、轨迹中的回答和工具调用、幻觉片段摘录，以及失败的回退尝试中提供方返回的内容；这些尝试只保留状态码和固定的原因。
- **始终保留：**步骤类型、工具名、调用 ID、结果状态和路由元数据。以这种方式省略的文本直接缺失，不标记为 `content_redacted`，因此 Dashboard 显示为未采集。

各层如何组合：

- **让某个决策退出采集**：设置 `configuration: {enabled: false}`。
- **修改整个部署的默认值**：在 `global.plugins` 的 `router_replay` 插件上设置 `enabled: false`，或者不写这个插件。配方或决策仍可单独开启。
- **省略的字段沿用**更通用一层的值。显式的 `false` 是一次覆盖；`max_prompt_bytes: 0`、`max_tool_trace_bytes: 0`、`max_tool_trace_total_bytes: 0` 或 `max_tool_trace_steps: 0` 会取消对应的上限。没有任何一层设置 `max_prompt_bytes` 时，提示词的上限按[限制提示词](#bound-the-prompt)所述回退；没有任何一层设置 `max_tool_trace_bytes` 时，轨迹按[限制轨迹](#bound-the-trace)所述使用默认上限。
- **在选出决策之前**，被拒绝的请求使用其配方的采集默认值；选出决策后，决策的覆盖才生效。

这些设置不会改变提供方的保留策略，也不会删除已有记录。

:::note 零值
显式的 `max_body_bytes: 0` 回退为 4,096 字节；对 memory 存储，`max_records: 0` 回退为 200 条记录。`max_prompt_bytes: 0` 与工具轨迹的上限一样，表示取消上限。这些零值会覆盖继承来的值，所以要继承某个字段，请省略它。
:::

### 限制提示词 {#bound-the-prompt}

在 `raw` 和 `verified` 下，记录保留的提示词以一个上限为限，取下列第一条适用的：

1. **`max_prompt_bytes`**，取自设置了它的最具体的一层：先是决策，再是其配方，最后是 `global.plugins`。显式的值优先于下面的回退，即使更具体的一层设置了 `max_tool_trace_bytes` 也是如此；`0` 保留完整提示词。
2. **`max_tool_trace_bytes`**，按各层组合后的值，前提是没有任何一层设置 `max_prompt_bytes` 且它大于 `0`。在 `max_prompt_bytes` 出现之前，它就限制着提示词，因此这类配置保持原来的上限。
3. 其余情况为 **65,536 字节（64 KiB）**。

要让提示词的上限与工具轨迹分开，请同时设置两者：

```yaml
max_tool_trace_bytes: 262144 # 工具定义和轨迹步骤
max_prompt_bytes: 65536 # 提示词；0 保留完整提示词
```

:::note 升级
`max_prompt_bytes` 是新增的设置。没有任何一层设置它时：

- **`max_tool_trace_bytes` 大于 `0` 的配置**保持原来的提示词上限。
- **两个上限都没设置**（或 `max_tool_trace_bytes: 0`）**的 `raw` 或 `verified` 配置**，对更长的提示词只保留前 64 KiB，而以前保留完整提示词。要保留完整提示词，请设置 `max_prompt_bytes: 0`。
- **在 `none` 下**，记录照旧不保留提示词。

另外，影子请求的 `capture.enabled: true` 现在只在 `raw` 下保留影子回答的摘录；在 `verified` 下，结果只保留回答的大小和 SHA-256。见[回放与审计采集](#replay-and-audit-capture)。
:::

### 限制轨迹 {#bound-the-trace}

在 `raw` 下，请求轨迹把每个用户轮次、工具调用和工具结果保留为一个步骤，最多 `max_tool_trace_steps` 个，另有回答的步骤。没有任何一层设置 `max_tool_trace_bytes` 时，有两个默认上限：

- **每个文本字段 65,536 字节（64 KiB）：**工具定义，每个步骤的文本、参数和输出，以及步骤对参数和输出的原始副本（`raw_arguments`、`raw_output`）。被截断的步骤带有 `truncated: true`；原始副本也被截断时还带有 `raw_truncated: true`。
- **每条记录的步骤共 262,144 字节（256 KiB）**，包括原始副本（`max_tool_trace_total_bytes`）。超出时先丢弃最旧的步骤，与 `max_tool_trace_steps` 的做法相同，轨迹带有 `steps_truncated: true`，丢弃的个数记在 `dropped_step_count` 中。最新的步骤总会保留。

这样一条记录最多保留约 64 KiB 的提示词、64 KiB 的工具定义、320 KiB 的轨迹（单个步骤超过总上限时，即一个步骤的五个字段）以及每个 body 4 KiB：不到 0.5 MiB，因此内存存储中的 10,000 条记录不超过 5 GiB。

任何一层设置的 `max_tool_trace_bytes`（包括 `0`）会让轨迹保持这些默认值出现之前的样子：每个步骤的文本、参数和输出按这个上限截断，原始副本保持完整，供逐字节重放调用的读取方使用，并且没有总上限，除非同时设置了 `max_tool_trace_total_bytes`。任何一层设置的 `max_tool_trace_total_bytes` 在两种情况下都生效，`0` 保留所有步骤。提示词只沿用某一层设置的 `max_tool_trace_bytes`，从不沿用这些默认值。

:::note 升级
这些默认值是新增的：

- **设置了 `max_tool_trace_bytes` 的配置**（包括 `0`）保持原来的轨迹。
- **两个上限都没设置的 `raw` 配置**会把每个工具文本字段（包括原始副本）限制为 64 KiB，把一条记录的步骤限制为共 256 KiB，而以前完整保留。要保留完整轨迹，请设置 `max_tool_trace_bytes: 0`。
- **在 `verified` 和 `none` 下**，记录的轨迹照旧不含文本，因此没有变化。

`vllm-sr config migrate` 不会写入任何上限：依赖完整轨迹的配置需要自己设置 `max_tool_trace_bytes: 0`。
:::

### 不把个人数据写入回放 {#keep-personal-data-out-of-replay}

在全局或某个决策的 `router_replay` 插件上设置 `prompt_capture: verified`，只在请求的提示词不含个人数据时保留它：

- **保留的：**路由证据、模型、信号和检测到的 PII 类型，以及确认不含个人数据的提示词，以[它的上限](#bound-the-prompt)为限。
- **省略的：**请求体和响应体、工具定义和工具轨迹，以及含个人数据的请求的提示词。
- **请求从不等待这项检查。**除非某个路由决策已经用 PII 信号读过提示词，记录会先在不含提示词的情况下写入。随后，配方配置的 PII 规则只读取最新一条用户消息；这次读取没有发现个人数据时，提示词才会加入记录。这类读取同时最多两个，每个最长 30 秒。无法在这段时间内读完的读取不会开始，提示词照旧不加入记录，与读取超时的结果相同：例如按决策模型实测的速度 30 秒读不完的消息；在这一速度测得之前，还包括路由时防护扫描已经超时的消息。

如果没有 PII 证据、`pii` 规则的模型没有给出回答，或者配方没有 `pii` 规则，采集会保守地省略提示词。PII 信号是可选的；配置 PII 信号后，它判定为不含个人数据的请求就可以保留提示词。这些读取与防护一起运行在决策模型上，因此 `verified` 会占用决策模型的时间，而 `none` 和 `raw` 不会。例如：

```yaml
recipes:
  - name: default
    signals:
      pii:
        - name: personal_data
```

### 为开发和审计采集工具结果 {#capture-tool-results-for-development-and-audit}

默认情况下，记录会保留每个客户端工具结果的调用 ID 及其成功或失败，但不保留输出；采集的请求体也会去掉工具结果。无论 PII 信号是否读取工具结果，都是如此。要调试智能体的工具循环，请在全局或某个决策的 `router_replay` 插件上同时设置 `capture_tool_results: true` 和 `prompt_capture: raw`：

```yaml
plugins:
  - type: router_replay
    configuration:
      enabled: true
      prompt_capture: raw
      capture_request_body: true
      capture_tool_results: true
      max_tool_trace_bytes: 16384
```

开启后：

- **每个 `client_tool_result` 步骤**把结果文本存入 `output`，并标记 `content_redacted: false`。
- **采集的请求体**保留工具结果，最多 `max_body_bytes`。
- **`max_tool_trace_bytes`** 限制每条存储的结果；截断时会设置该步骤的 `truncated` 标志。
- **`capture_request_body: false`** 时仍不存储工具结果，因为它们属于请求文本。

:::tip 设置上限
没有任何一层设置 `max_tool_trace_bytes` 时，每条结果保留 64 KiB，一条记录的步骤共保留 256 KiB（[限制轨迹](#bound-the-trace)）。设置 `max_tool_trace_bytes: 0` 时会完整存储结果。较大的工具输出会让记录变大，存储也可能拒绝超出其大小上限的记录。
:::

工具结果是原始的客户端数据，因此：

- **`capture_tool_results: true` 只在 `prompt_capture: raw` 下存储结果。**如果全局默认值或任一决策生效的 `router_replay` 设置把 `capture_tool_results: true` 与 `prompt_capture: verified` 组合在一起，Router 会拒绝加载该配置；在 `none` 下它什么也不存储。
- **掩码路由**从不记录其请求轨迹或请求体。
- **没有 `replay.detail` 的主体**收到的工具结果仍是脱敏的。

除非这些记录本就是有意保留的审计存储，否则生产环境请保持该选项关闭。

:::caution
请求体、响应和工具轨迹可能包含密钥或个人数据。只采集需要的内容，并用 `replay.read` 和 `replay.detail` 限制访问。参见[回放 API 和隐私控制](../../api/router#router-replay)。
:::

## 影子请求 {#shadow}

`shadow` 块把决策已批准请求的一份有上限、按比例抽样的副本发给一组候选模型，并把各自的结果保存在回放记录中。主响应永远不会被改变或延迟，影子请求也只在该决策记录回放时运行。

推广一个模型需要来自生产形态请求的证据：离线评估覆盖不到真实的提示词，灰度发布又会让用户接触未经验证的模型。影子请求填补了这一空白。主模型仍回答每个请求，候选模型的结果则作为不可变的结果存储，供之后比较。

影子副本携带的内容：

- **已批准的请求。**它与构建主请求派发所依据的请求相同，在所有请求插件运行之后生成。
- **影子模型自己的编码。**它经过相同的编码和提供方适配步骤，因此推理控制遵循影子模型的模型族。它的寻址方式与主请求访问该后端时相同，包括 profile 的 `chat_path` 和 Azure OpenAI 的 `api_version` 查询参数。
- **不使用流式。**它总是以非流式发送。
- **Trace 上下文。**传播 W3C 的 `traceparent` 和 `tracestate` 请求头。客户端的请求头（包括 `baggage`）都不传播。
- **不带主请求的凭据。**仅复制 `forward_headers` 明确允许的决策请求头，凭据头留在主请求路径上。每个候选模型仅使用 Router 为其配置的凭据和提供方的 `auth.header`。HTTPS 会验证证书。
- **不跟随重定向。**调用只发往配置的后端地址；重定向响应永远不会被跟随。

适合使用影子请求的场景：

- 候选模型应在灰度发布前用实时流量评估
- 无论影子请求成功、失败还是超时，主响应都必须保持不变
- 这项观测的资源使用必须明确，并按路由设置上限
- 回放或审计工具需要按请求身份关联主请求和影子请求的观测

不要用它影响实时请求、评判输出质量或构建训练集。影子请求只记录结果。

:::note
`shadow` 块取代了 `shadow_dispatch` 插件；`vllm-sr config migrate` 会把后者改写为前者。
:::

### 配置影子请求 {#configure-the-shadow}

在决策的 Replay 插件上声明 `shadow`。父级的 `enabled` 控制记录与派发，`shadow` 本身没有 `enabled` 字段。即使 Replay 已禁用或 `sample_rate: 0`，声明的影子块仍须通过完整校验。

```yaml
plugins:
  - type: router_replay
    configuration:
      enabled: true
      shadow:
        models: [candidate-a, candidate-b]
        sample_rate: 0.05
        execution:
          max_concurrency: 2
          max_queue_size: 8
          timeout: 30s
        budget:
          max_response_bytes: 2097152
          # max_estimated_tokens: 16384
          # max_estimated_cost: 0.01
        capture:
          enabled: false
          max_bytes: 8192
```

下表中 `N` 为配置的模型数量。所有整数上限必须为正数。

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `models` | 必填 | 1–8 个互不重复、非空的逻辑模型名，每个模型必须在 `providers.models` 中有后端。单个候选模型也使用列表。 |
| `sample_rate` | `1.0` | 可选，范围为 `[0, 1]`。整组共享一次抽样决定；`0` 禁用派发。 |
| `execution.max_concurrency` | `2` | 同时进行的候选 HTTP 调用数，由同一配方和决策的所有请求共享。 |
| `execution.max_queue_size` | `8` | 同一配方和决策等待执行的请求组数，由所有请求共享。按组计数，不按候选模型计数。 |
| `execution.timeout` | `30s` | 整组共享的截止时间，包括排队等待和所有候选调用。必须为正时长，最多 `5m`。 |
| `budget.max_response_bytes` | `N × 1048576` | 整组的响应字节预算，在派发前分配给有效候选。最小值为 `2 × N`：每个候选预留一个字节，用于检测超大响应。 |
| `budget.max_estimated_tokens` | — | 可选。单次抽样的 Shadow 候选组的预估输入与预留输出 token 总量上限。 |
| `budget.max_estimated_cost` | — | 可选。单次抽样的 Shadow 候选组最高预估费用，币种使用 `global.services.budgets.currency`（默认 USD）。 |
| `capture.enabled` | `false` | 仅在 `prompt_capture: raw` 且 `capture_response_body: true` 时保存候选文本的有上限摘录。关闭时只保留大小、token 用量和 SHA-256。 |
| `forward_headers` | `[]` | 允许复制的决策请求头，不区分大小写。凭据头不会转发。 |
| `capture.max_bytes` | `N × 4096` | 整组的摘录字节上限，分配给有效候选。 |

配置任一上限后，Router 会估算各候选的输入 token，并按发往后端的输出上限预留输出 token。如果出站请求未指定输出上限，依次使用模型的 `max_output_tokens`、`global.services.budgets.output_reserve_tokens`（默认 4096）。Token 上限比较所有候选的预估输入与预留输出之和。费用上限按各模型费率估价。只配置 token 上限时无需费率。

预估 token 或费用超限、启用费用上限且有候选缺少同币种价格，或请求一次生成多个答案时，Router 跳过整组并在 Replay 记录原因。无法准备的候选单独记为失败，上限只作用于其余候选。配置费用上限后，Replay 会记录已尝试派发的调用的预估费用，有后端用量时按用量计价。实际费用可能有差异。主请求仍按自己的会话和用户预算规则执行。

Responses shadow 以 `store: false` 发送，因此 provider 不保留被 shadow 的提示的副本。

旧的扁平影子字段会被拒绝，请使用上面的嵌套结构。

主模型会从组中排除。其余候选最多各调用一次，不重试；等待并发空位的时间也计入同一截止时间。字节额度在派发前分配，失败时不返还。派发后记录后端返回的 token 用量，缺失用量保持未知。

未被抽中或排除后没有候选的请求只产生指标。算法为执行器（`escalate`、`fusion`、`remom`、`ratings` 或 `workflows`）的决策会在加载配置时拒绝影子请求，因为影子请求只在单模型的提供方派发上运行。

### 失败时放行 {#fail-open-behavior}

请求路径只做一次非阻塞的组准入检查就返回；其余工作都在主请求派发的响应构建完成后，由有上限的工作线程运行。主请求路径从不等待候选响应。候选缓慢或失败时，主响应保持不变。每个候选以一个结果结束：

| 结果 | 原因 |
| --- | --- |
| `completed` | `completed` |
| `failed` | `backend_unresolved`, `credential_unresolved`, `encode_failed`, `timeout`, `queue_timeout`, `canceled`, `router_closing`, `transport_error`, `upstream_status`, `redirect_rejected`, `response_too_large`, `malformed_response` |
| `dropped` | `queue_full`, `replay_queue_full`, `same_as_primary`, `internal_request`, `request_unavailable`, `backend_lacks_capability` |
| `sampled_out` | `sampled_out` |

- **指标。**结果和原因导出为 `sr_shadow_dispatch_total{decision,result,reason}`，另有 `sr_shadow_dispatch_latency_seconds`、`sr_shadow_dispatch_inflight` 和 `sr_shadow_dispatch_queued`。
- **因资源上限造成的丢弃**通过指标和结构化的 `shadow_dispatch_dropped` 事件报告，而不写入回放，因此过载的影子通道不会给回放存储增加负载。

候选在调用模型前会在 Replay 的有界结果队列中预留空间；队列已满时产生 `replay_queue_full`。

### 解读失败 {#interpreting-failures}

`failed` 结果并不总是说明候选模型有问题。请结合结果元数据中的 `status_code`、`attempts` 和截断后的 `error` 一起解读原因：

| 含义 | 原因 | 如何解读 |
| --- | --- | --- |
| 候选模型拒绝了请求 | `upstream_status`（`status_code` 为 4xx） | 影子模型无法接受已批准的请求，例如不支持某个参数，或上下文窗口太小。计入候选模型。 |
| 候选模型的健康或容量 | `upstream_status`（`status_code` 为 5xx）、`timeout`、`transport_error` | 后端不可达、过载，或未在整组的 `execution.timeout` 内完成。这衡量的是部署，不是回答质量。 |
| 候选模型尝试重定向 | `redirect_rejected`（`status_code` 为 3xx） | 后端返回了重定向。Router 从不跟随，因此提示词和影子凭据只到达了配置的后端。请把影子模型指向后端的最终地址。 |
| 候选模型的输出问题 | `malformed_response`、`response_too_large` | 后端作了回答，但响应体不是其线格式的有效响应，或超过了其分得的 `budget.max_response_bytes`。 |
| Router 侧的问题，与候选模型无关 | `backend_unresolved`、`credential_unresolved`、`encode_failed` | Router 无法构建影子调用或为其寻址。请修正配置，并把这些结果排除在候选模型的比较之外。 |

`dropped` 和 `sampled_out` 永远不会进入回放记录。它们表示 Router 选择不发送影子请求，因此不包含关于候选模型的任何信息，只在指标和日志中可见。

### 回放与审计采集 {#replay-and-audit-capture}

每个完成或失败的候选都会在主请求的回放记录中追加一条结果。结果只能追加：

| 部分 | 内容 |
| --- | --- |
| 结果 | `source: shadow_dispatch`、`target: model`、`target_ref: <shadow model>`、判定和原因 |
| 元数据 | 主请求和影子请求的身份；主模型和影子模型及其后端；决策和配方；抽样率；入队、开始和结束时间戳；排队等待和延迟；尝试次数；状态码；响应大小；停止原因；token 数；影子文本的 SHA-256 |

回放脱敏对影子结果的作用与对记录其他部分相同：没有内容权限的查看者能看到路由和耗时字段，但看不到 `target_ref`、`reason` 或 `metadata`。影子请求的 `shadow.capture.enabled` 是它自己的设置，只在 `raw` 下保留摘录，因为只有 `raw` 保留主模型的回答：生成的文本可能重复提示词，而 `verified` 只检查提示词。在 `none` 和 `verified` 下，记录不保留任何摘录。除非回放存储及其读者已获准接触提示词级的内容，否则请保持它关闭。参见片段：
[`config/fragments/plugin/router-replay/shadow.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/plugin/router-replay/shadow.yaml)。

### 导出比较数据集 {#export-a-comparison-dataset}

采集到的结果可以通过 `GET /api/v1/observability/replays/dataset` 变成比较数据集。该端点读取常规回放过滤条件选中的记录，并返回一个带版本的清单，列出每个输入的主请求和影子请求两组结果。

清单由它自己的摘要标识，因此导出时要在请求中给出切分方案：

- **`seed`** 固定切分的分配。
- **每个重复的 `split`** 写作 `name:weight`，例如 `?seed=2026-q3&split=train:8&split=eval:2`。
- **可复现。**相同的记录在相同的种子和切分下会重建相同的清单，包括每个样本落入的切分，因此后来的观测永远不会移动已放置的样本。

```bash
curl -H "Authorization: Bearer $ROUTER_MANAGEMENT_TOKEN" \
  "$ROUTER_MANAGEMENT_URL/api/v1/observability/replays/dataset?recipe=vault&seed=2026-q3&split=train:8&split=eval:2"
```

清单包含的内容：

- **不含文本。**它包含身份、输出摘要和来源，从不包含提示词或响应文本，因此可以和它所支撑的数字一起发布。
- **完整的观测。**观测要么完整进入，要么完全不进入：失败、未完成、输入因截断而丢失或从未记录摘要的请求会被排除，并计入某个排除原因。`counts` 报告保留了什么、丢弃了什么。
- **完整的选择范围。**超过 5000 条记录的选择会被拒绝，而不是分页导出。请收窄过滤条件后重新导出。

实时流量通常由一个配方或决策主导，基于它构建的数据集读起来像是对整个 Router 的结论，实际上只是对该决策的结论。要平衡数据集：

- **`balance_by` 和 `balance_max`** 限制单个分组能贡献多少，可按 `recipe`、`decision` 或 `primary_model` 分组。两者必须同时给出，只给一个会被拒绝。
- **上限保留哪些行由种子决定**，而不是时间，因此平衡后的数据集是对流量的抽样，而不是对到达时间的抽样。
- **因平衡而丢弃的行**和其他排除一样，计入 `balance_cap`。

导出需要 `replay.read`，读取的记录与列表 API 相同。被比较的决策需要设置 `prompt_capture: raw` 并开启请求体采集，因为没有采集请求的观测会以 `request_body_missing` 被排除。

### 把比较交给评判者 {#hand-the-comparison-to-a-judge}

`GET /api/v1/observability/replays/dataset/judge-tasks` 接受与导出相同的选择范围和切分方案，外加一个 `blinding_key`。它返回成对的任务：一个主请求回答对一个影子请求回答，并附上各自收到的请求。

- **两种顺序。**每对都会以交换两侧的方式出现两次，因此偏好先出现的回答的评判者，会表现为两种顺序之间的不一致。
- **盲标签。**每一侧都带有一个不透明的组标签，既不指明模型，也不指明哪一侧是主请求，且每对的标签都不同。
- **密钥。**只有 `blinding_key` 能把标签映射回模型，所以不要让评判者拿到它。它不能等于会被发布的清单种子。

```bash
curl -H "Authorization: Bearer $ROUTER_MANAGEMENT_TOKEN" \
  "$ROUTER_MANAGEMENT_URL/api/v1/observability/replays/dataset/judge-tasks?recipe=vault&seed=2026-q3&split=train:8&split=eval:2&blinding_key=$JUDGE_KEY"
```

只有当请求和两个回答都能哈希回清单中的摘要时，才会构建一对：

- **输入摘要**覆盖去掉顶层模型字段（记录的请求中为 `Model`，客户端请求体中为 `model`）后的请求体，因为存储的请求写明了 Router 把它发给了哪个模型。这个请求体也是评判者读取的 `input`，每个任务都带有它的 `input_digest`。
- **版本。**清单为 `shadow-dataset.v2`，任务为 `shadow-judge-tasks.v2`。`shadow-dataset.v1` 清单会被拒绝。
- **影子文本**来自采集的摘录，因此影子决策需要开启 `shadow.capture.enabled`，并把 `shadow.capture.max_bytes` 设得足以让每个候选的份额容纳完整的回答。

被排除的对按原因计数：

| 原因 | 起因 |
| --- | --- |
| `arm_text_digest_mismatch` | 摘录被截断，或者响应阶段的插件在存储前改写了主请求的回答。 |
| `arm_text_missing` | 这一对完全没有文本。 |
| `input_text_digest_mismatch` | 请求与其摘要不匹配。 |
| `input_text_missing` | 缺少请求。 |

写出了自己模型名的回答会被标记为 `names_own_model`，因为任何标签都无法对评判者隐藏这一点。

这些任务包含提示词和回答文本，因此该路由需要 `replay.detail`，并直接拒绝没有该权限的调用方，而不是对任务脱敏。评判者在 Router 之外运行。

### 发布数据集及其评判 {#publish-the-dataset-and-its-judgments}

`tools/calibration/shadow-dataset` 把清单，以及评判者针对它返回的评判（可选），发布到一个存储目录；任何挂载为文件系统的对象存储都可以。该工具在写入任何内容之前会校验每一项输入：

- **清单**必须与它自己的摘要相符。
- **任务**必须正是清单和盲化密钥根据它们所带的文本生成的任务。密钥只为这项检查而读取，从不发布。
- **评判**必须回答这些任务，且不能包含评判记录未定义的字段。

```bash
make run-shadow-dataset GO_TOOL_ARGS="--dest /mnt/shadow-datasets \
  --manifest $PWD/manifest.json --tasks $PWD/tasks.json --judgments $PWD/judgments.json \
  --blinding-key $JUDGE_KEY"
```

| 内容 | 落盘位置 |
| --- | --- |
| 清单 | `manifests/<digest>/<digest of the file>.json` |
| 评判集 | `judgments/<manifest digest>/<digest of the set>.json` |
| 评判报告 | 评判集旁边的 `.report.json` |

- **清单路径**包含文件自身的摘要，因为清单摘要不包括计数，而同一批样本的两次导出可能排除了不同的内容。
- **报告**统计结果、位置选择，以及有多少对跟随了位置而不是回答。
- **按内容寻址。**每个名称都来自内容，因此重复发布相同的文件不会有任何变化，已发布的名称也永远不会被替换为不同的字节。
- **任务不公开。**评判任务只用于核对评判，从不发布，因为它们包含提示词和两个回答。

不要把数据集放进本仓库。

## 查看结果 {#read-the-results}

在 Dashboard 中打开 **Observe → Requests**，或使用[回放 API](../../api/router#router-replay) 过滤记录并查看会话。每个请求都会标明发送它的编码 Agent Harness、所属会话，以及调用来自主 Agent 还是子代理。**Client** 过滤器保留所选 Harness 或普通 API 客户端的请求；Router 在全部历史上应用它，并在其他过滤器选出的全部请求上统计每个客户端，因此发送大部分流量的脚本不会掩盖较早的 Agent 请求。搜索按请求 ID、配方或会话 ID 查找记录，因此 Agent Harness 发送的会话 ID（例如 Claude Code 的 `x-claude-code-session-id`）能找到该会话的每次调用。记录的页头会说明该请求在会话中的位置。会话路由历史先给出摘要：发起调用的 Agent、作答的模型及次数、模型切换次数、调用的结束情况，以及从第一次调用开始到最后一次调用结束的时长。其下每次调用占一行，当前页面的请求会被标出，模型切换会被高亮。子代理按首次调用的顺序显示为 `subagent 1`、`subagent 2` 等，Agent 身份标头的短哈希在该行的提示中，主对话显示为 `main`。只有 `identity.headers.agent` 指定了该标头时才会记录哈希（见[会话标识](../../api/session-identification)）；未设置时每次调用都显示为 `main`。Codex 的根线程（Agent ID 与会话 ID 相同）显示为 `main`。没有 `replay.detail` 权限的查看者拿不到哈希（与被脱敏的会话策略一致），因此子代理的调用在那里显示为 `hidden`。成本是[根据记录的 token 和配置的费率得出的估算](../../api/router#router-replay)，不是账单。缺失的价格和用量保持未知。

该页面的 **Sessions** 视图按 Harness 会话归组记录。每个会话展开为其 Agent：主 Agent 在前，每个子代理位于启动它的 Agent 之下并显示其类型；每个 Agent 再展开为各轮调用及其决策、模型、耗时和 token。运行标记的调用在请求列表、会话视图和运行页面中共用同一组事件标签：子代理的首次调用、上下文压缩、会话标题或其他内务调用、工具循环、最新一轮中的图片、Guard 拒绝和失败。**Signals by harness** 显示每个 Harness 在已加载的会话中给出了哪些 Agent 信号（会话 ID、子代理及其类型、请求类别、上下文压缩、会话标题或其他内务调用以及图片）、哪些信号其请求从不携带，以及哪些会话因客户端未发送会话 ID 而由 Router 自行标识。工具循环对每个 Harness 都从请求体中识别，因此显示在每一轮调用上，而不在该表中。成本数字按参考模型的标价比较每个请求：它们只是成本估算，不是质量比较；记录的数据不足以支撑的数字显示为短横线并说明原因。

每条记录的 `route_diagnostics` 解释该路由：

| 字段 | 内容 |
| --- | --- |
| `decision_ranking` | 每条记录都有：策略、胜出者的层级、候选池是否按置信度排序以及由哪个决策终止、`runner_up` 及区分两者的键，以及列出比较值的 `reason`。它与 eval API 的报告一致。 |
| `prepared_dispatch` | 仅在详情响应中：主请求派发时发往提供方的确切请求体的带版本回执，包含其线格式、SHA-256 摘要和字节长度，但不含请求体副本。执行器调用和回退尝试不属于它。 |
| `looper` | 保留执行轨迹的执行器请求，例如 `escalate`：有上限的尝试、token 和成本统计、耗时、处置原因和最终尝试。 |
| `signal_deployments` | 对于启用了[部署故障切换](../../system-one/reference/configuration#decision-deployment-fallbacks)且已收到答案的请求阶段自定义 System One 信号，将 `systemone:<rule>` 映射到实际应答的部署。 |
| `stage_timings` | 请求经过的各个阶段，每个阶段有其 `start_ms`（距记录 `timestamp` 的毫秒数）和 `duration_ms`：`memory_load`、`signals`、`decision`、`session_policy`、`selection`、`upstream` 和 `memory_update`。请求未经过的阶段不出现。 |
| `skipped_questions` | 配方中请求阶段的 System One 问题（`systemone` 规则）里该请求没有问的那些，按规则列出原因：`not_needed` 表示没有任何决策、也没有会话策略读取该规则；`tool_turn` 表示工具轮次沿用了其决策，没有问任何问题；`no_input` 表示该规则没有可读的内容。 |

- `prepared_dispatch` 来源于内容，因此没有 `replay.detail` 的响应会省略它。
- 记录的 `timestamp` 在写入记录时取得，即在路由之后，因此各路由阶段的起点是负偏移。`upstream` 和 `memory_update` 在请求结束时补入。
  - `upstream` 从请求派发起，到响应结束为止，包括回退的各次尝试（回退结果记录每次尝试的耗时）。它带有 `first_byte_ms`（第一个响应的响应头返回的时间），流式响应还带有 `first_token_ms`，两者都从记录的 `timestamp` 起算。
  - 只有会话策略为其保存路由记忆的会话才有 `memory_load` 和 `memory_update`。它们的 `outcome` 表示记忆如何读取（`hit`、`miss` 或 `error`），以及响应之后如何写回（`stored`；另一个 Router 已保存了更晚一条指令的记忆时为 `newer_kept`；或 `error`）。
  - 对于 apply 模式的决策，`session_policy` 在 `selection` 之内运行；在 observe 模式下则在其之后。
  - 时间取自单调时钟，精确到微秒。
- `looper` 不包含提示词、工具参数、凭据和原始错误。它的尝试详情需要 `replay.detail`，任何截断都会被标注。
- 响应阶段 System One 信号的应答部署记录在该信号结果的 `metadata.deployment` 中。查看部署详情需要 `replay.detail`。

完整的决策片段见
[`config/fragments/plugin/router-replay/debug.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/plugin/router-replay/debug.yaml)。
