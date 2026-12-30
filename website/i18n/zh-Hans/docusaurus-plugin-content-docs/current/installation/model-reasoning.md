---
is_mtpe: false
title: 模型推理
description: 继承、复用或定义模型推理契约，并从路由决策中选择其 mode 和 effort。
translation:
  source_commit: "9156d5bc1ed9edff626b95a2b8260a77cb1712c5"
  source_file: "docs/installation/model-reasoning.md"
  outdated: false
---

# 模型推理

推理家族告诉 Router 模型如何表示思考控制。它描述原生参数、支持的 mode、可选的 effort 阶梯、默认值和禁用值。所选 Provider 映射随后将该模型契约投影到 Provider 的请求协议上。

## 选择谁拥有家族

| 模型类型 | 配置 | 所有者 |
| --- | --- | --- |
| 目录支持 | 仅设置 `catalog`。 | 内置 Model Card 和 Provider 映射。 |
| 使用已知家族的自定义模型 | 设置 `reasoning.family`。 | 内置推理家族目录。 |
| 使用新家族的自定义模型 | 在 `reasoning` 下设置内联字段。 | 此模型声明。 |
| 自定义透传 | 省略 `reasoning`。 | 上游请求和后端行为。 |

目录支持的 Model 不能覆盖推理。自定义 Model 必须选择内置家族引用或内联定义，二者不能同时使用。

## 复用内置家族

```yaml
providers:
  models:
    - name: private-qwen
      provider_model_id: Qwen3-32B
      reasoning:
        family: qwen3
      backend_refs:
        - provider: vllm
          endpoint: host.docker.internal:8000
          protocol: http
```

在控制面板中，打开 **Models → Backend models**，选择 **Connect model**，选择 Provider，然后选择 **Advanced settings → Reasoning family**。Backend models 页面上的 **Reasoning families** 标签页显示可用 ID 及其原生参数。

## 内联定义自定义家族

当没有匹配的内置家族时，将完整契约附加到自定义 Model：

```yaml
providers:
  models:
    - name: private-reasoner
      provider_model_id: private-reasoner-v2
      reasoning:
        type: reasoning_effort
        parameter: reasoning_effort
        activation_parameter: enable_thinking
        levels: [low, medium, high]
        default: medium
        modes: [enabled, disabled]
        default_mode: enabled
        disabled: none
      backend_refs:
        - provider: vllm
          endpoint: host.docker.internal:8000
          protocol: http
```

Canonical v0.5 没有用户编写的全局家族注册表。旧的 `providers.defaults.reasoning_families` 加上按模型的 `reasoning_family` 组合会迁移到 `providers.models[].reasoning`：内置 ID 变为 `family` 引用，而自定义定义会被内联复制到每个使用它们的自定义 Model 上。

在控制面板中使用 **Add manually** 编写内联家族。将 **Built-in Catalog Model** 和 **Reasoning Family** 留空，然后填写 **Inline Reasoning** 字段。

## 理解内联字段

| 字段 | 必需行为 |
| --- | --- |
| `type` | `chat_template_kwargs`、`reasoning_effort`、`reasoning_mode` 或 `top_level_reasoning_effort` 之一。 |
| `parameter` | 该家族控制的原生请求参数。与 `type` 一起必需。 |
| `levels` | 允许的 effort 名称。基于 effort 的类型必需。 |
| `default` | 默认 effort；设置时必须出现在 `levels` 中。 |
| `modes` | 来自 `enabled`、`disabled` 和 `adaptive` 的任何受支持值。 |
| `default_mode` | 设置 `modes` 时必需，并且必须出现在该列表中。 |
| `disabled` | 用于禁用推理的原生值；必须支持 `disabled` mode。 |
| `activation_parameter` | `reasoning_effort` 的单独开关参数；必须与 `parameter` 不同。 |
| `effort_flags` | 从 effort 名称到布尔参数的高级映射。它需要 `activation_parameter`，并且每个键都必须出现在 `levels` 中。 |

对于 `top_level_reasoning_effort`，`parameter` 必须是 `reasoning_effort`。仅 mode 的家族在决策中不接受 `reasoning_effort`。始终开启的家族不能用 `use_reasoning: false` 选择。

## 在决策中选择推理 {#select-reasoning-in-a-decision}

Model 拥有家族后，配置其决策引用：

```yaml
recipes:
  - name: default
    decisions:
      - name: complex-request
        rules:
          operator: AND
          conditions:
            - type: complexity
              name: needs_reasoning
              label: hard
        modelRefs:
          - model: private-reasoner
            use_reasoning: true
            reasoning_mode: enabled
            reasoning_effort: high
```

effort 必须由家族列出，并且被该 Model 的每个 Provider 绑定允许。`reasoning_mode` 必须与 `use_reasoning` 一致。省略 effort 以使用家族默认值，或在需要一个有效的部署级默认值优先时设置 `providers.defaults.reasoning_effort`。该默认值适用于家族列出它的每个 Model，因此这些 Model 的 Provider 绑定也必须允许它；家族未列出它的 Model 继续使用家族默认值。

在控制面板决策编辑器中，先选择 Model。UI 从其有效家族派生 mode 和 effort 选项，并禁用 Model 或 Provider 不支持的控件。没有家族的自定义 Model 保持为透传模型，并且没有控制面板推理控件。透传模型的路由日志、指标和追踪不报告推理强度，其 `routing_decision` 日志行为 `reasoning_projected: false`。其 Router Replay 记录没有 `reasoning_mode`，只在客户端发送了推理强度时才保留推理强度。

## 替换或保留客户端的 effort {#replace-or-keep-a-clients-effort}

决策的 `use_reasoning` 和 `reasoning_effort` 作用于它路由的每个请求，包括客户端自己设置了 effort 的请求，因为编码智能体每个请求都会发送 effort。需要保留客户端设置的，可以对所有请求或对某个入口这样配置：

```yaml
providers:
  defaults:
    reasoning_effort_policy: always # 默认值；或 when_client_unset、never
entrypoints:
  - model_names: [vllm-sr/own-effort]
    recipe: default
    reasoning_effort_policy: when_client_unset
```

- **哪些算设置了 effort。** Chat 的 `reasoning_effort` 或 `chat_template_kwargs.reasoning_effort`、Responses 的 `reasoning.effort`、Messages 的 `output_config.effort`、思考预算（Messages 的 `thinking.budget_tokens`、Chat 的 `reasoning_budget_tokens`），或关闭思考（Messages 的 `thinking.type: disabled`）。
- **`always`（默认）。** 每个请求都使用决策的推理设置，客户端的 effort 被替换。
- **`when_client_unset`。** 客户端设置了 effort 的请求带着客户端发来的推理设置到达模型，其他请求使用决策的设置。回退候选遵循同样的规则。客户端的 effort 为 `none` 时，如果模型的推理家族有关闭开关，就用该开关关闭思考：GLM 使用 `enable_thinking: false`，Claude 使用 `thinking.type: disabled`。这类模型可能接受 effort `none`，却照样思考。由于 effort 属于客户端，阶梯移动会换到下一个模型，而不会移到同一模型的另一个 effort，那样发出的请求并无不同。以上在 `never` 下同样适用。
- **`never`。** 每个请求都带着客户端发来的推理设置到达模型，与没有推理家族的模型一样：不使用决策的推理设置，不按家族级别截断，越过阶梯两端也不调整 effort。需要保持现有透传行为的路由，可以与使用推理家族的其他路由共用同一批模型。
- **入口的策略**对发往其模型名称的请求替换 `providers.defaults` 中的策略。
- **调用多个模型的决策。** Fusion 或 ReMoM 等决策的每次调用都遵循同一策略。这些调用是 Chat Completions 调用，因此 Messages 客户端的相应设置会先被翻译：`thinking.type: disabled` 变为 effort `none`，`adaptive` 则由模型自行决定。
- **模型接受的 effort。** 请求保留的客户端 effort 若不被模型接受（模型家族的级别中，该模型每个提供方绑定都支持的那些），会改为低于它的最高可接受级别；没有更低的级别时改为最低级别，因为模型可能拒绝它不支持的 effort：接受 `low` 和 `medium` 的模型收到 `high` 时得到 `medium`。决策的 effort 必须是其模型家族列出的级别。
- **关闭思考时的 effort。** 用户关闭思考后（`thinking.type: disabled`），Claude Code 仍会发送 `output_config.effort`。请求保留客户端的推理设置时，Messages 后端会同时收到两者，因为 Claude 的正文和工具调用也按 effort 生成。有些模型（例如 Claude Opus 5）此时最高只接受 `high`，`xhigh` 或 `max` 会被 Anthropic 拒绝，客户端原样收到该错误。其他后端会关闭推理，且不会收到这个 effort。
- **始终思考的模型。** 它的后端会拒绝关闭思考的请求。客户端发送这样的请求时，模型改用其最低 effort；如果客户端同时发送了 `output_config.effort`，则保留该值。Router 通过[模型接受的 effort](#name-the-efforts-a-backend-takes) 识别这样的模型；对 Claude，则看推理家族的 `modes` 是否有 `adaptive` 而没有 `disabled`：即 `claude-effort-always-on`，目录为 Claude Opus 5.5、Sonnet 5.5 和 Fable 5 设置了它。对目录中没有的更新模型，请自行设置。`x-vsr-warnings` 会为提出要求的字段报告 `approximated` 诊断：`thinking.type`、`reasoning.effort` 或 `reasoning_effort`。
- **可观测。** `x-vsr-trace` 的 `reasoning` 成员写明请求发送时的 effort 及其来源，例如 `on;effort=high;source=route` 或 `on;effort=low;source=client`；Router Replay 记录该 effort。发送时思考已关闭的请求显示为 `off`，无论是决策还是客户端关闭的。

## 列出后端接受的 effort {#name-the-efforts-a-backend-takes}

有些后端会拒绝其模型没有的 effort。DeepSeek V4 前面的某个网关接受 `none`、`low`、`high` 和 `max`，对编码智能体默认请求的 `medium` 则返回 `400`。请在模型上列出它接受的 effort：

```yaml
providers:
  models:
    - name: deepseek-v4-pro
      reasoning_efforts: [none, low, high, max]
```

- **其他任何 effort** 都会改为最近的一级，上下同样近时取较高的一级，无论由谁请求：此处 `medium` 以 `high` 发送，DeepSeek 自己的 API 也是这样处理，`xhigh` 以 `max` 发送。只有 `none` 本身会关闭思考。
- **未列出的 `none`** 改为最低的 effort，除非模型的推理家族有关闭开关。拒绝它的后端，其模型总会思考；不带 effort 时，模型会按默认级别思考。
- **Messages 客户端的 `thinking.type: disabled`** 会以 `none` 发给推理家族没有关闭开关或没有家族的模型。没有这个列表时，Router 会拒绝这样的请求。
- **有推理家族时，** 列表会收窄它。家族的级别是对模型有区别的那些 effort。决策只能请求同时在两者中的 effort，Router 在加载配置时检查这一点。

Messages 后端不需要为 effort 列出：Claude 收到 `minimal` 时按 `low` 处理。收到 `none` 时，如果其家族说明可以关闭思考，或者没有家族而列表包含 `none`，则关闭思考，否则使用 `low`。

## 先提高 effort，再换模型 {#raise-the-effort-before-the-model}

`retention.move` 阶梯中，同一模型在每种推理设置下各占一个位置，因此某一级可以先在会话持有的模型上提高 effort，下一级再换模型：

```yaml
modelRefs:
  - {model: claude-sonnet, use_reasoning: true, reasoning_effort: medium}
  - {model: claude-sonnet, use_reasoning: true, reasoning_effort: high, rung: 1}
  - {model: claude-opus, use_reasoning: true, reasoning_effort: high, rung: 2}
retention:
  move: up
```

从第一级 `move: up` 时仍是 Claude Sonnet，并以 `high` 发送请求：会话持有同一模型，不计为模型切换，protection 记录这次移动。如果模型支持[在对话中改变 effort](#change-the-effort-in-a-conversation)，提示缓存也会保留。下一次 `move: up` 才到 Claude Opus；越过最高一级后，Opus 继续升到其家族接受的下一级 effort。`move: down` 先降低 effort 再换模型，`move: next_model` 直接换到下一个模型，keep 让模型保持会话持有的 effort；参见[沿阶梯移动](../tutorials/decision/retention#move-along-a-ladder)。

## 在对话中改变 effort {#change-the-effort-in-a-conversation}

决策可以让对话的下一条指令使用另一个 effort。如果写在请求自身的设置里，整个提示缓存都会失效，OpenAI 还会去掉模型之前的推理。OpenAI 和 Anthropic 都允许把这种变更放在对话里面。只要模型支持，Router 就这样做：

- **OpenAI：** Responses API 上的 [`configuration_update` 项](https://developers.openai.com/api/docs/guides/reasoning#change-reasoning-mid-conversation)，适用于 GPT-6 及之后的模型。
- **Anthropic：** [逐消息 effort](https://platform.claude.com/docs/en/build-with-claude/effort-per-message)，所需的 beta 头由 Router 添加。

变更位于用户的新消息之前。如果 effort 在工具循环中途改变，对 OpenAI 则位于最后一个工具结果之后。请求自身的设置保持对话开始时的值。Router 按对话和模型记住这两者；有共享状态存储时，记在共享存储中。

**启用方式：** `provider: openai` 或 `provider: anthropic` 上的目录模型无需设置。对于网关，或使用自定义名称的模型，请先确认后端接受这种变更，再在该模型的 `capabilities` 中列出 `mid_conversation_effort`。Claude 前面的网关必须转发 `anthropic-beta` 头。

**如果后端拒绝这种变更，** Router 会把 effort 写进请求自身的设置，再发送一次。此后发往该后端的每个请求都直接这样做，直到 Router 重启，并记录日志 `message_effort_refused`。在 Envoy 后面，拒绝会到达客户端，它的下一个请求可以正常通过。

**以下情况下 effort 仍写在请求自身的设置中：** 其他任何模型；对话的第一条指令；harness 压缩历史之后；以及在 Claude 上于工具循环中途改变时，因为 Claude 只在用户的下一条消息处读取新的 effort。

**客户端也可以在自己的对话中改变 effort。** 在支持的模型上，它的 `configuration_update` 或逐消息的 `output_config.effort` 留在原处，并优先于决策的 effort 生效。在其他模型上以决策的 effort 为准；决策没有设置时，使用客户端当前要求的 effort。模型不接受的 effort 会像请求自身的 effort 一样，改为模型接受的级别。

## 查看请求使用的 effort {#see-the-effort-a-request-ran-at}

每个响应都写明其模型收到的 effort，Router 还报告提供方用量统计的推理 token：

| 位置 | 内容 |
| --- | --- |
| `x-vsr-selected-reasoning-effort` | 所选模型回答时使用的 effort，例如 `high`，无论请求把它写在哪里 |
| `x-vsr-ladder-move` | 在 Router Learning protection 下，请求沿阶梯做了什么：`effort_up`、`effort_down`、`model_up`、`model_down`、`keep`、`end`、`hold`、`handoff`、`return` 或 `fresh` |
| `x-vsr-reasoning-tokens` | 缓冲响应中用于推理的输出 token：OpenAI 的 `completion_tokens_details.reasoning_tokens` 或 `output_tokens_details.reasoning_tokens`，Anthropic 的 `output_tokens_details.thinking_tokens` |
| Router Replay | `reasoning_effort`、`reasoning_effort_source`（`route` 或 `client`）、`ladder_move` 和 `cost_accounting.reasoning_tokens` |

流式响应的客户端从流的用量中读取推理 token（在其格式携带时）。

## 经网关发送 effort {#send-the-effort-through-a-gateway}

Router 把 effort 写在后端 provider 读取的位置：OpenAI 是顶层 `reasoning_effort`，Anthropic 是 `output_config.effort` 加自适应思考，vLLM 等模型服务是 `chat_template_kwargs`，`openai-compatible` 后端得到的也是后者。托管模型前面的网关通常读取 OpenAI 的字段，此时在后端上写明其传输方式：

```yaml
backend_refs:
  - name: gateway
    endpoint: https://gateway.example.com/v1
    provider: openai-compatible
    reasoning_transport: top_level_effort
```

`reasoning_transport` 替换 provider 自身的传输方式，可取模型目录中的传输方式：`chat_template_kwargs`、`top_level_effort`、`top_level_boolean`、`top_level_effort_template_switch`、`top_level_effort_boolean_switch`、`reasoning_object`、`thinking_object`、`thinking_object_effort`、`output_config_effort` 和 `deepseek_thinking`。

## 为较小的输出上限关闭推理 {#turn-reasoning-off-for-small-output-limits}

后端会把推理计入请求的输出上限。决策开启推理时，输出上限较小的请求可能把上限全部用于思考，最终没有回答：Messages 响应只有 thinking 块，Chat 响应的 `content` 为 `null`，Responses 响应只有 reasoning 项。设置保留决策推理所需的最小上限：

```yaml
providers:
  defaults:
    reasoning_min_output_tokens: 512
```

- **未表明偏好且上限较小：关闭推理。** 未表明推理偏好、且输出上限低于该阈值的请求，会在模型推理关闭的情况下运行。输出上限指 Messages 的 `max_tokens`、Chat 的 `max_tokens` 或 `max_completion_tokens`，以及 Responses 的 `max_output_tokens`。
- **哪些算作偏好。** 任意类型的 Messages `thinking`；Chat 的 `reasoning_effort`（包括 `none` 和 `minimal`）、`reasoning_budget_tokens`，或 `chat_template_kwargs` 中的 `enable_thinking`、`thinking`、`reasoning_effort` 成员；Responses 的 `reasoning.effort` 或 `reasoning.summary`。单独的 Messages `output_config.effort` 不算，因为它设置的是整个回答的 effort。表明了偏好的请求无论上限多少都照常路由。
- **通过模型自己的控制关闭。** 后端收到模型推理家族的关闭控制，与 `use_reasoning: false` 相同。家族没有关闭控制的模型（例如始终开启的家族）保持推理。回退候选遵循同一规则。
- **其他情况不变。** 没有输出上限、或上限不低于阈值的请求保持决策的推理，thinking 照常返回。不设置或设为 `0`（默认值）时该规则关闭。
- **会报告。** `x-vsr-trace` 的 `reasoning` 成员为 `off;reason=output_budget`，Router Replay 记录的推理模式为 `off`。

## 为带停止序列的请求关闭推理 {#turn-reasoning-off-for-requests-with-stop-sequences}

vLLM 等后端会用停止序列匹配模型生成的全部文本，包括推理。决策为未请求推理的客户端开启推理时，推理中写出的停止序列会在任何回答之前结束请求：Messages 响应只有 thinking 块，停止原因为 `stop_sequence`；Chat 响应的 `content` 为 `null`。因此 Router 会在模型推理关闭的情况下运行这类请求，无需任何配置。

- **设置了停止序列且未表明偏好：关闭推理。** 设置了停止序列（Chat 的 `stop` 或 Messages 的 `stop_sequences`）且未表明推理偏好的请求，会在模型推理关闭的情况下运行，并保留其停止序列。Responses 没有停止序列。
- **表明了偏好的请求照常路由。** 哪些算作偏好见[较小的输出上限](#turn-reasoning-off-for-small-output-limits)一节。表明了偏好的请求保持其决策选择的推理。
- **通过模型自己的控制关闭。** 与较小的输出上限相同：后端收到模型推理家族的关闭控制，家族没有关闭控制的模型保持推理，回退候选遵循同一规则。`request_params` 插件屏蔽 `stop` 的决策不会向后端发送停止序列，因此保持推理。
- **会报告。** `x-vsr-trace` 的 `reasoning` 成员为 `off;reason=stop_sequences`，Router Replay 记录的推理模式为 `off`。如果请求的输出上限同时低于 `providers.defaults.reasoning_min_output_tokens`，原因为 `output_budget`。
- **未覆盖的情况。** 表明了推理偏好且设置了停止序列的请求，在决策开启推理时会把两者都发往后端；在这类后端上，推理中写出的停止序列仍会在推理中结束请求。Router 只转发停止序列，自身不应用它们。
