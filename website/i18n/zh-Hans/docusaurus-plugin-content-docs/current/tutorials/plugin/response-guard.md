---
title: 响应守卫
description: response_guard 是一个路由局部插件，按它所检查的信号拦截、标注或升级模型的回答。
is_mtpe: true
translation:
  source_commit: "72b3d17c5fdcaa506e603b1697fdb2d4b6318a6e"
  source_file: "docs/tutorials/plugin/response-guard.md"
  outdated: false
---

# 响应守卫

## 概览

`response_guard` 是一个路由局部插件，按它所检查的信号拦截或标注模型的回答，或让更强的模型从该回答继续。每条规则像决策规则一样按名称引用信号，条件成立时执行它的动作。

## 主要优势

- 一个插件覆盖对回答的所有检查：输出中的越狱内容、上下文不支持的说法，以及任何响应阶段的 `systemone` 问题。
- 检测器和阈值归信号所有；规则只引用名称，一次检测服务所有读取它的规则。
- 请求上的条件（例如事实核查结果）可以先于代价较高的回答检查：`AND` 在第一个为假的条件处停止。

## 它解决什么问题？

路由在模型回答之前选定模型，因此决策无法依据模型说了什么来行动。`response_guard` 在回答上读取响应阶段信号，在请求上读取请求阶段信号，据此拒绝、标记、升级或放行回答。它从回答的每个选项中读取助手文本、拒绝内容，以及发给客户端的函数调用或自定义工具调用的名称与参数。隐藏推理单独处理。

## 何时使用

- 携带越狱内容的回答不能到达客户端
- 有依据或带工具的路由需要标记上下文不支持的回答
- 路由需要记录对回答的判定而不修改回答
- 工作可以先交给更便宜的模型，只要回答留下未完成的部分时有更强的模型接着做

## 配置

在 `recipes[].signals` 下声明信号，并在 `recipes[].decisions[].plugins` 下添加插件：

```yaml
recipes:
  - name: default
    signals:
      jailbreak:
        - name: unsafe_completion
          stage: response
          predicate: {gte: 0.9}
      fact_check:
        - name: needs_fact_check
          description: Prompts whose answers are worth checking against their context.
      hallucination:
        - name: ungrounded_claims
          description: Answers with claims their grounding context does not support.
    decisions:
      - name: grounded_support
        # ...rules, modelRefs...
        plugins:
          - type: response_guard
            configuration:
              rules:
                - when: {type: jailbreak, name: unsafe_completion}
                  action: block
                - when:
                    operator: AND
                    conditions:
                      - {type: fact_check, name: needs_fact_check}
                      - {type: hallucination, name: ungrounded_claims}
                  action: annotate
                  details: true
              on_unknown: annotate
```

| 字段 | 含义 |
|---|---|
| `rules[].when` | 按名称引用信号的条件树，写法同 `decisions[].rules`。`stage: response` 的越狱、安全和 `systemone` 规则，以及所有幻觉和拒答规则读取回答；其他信号读取请求。树的节点上不接受 `on_error` 和 `on_unknown`，由守卫的 `on_unknown` 决定。 |
| `rules[].action` | `block` 以 HTTP 403 拒绝回答，流式回答则以流的错误事件拒绝；`annotate` 交付回答，并在 `x-vsr-warnings` 中写入该规则的警告码；`none` 只记录结果；`escalate` 让 `to` 指定的模型从结束轮次的回答继续，并把它的回答交给客户端。见[让更强的模型继续](#go-on-with-a-stronger-model)。 |
| `rules[].to` | 与 `escalate` 配合，且必须填写：接着做的模型，取自该决策的 `modelRefs`。`global.plugins` 或配方 `plugins` 中的守卫没有 `modelRefs`，因此其中的 `escalate` 规则会在加载时失败。 |
| `rules[].details` | 配合 `annotate`，在回答开头再写一条说明。幻觉说明会列出不被支持的片段。 |
| `on_unknown` | 规则读取的响应阶段信号无法读取时（检测器失败或超时、回答没有文本，或没有可对照的依据上下文）该规则怎么做：`block`、`annotate`（默认）或 `none`。 |
| `hold_stream` | 扣住流式回答直到守卫读完，使只做 `annotate` 的守卫的警告码也能进入 `x-vsr-warnings`。会增加首 token 延迟；默认 `false` 保持真正的流式传输。详见[流式回答](#streamed-answers)。 |
| `enabled` | `false` 关闭决策从 `global.plugins` 或其配方插件继承的守卫，此时不要求 `rules`。 |

规则按顺序读取，`escalate` 规则先于所有其他规则，第一条拦截的规则结束读取。响应阶段信号只在规则读到它时才求值，并且无论多少规则读取它，每个回答只求值一次。有多个选项的回答（Chat `n` 大于 1，或 `ratings` 决策）逐个选项读取，因此信号对每个选项各求值一次：规则拦截的第一个选项会拒绝全部选项，每个选项的警告和说明都作用于整个回答。Router Replay 用 `choice` 序号标记后续选项上的结果。请求具体模型时绕过配方信号，因此不运行任何守卫，包括 `global.plugins` 中的守卫。

规则添加的警告码有 `hallucination`（回答无法检查时为 `unverified_factual`）、`response_jailbreak`，其他规则为 `response_guard`，每个已匹配条件中的响应阶段信号各一个；规则无法判定时，取其所有条件。被拦截的回答会替换为一条说明发现了什么的消息，而不会说明某项检查失败。

依据上下文是 [context 插件](./context.md)注入的文档和记忆（无论哪种注入模式），以及请求自身的工具结果。

`POST /api/v1/plugins/response_guard/preview` 在给定的问题、上下文和回答上读取某个活动绑定的守卫；`mode: probe` 会调用已配置的模型，但不生成回答，也不持久化。它把该回答当作结束轮次的回答读取，返回 `action: escalate` 时不会调用更强的模型。

仍使用 `response_jailbreak` 或 `hallucination` 插件的配置会在加载时失败并给出一行提示，`vllm-sr config migrate` 会把它们改写为基于这些插件所检查信号的 `response_guard` 规则。

完整示例见
[`config/fragments/plugin/response-guard/strict.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/plugin/response-guard/strict.yaml)、
[`config/fragments/plugin/response-guard/grounded-answers.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/plugin/response-guard/grounded-answers.yaml)
和
[`config/fragments/plugin/response-guard/unfinished-work.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/plugin/response-guard/unfinished-work.yaml)。

## 让更强的模型继续 {#go-on-with-a-stronger-model}

更便宜的模型足以应付一个决策的大部分请求，而请求本身很少说明是哪些。回答会说明：它留下了未完成的工作，或声称做了对话中看不到的工作。`escalate` 规则读取结束轮次的回答，条件成立时，让该决策的另一个模型从那里继续：

```yaml
recipes:
  - name: default
    signals:
      systemone:
        - name: left_open
          stage: response
          input: {answer: true}
          question:
            type: noul
            instructions: Does the answer leave part of what the user asked for undone?
    decisions:
      - name: implement
        # ...rules...
        modelRefs: [{model: small-model}, {model: strong-model}]
        plugins:
          - type: response_guard
            configuration:
              rules:
                - when: {type: systemone, name: left_open}
                  action: escalate
                  to: strong-model
              on_unknown: none
```

Router 向 `to` 只发起一次调用，内容是对话、第一个回答，以及 Router 自己的一条消息：该回答没有通过检查，而检查也可能有误；请查看工作的当前状态，补完缺少的部分，然后作答。客户端收到的是这个回答而不是第一个，其中可以包含工具调用。[`escalate` 算法](../algorithm/looper/escalate.md)则是另一回事：它评判每个请求的回答，包括智能体的每次工具调用，并让下一个候选重新开始。

- **只读取结束轮次的回答**，不读取调用了工具、被截断、被提供商拒答或含有多个选项的回答，也不读取 `to` 自己的回答、looper 算法的回答，以及 Router 在响应阶段自行调用的回退候选的回答（在 Envoy 之后即是如此）。
- **每条指令一次。** 该指令的剩余部分留在 `to` 上，与提供商拒答之后相同：它的工具轮次保持在那里，[计划内的交接](../learning/protection.md#hand-the-rest-of-a-tool-loop-over)不会再把循环交出去，之后的回答也不会再升级。下一条指令从本条指令原先保持的模型开始。这需要会话和 `global.router.learning.protection.hold_decision_on_tool_turns`；没有它们时，每个最终回答都单独读取。
- **第一个回答逐字节保持不变：** 当 `to` 无法处理该对话，或它的调用失败、超时、被拒答或返回空回答时。该调用采用决策和 `to` 的 `reliability` 超时，都没有设置时为 300 秒。
- **守卫的其他规则读取最终发出的回答**，因此先读取 `escalate` 规则。信号无法读取的 `escalate` 规则按 `on_unknown` 处理。
- **第二个回答不带推理内容**，因为推理内容是为包含 Router 消息的对话签名的。客户端下一轮发送的对话没有这条消息，提供商可能拒绝该推理内容。
- **两次调用都计入**，各按自己模型的价格，体现在客户端读到的用量、`x-vsr-cost`、花费预算、会话遥测和 Router Replay 中。每个模型的速率限制只计它自己的调用。

[Router Replay](./router-replay) 保留结果 `response_guard_escalation`：`answered`，或带有第一个回答被保留原因的 `kept`，并附每次调用的 token 和成本。记录以及缓冲回答的 `x-vsr-selected-model` 给出客户端所收到回答的模型。

## 流式回答 {#streamed-answers}

能拒绝或改写回答的守卫（含 `block` 规则、带 `details` 的 `annotate` 规则、`on_unknown: block`），以及任何设置了 `hold_stream: true` 的守卫，同样作用于流式回答。`escalate` 规则也是如此，但[扣住的内容更少](#streams-an-escalate-rule-holds)。这类决策的客户端请求流式响应时（Chat Completions、Responses 或 Messages 上的 `stream: true`），Router 会扣住模型的流，直到流结束、守卫读完整个回答。客户端随后收到以下之一：

- 模型流出的原始事件，包括 usage 块和终止事件，守卫的警告码写入 `x-vsr-warnings`；
- 对带 `details` 的规则，回答开头带有守卫说明的回答事件；
- 缓冲回答的 403 所携带的拒绝消息，以该协议的流错误形式发送：Chat 的 `error` 块、Responses 的 `response.failed` 事件或 Messages 的 `error` 事件。守卫询问的部署需要委托凭据而请求没有携带时，缓冲回答以 `401` 拒绝，流错误则改为携带这一拒绝。

在 Envoy 之后，Router 只为这些请求要求缓冲响应体；独立运行时，Router 自行缓冲响应体。代价是首 token 时间：模型完成之前客户端收不到任何内容，因此长回答必须在客户端和所有代理的空闲超时之内完成。被扣住的回答上限为 64 MiB，即 Router 接受任何模型响应的大小，Envoy 自身的缓冲上限先于它生效。更大的回答不经读取即以同样的流错误拒绝；没有得到完整回答就结束的流只发送它的失败信息：守卫没有读过的内容不会到达客户端。这条规则适用于所有被扣住的流，包括仅因 `hold_stream: true` 而扣住的流：即便是只做 `annotate` 的守卫，回答超过扣住上限时也会以流错误拒绝，因为 Router 无法交付一个尚未读完的警告码。因此，选择扣住流式回答的守卫，是用首 token 延迟和这一全有或全无的边界，换取警告码进入 `x-vsr-warnings`。

规则只做不带 `details` 的 `annotate` 或只记录（`none`）的守卫默认保持真正的流式传输：客户端在生成过程中即收到回答，守卫在流结束后读取它并把结果记录在 [Router Replay](./router-replay) 中，但它的警告码无法进入 `x-vsr-warnings`，因为响应头已随第一个 token 发出。对此类守卫设置 `hold_stream: true`，即可按上文扣住其流式回答：客户端收到模型的事件，并在 `x-vsr-warnings` 中拿到守卫的警告码，代价是首 token 延迟，并适用同样的限制（64 MiB、空闲超时、Envoy 缓冲上限），包括超过上限时拒绝该回答。该选项只作用于设置它的守卫，不改变任何其他守卫，也不改变默认行为。

Router Replay 用 `stream: buffered` 或 `stream: unbuffered` 记录流式回答的结果。`x-vsr-trace` 以 `response_guard` 携带守卫的结果，被扣住的流还带有 `buffered`；`llm_response_guard_buffered_total` 按决策和结果统计被扣住的流：`passed`、`annotated`、`escalated`、`blocked`、`over_limit` 或 `incomplete`。

### `escalate` 规则扣住的流 {#streams-an-escalate-rule-holds}

客户端只读取一个回答，因此在回答仍可能结束轮次时，Router 会扣住流。模型一开始工具调用，客户端就会收到已扣住的内容，其余部分随到随发。在此之前，模型流式输出期间客户端每 15 秒收到一条 SSE 注释。第二次调用运行期间客户端收不到任何内容，因此该调用必须在客户端和所有代理的空闲超时之内完成；`to` 上的 `reliability.per_try_timeout` 可以限制它。

除非另有规则扣住流，网关不会缓冲它：响应头先行发出并给出第一个模型，中断的流会把已到达的部分交给客户端，超过 64 MiB 的回答不经读取直接放行，而不是被拦截。

## 缓存的回答 {#cached-answers}

同一决策上的 [`response_cache`](./response-cache.md) 只保存守卫放行的回答：被拦截的回答，以及只在 `x-vsr-warnings` 中被标记的回答，都不会存入缓存。缓存命中无需调用模型即可应答，因此守卫不会对它运行。精确命中是同一个请求，守卫对它的判定仍然成立。语义命中返回守卫为先前一个相似请求放行的回答，不会针对新请求求值守卫中依赖请求本身的条件，例如 `keyword` 或 `fact_check` 条件。在这一点重要的场景下，请为该决策的缓存使用 `mode: exact`。升级后的回答作为其请求的回答存入缓存；因第二次调用没有给出结果而保留的存疑回答不会存入。

只有工具调用的回答没有可写入说明的文本块。配置 `annotate` 和 `details: true` 时，路由器通过 `x-vsr-warnings` 返回警告，并跳过缓存写入。从尚未检查工具调用参数或只读取第一个选项的版本升级后，启用了响应守卫的决策会使用新的缓存分区。

修改守卫会让该决策的缓存重新开始。修改守卫读取的信号（例如越狱规则的 `predicate`）则不会：请在该决策的 `response_cache` 配置中为 `revision.policy_revision` 设置新值。见[配合响应守卫](./response-cache.md#with-a-response-guard)。
