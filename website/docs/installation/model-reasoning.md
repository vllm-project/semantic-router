---
title: Model Reasoning
description: Inherit, reuse, or define a model reasoning contract and select its mode and effort from routing decisions.
---

# Model reasoning

A reasoning family tells the Router how a model represents thinking controls.
It describes the native parameter, supported modes, optional effort ladder,
default values, and disabled value. The selected Provider mapping then projects
that model contract onto the Provider's request protocol.

## Choose who owns the family

| Model kind | Configuration | Owner |
| --- | --- | --- |
| Catalog-backed | Set only `catalog`. | Built-in Model Card and Provider mapping. |
| Custom using a known family | Set `reasoning.family`. | Built-in reasoning-family catalog. |
| Custom using a new family | Set the inline fields under `reasoning`. | This model declaration. |
| Custom pass-through | Omit `reasoning`. | Upstream request and backend behavior. |

A catalog-backed Model cannot override reasoning. A custom Model must choose a
built-in family reference or an inline definition, never both.

## Reuse a built-in family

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

In the Dashboard, open **Models → Backend models**, choose **Connect model**,
select the Provider, and choose **Advanced settings → Reasoning family**. The
**Reasoning families** tab on the Backend models page shows the available IDs
and their native parameters.

## Define a custom family inline

When no built-in family matches, attach the complete contract to the custom
Model:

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

Canonical v0.5 has no user-authored global family registry. The legacy
`providers.defaults.reasoning_families` plus per-model `reasoning_family`
combination migrates to `providers.models[].reasoning`: built-in IDs become a
`family` reference, while custom definitions are copied inline onto each custom
Model that uses them.

Use **Add manually** in the Dashboard to author an inline family. Leave
**Built-in Catalog Model** and **Reasoning Family** empty, then fill the
**Inline Reasoning** fields.

## Understand the inline fields

| Field | Required behavior |
| --- | --- |
| `type` | One of `chat_template_kwargs`, `reasoning_effort`, `reasoning_mode`, or `top_level_reasoning_effort`. |
| `parameter` | Native request parameter controlled by the family. Required with `type`. |
| `levels` | Allowed effort names. Required for effort-based types. |
| `default` | Default effort; when set, it must appear in `levels`. |
| `modes` | Any supported values from `enabled`, `disabled`, and `adaptive`. |
| `default_mode` | Required when `modes` is set and must appear in that list. |
| `disabled` | Native value used to disable reasoning; `disabled` mode must be supported. |
| `activation_parameter` | Separate on/off parameter for `reasoning_effort`; it must differ from `parameter`. |
| `effort_flags` | Advanced mapping from effort names to boolean parameters. It requires `activation_parameter`, and every key must appear in `levels`. |

For `top_level_reasoning_effort`, `parameter` must be `reasoning_effort`. A
mode-only family does not accept `reasoning_effort` in a decision. An always-on
family cannot be selected with `use_reasoning: false`.

## Select reasoning in a decision

After the Model has a family, configure its decision reference:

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

The effort must be listed by the family and allowed by every Provider binding
for that Model. `reasoning_mode` must agree with `use_reasoning`. Omit an effort
to use the family default, or set `providers.defaults.reasoning_effort` when
one valid deployment-wide default should take precedence. The default applies
to every Model whose family lists it, so those Models' Provider bindings must
allow it too; a Model whose family does not list it keeps the family default.

A `modelRefs` entry without `use_reasoning` counts as `use_reasoning: false`.
For a Model with a family, the decision's choice replaces the client's: the
backend receives reasoning off when `use_reasoning` is false, even if the
client asked for thinking, and the decision's or the family's effort when it is
true, whatever effort the client sent. This holds on Chat, Responses and
Messages backends alike, with two exceptions. An Anthropic client that turns
thinking off explicitly keeps it off on a Chat or Responses backend. And a
`reasoning_mode` family on a Responses backend gets its mode only through the
`chat_template_kwargs` reasoning transport, the default for compatible
providers: the Responses request has no field for a named mode, so behind a
provider with any other transport the Router removes the client's reasoning
fields, sends no control, and the backend runs the model's default mode
whatever `use_reasoning` says. A pass-through Model keeps the client's
reasoning fields as sent, and the routing log, metrics and trace report no
effort for it: its `routing_decision` log line says `reasoning_projected: false`.
Its Router Replay record has no `reasoning_mode` and keeps an effort only when
the client sent one.

On an `api_format: anthropic` backend, `enabled` thinking needs a
`budget_tokens` value. When the client sent none, an `enabled` mode reaches the
backend as `thinking.type: adaptive` with `output_config.effort` set to the
selected effort.

A decision that turns thinking off on an `api_format: anthropic` backend sends
`thinking.type: disabled` and no effort. That covers the per-message effort
changes of a Messages client too: a `system` message in `messages` that carries
its own `output_config.effort`. The Router removes that field, and removes the
message when it holds nothing else. With thinking off the backend takes one
effort level for the whole request, and Claude Haiku 5.5 rejects a request that
changes it. When the decision keeps thinking on, per-message effort changes
reach the backend as the client sent them.

In the Dashboard decision editor, select the Model first. The UI derives the
mode and effort choices from its effective family and disables controls that
the Model or Provider cannot support. A custom Model without a family stays a
pass-through model and has no Dashboard reasoning controls.

## Replace or keep a client's effort

A decision's `use_reasoning` and `reasoning_effort` apply to every request it
routes, including one whose client sets its own effort, as coding agents send
one on every request. Clients that should keep theirs can, for every request
or for one entrypoint:

```yaml
providers:
  defaults:
    reasoning_effort_policy: always # the default; or when_client_unset, or never
entrypoints:
  - model_names: [vllm-sr/own-effort]
    recipe: default
    reasoning_effort_policy: when_client_unset
```

- **What sets an effort.** A Chat `reasoning_effort` or
  `chat_template_kwargs.reasoning_effort`, a Responses `reasoning.effort`, a
  Messages `output_config.effort`, a thinking budget (Messages
  `thinking.budget_tokens`, Chat `reasoning_budget_tokens`), or thinking turned
  off (Messages `thinking.type: disabled`).
- **`always`, the default.** Every request gets the decision's reasoning, the
  client's effort replaced.
- **`when_client_unset`.** A request whose client sets an effort reaches its
  model with the reasoning its client sent. Every other request gets the
  decision's. A fallback candidate follows the same rule. A client's effort
  of `none` turns thinking off by the switch of the model's reasoning family,
  if it has one: `enable_thinking: false` for GLM, `thinking.type: disabled`
  for a Claude. Such a model can take the effort `none` and think all the same.
  Since the effort is the client's, a ladder move goes to the next model, never
  to the same model at another effort, which would send the same request. All of
  this holds under `never`, too.
- **`never`.** Every request reaches its model with the reasoning its client
  sent, as to a model without a reasoning family: no decision's reasoning, no
  clamp to the family's levels and no effort step past a ladder's ends. Routes
  that should keep today's pass-through can share models whose families other
  routes use.
- **An entrypoint's policy** replaces the `providers.defaults` one for the
  requests to its model names.
- **A decision that calls several models,** such as Fusion or ReMoM, follows the
  same policy in each of its calls. They are Chat Completions calls, so what a
  Messages client says there is translated first: `thinking.type: disabled` is
  the effort `none`, and `adaptive` leaves it to the model.
- **An effort the model accepts.** A client's effort that a request keeps and
  the model does not accept (its family's levels that every provider binding
  of the model takes) goes as the highest accepted level below it, or the
  lowest when none is below, since a model can refuse an effort it does not
  take: a model that accepts `low` and `medium` gets `medium` for `high`. A
  decision's effort must be one its model's family lists.
- **An effort beside thinking turned off.** Claude Code sends
  `output_config.effort` also for a user who has turned thinking off
  (`thinking.type: disabled`). Where a request keeps its client's reasoning, a
  Messages backend gets both, since a Claude also writes its text and its tool
  calls by the effort. Some, such as Claude Opus 5, take no more than `high`
  then, and the client gets Anthropic's refusal of `xhigh` or `max` as it is. Any
  other backend has its reasoning turned off, and the effort is left out.
- **A model that always thinks.** Its backend refuses a request that turns
  thinking off. A client that sends one gets the model's lowest effort in its
  place, or keeps the `output_config.effort` it sent beside the off. The Router
  knows such a model by the [efforts it takes](#name-the-efforts-a-backend-takes),
  and a Claude by a reasoning family whose `modes` have `adaptive` and no
  `disabled`: `claude-effort-always-on`, which the catalog has for Claude Opus
  5.5, Sonnet 5.5 and Fable 5. Set it on a later one that the catalog doesn't
  have. `x-vsr-warnings` reports an `approximated` diagnostic for the field that
  asked: `thinking.type`, `reasoning.effort` or `reasoning_effort`.
- **Reported.** The `reasoning` member of `x-vsr-trace` names the effort the
  request was sent with and where it came from, such as
  `on;effort=high;source=route` or `on;effort=low;source=client`, and Router
  Replay records the effort. A request that goes out with thinking turned off
  reads `off`, whether its decision or its client turned it off.

## Name the efforts a backend takes

Some backends refuse an effort that their model doesn't have. A gateway in front of
DeepSeek V4 takes `none`, `low`, `high` and `max`, and answers `medium`, which
coding agents ask for by default, with a `400`. List the efforts on the model:

```yaml
providers:
  models:
    - name: deepseek-v4-pro
      reasoning_efforts: [none, low, high, max]
```

- **Any other effort** becomes the nearest one, the higher of two, whoever asks for
  it: `medium` goes as `high` here, which is what DeepSeek's own API makes of it, and
  `xhigh` as `max`. Only `none` itself turns thinking off.
- **`none` that isn't listed** becomes the lowest effort, unless the model's
  reasoning family has a switch for it. A backend that refuses it has a model that
  always thinks, and that would think at its default without an effort.
- **A Messages client's `thinking.type: disabled`** goes as `none` to a model whose
  reasoning family has no switch for it, or that has no family. Without the list
  the Router refuses such a request.
- **With a reasoning family** the list narrows it. The family's levels are the
  efforts that make a difference to the model. A decision can only ask for one that
  is in both, which the Router checks when it loads the configuration.

A Messages backend needs no list for its efforts: a Claude gets `low` for `minimal`.
For `none` its thinking is turned off if its family says that it can be, or, without a
family, if the list has `none`. Any other Claude gets `low`.

## Raise the effort before the model

A `retention.move` ladder places a model once at each reasoning setting, so a
rung can raise the effort on the model the session holds before the next rung
changes the model:

```yaml
modelRefs:
  - {model: claude-sonnet, use_reasoning: true, reasoning_effort: medium}
  - {model: claude-sonnet, use_reasoning: true, reasoning_effort: high, rung: 1}
  - {model: claude-opus, use_reasoning: true, reasoning_effort: high, rung: 2}
retention:
  move: up
```

`move: up` from the first rung keeps Claude Sonnet and sends it the request at
`high`: the session holds the same model and counts no model switch, and
protection records the move. The prompt stays cached on a model that takes
[another effort in the conversation](#change-the-effort-in-a-conversation). The next `move: up` goes
to Claude Opus, and past the top rung Opus steps on to the next effort its
family accepts. `move: down` lowers the effort before it changes model,
`move: next_model` goes to the next model directly, and a keep holds the
model at the effort the session holds; see
[Move along a ladder](../tutorials/decision/retention#move-along-a-ladder).

## Change the effort in a conversation

A decision can give the next instruction of a conversation another effort. In
the request's own setting that costs the whole cached prompt, and OpenAI also
leaves out the model's earlier reasoning. OpenAI and Anthropic take such a change
inside the conversation instead. The Router uses it for every model that takes it:

- **OpenAI:** a
  [`configuration_update` item](https://developers.openai.com/api/docs/guides/reasoning#change-reasoning-mid-conversation)
  on the Responses API, for GPT-6 and later models.
- **Anthropic:** a
  [per-message effort](https://platform.claude.com/docs/en/build-with-claude/effort-per-message)
  with its beta header, which the Router adds.

The change stands before the user's new message. When the effort changes in the
middle of a tool loop, it stands behind the last tool result for OpenAI. The
request's own setting stays what it was when the conversation began. The Router
remembers both for each conversation and model, in the shared state store if
there is one.

**To turn it on:** a catalog model on `provider: openai` or `provider: anthropic`
needs no setting. For a gateway, or a model under a name of its own, list
`mid_conversation_effort` in the model's `capabilities` once you have seen that the
backend takes it. A gateway in front of Claude has to pass on the
`anthropic-beta` header.

**If the backend refuses such a change,** the Router sends the request once more with
the effort in its own setting. It does so at once for every later request to that
backend until the Router restarts, and logs `message_effort_refused`. Behind Envoy the
refusal reaches the client, and its next request goes through.

**The effort still goes into the request's own setting** for any other model, for
the first instruction, after the harness compacted its history, and on Claude when
it changes in the middle of a tool loop, since Claude reads a new effort only with
the user's next message.

**A client can change the effort in its conversation too.** Its
`configuration_update` or per-message `output_config.effort` stays where it stands
on a model that takes one, and is in force there over the decision's. On any other
model the decision's effort counts, or without one the effort the client asks for
now. An effort that the model doesn't accept is fitted to it, as the request's own is.

## See the effort a request ran at

Every response names the effort its model was sent with, and the Router
reports the reasoning tokens the provider's usage counts:

| Where | What |
| --- | --- |
| `x-vsr-selected-reasoning-effort` | The effort the selected model answers at, such as `high`, wherever the request sets it |
| `x-vsr-ladder-move` | Under Router Learning protection, what the request did along its ladder: `effort_up`, `effort_down`, `model_up`, `model_down`, `keep`, `end`, `hold`, `handoff`, `return` or `fresh` |
| `x-vsr-reasoning-tokens` | On a buffered response, the output tokens that went to reasoning: OpenAI's `completion_tokens_details.reasoning_tokens` or `output_tokens_details.reasoning_tokens`, Anthropic's `output_tokens_details.thinking_tokens` |
| Router Replay | `reasoning_effort`, `reasoning_effort_source` (`route` or `client`), `ladder_move` and `cost_accounting.reasoning_tokens` |

A streamed response's client reads the reasoning tokens in the stream's
usage, where its format carries them.

## Send the effort through a gateway

The Router writes the effort where the backend's provider reads it: the
top-level `reasoning_effort` for OpenAI, `output_config.effort` with adaptive
thinking for Anthropic, and `chat_template_kwargs` for a model server such as
vLLM, which is also what an `openai-compatible` backend gets. A gateway in
front of hosted models usually reads OpenAI's field instead; name its
transport on the backend:

```yaml
backend_refs:
  - name: gateway
    endpoint: https://gateway.example.com/v1
    provider: openai-compatible
    reasoning_transport: top_level_effort
```

`reasoning_transport` replaces the provider's own and takes the model
catalog's transports: `chat_template_kwargs`, `top_level_effort`,
`top_level_boolean`, `top_level_effort_template_switch`,
`top_level_effort_boolean_switch`, `reasoning_object`, `thinking_object`,
`thinking_object_effort`, `output_config_effort` and `deepseek_thinking`.

## Turn reasoning off for small output limits

A backend counts reasoning against the request's output limit. When a decision
turns reasoning on, a request with a small limit can spend all of it thinking
and end with no answer: a Messages response holds only a thinking block, a
Chat response has `content: null`, and a Responses response holds only a
reasoning item. Set the smallest limit that keeps the decision's reasoning:

```yaml
providers:
  defaults:
    reasoning_min_output_tokens: 512
```

- **No preference and a small limit: reasoning off.** A request that states no
  reasoning preference and sets an output limit below the threshold runs with
  the model's reasoning off. The limit is Messages `max_tokens`, Chat
  `max_tokens` or `max_completion_tokens`, or Responses `max_output_tokens`.
- **What states a preference.** Messages `thinking` of any type; a Chat
  `reasoning_effort` (`none` and `minimal` included), `reasoning_budget_tokens`,
  or an `enable_thinking`, `thinking` or `reasoning_effort` member of
  `chat_template_kwargs`; a Responses `reasoning.effort` or
  `reasoning.summary`. A Messages `output_config.effort` alone does not, since
  it sets the effort of the whole answer. A request that states a preference
  is routed as before, whatever its limit.
- **Off through the model's own control.** The backend receives the
  reasoning-off control of the model's family, as with `use_reasoning: false`.
  A model whose family has none, such as an always-on family, keeps its
  reasoning. A fallback candidate follows the same rule.
- **Unchanged otherwise.** A request without an output limit, or with a limit
  at or above the threshold, keeps the decision's reasoning, and its thinking
  is returned as before. Unset or `0`, the default, turns the rule off.
- **Reported.** The `reasoning` member of `x-vsr-trace` reads
  `off;reason=output_budget`, and Router Replay records the reasoning mode as
  `off`.

## Turn reasoning off for requests with stop sequences

Backends such as vLLM match stop sequences against all the text the model
generates, its reasoning included. When a decision turns reasoning on for a
client that asked for none, a stop sequence the reasoning writes ends the
request before any answer: a Messages response holds only a thinking block
with the `stop_sequence` stop reason, and a Chat response has
`content: null`. The Router therefore runs such a request with the model's
reasoning off. There is nothing to configure.

- **Stop sequences and no preference: reasoning off.** A request that sets
  stop sequences, Chat `stop` or Messages `stop_sequences`, and states no
  reasoning preference runs with the model's reasoning off and keeps its stop
  sequences. Responses has no stop sequences.
- **A stated preference is routed as before.** The preferences are those
  listed under [small output limits](#turn-reasoning-off-for-small-output-limits).
  A request that states one keeps the reasoning its decision chooses.
- **Off through the model's own control.** As for small output limits, the
  backend receives the reasoning-off control of the model's family, a model
  whose family has none keeps its reasoning, and a fallback candidate follows
  the same rule. A decision whose `request_params` plugin blocks `stop` sends
  the backend no stop sequences and keeps its reasoning.
- **Reported.** The `reasoning` member of `x-vsr-trace` reads
  `off;reason=stop_sequences`, and Router Replay records the reasoning mode as
  `off`. When the request's output limit is also below
  `providers.defaults.reasoning_min_output_tokens`, the reason reads
  `output_budget`.
- **Not covered.** A request that states a reasoning preference and sets stop
  sequences reaches the backend with both when its decision turns reasoning
  on, and on such a backend a stop sequence the reasoning writes still ends
  the request inside the reasoning. The Router forwards stop sequences and
  does not apply them itself.
