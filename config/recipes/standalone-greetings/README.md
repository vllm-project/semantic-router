# Standalone Greeting Routing Recipe Model Card

## Overview

Standalone Greeting Routing sends a short, standalone English or Simplified
Chinese greeting to a configured lightweight chat model and every other request
to a general model. Recognition is deterministic: keyword, context,
conversation, and input-modality signals decide eligibility without a decision
model or any other inference call. The recipe is an opt-in example; existing
recipes do not enable it.

## Model details

| Lane | Reference alias | Purpose |
| --- | --- | --- |
| Greeting | `greeting-model` | Smaller, cheaper, or faster model for standalone greetings. |
| General | `general-model` | Default model for every other request and the greeting lane's fallback. |

Clients use `vllm-sr/auto`. Both aliases and their endpoints are placeholders
for operator-supplied provider models. The recipe does not install or start
either backend.

## Intended use

Use this recipe when:

- a smaller, cheaper, or faster backend answers greetings adequately;
- greetings should not consume a premium model call; or
- a deterministic, explainable rule is preferred over a model-judged chat
  category.

It is not suitable for classifying small talk or greetings within an ongoing
conversation. Balanced's broader `simple_general` route remains independent.
Actual cost and latency depend on the chosen backends and deployment.

## Routing behavior

Decisions are tried by priority, and the first that matches wins.

| Priority | Decision | Reads | Behavior |
| --- | --- | --- | --- |
| 20 | `standalone_greeting` | `standalone_greeting` keyword, `greeting_short_request` context, one user message, text input, and no excluded conversation or media signal | Prefer `greeting-model`, with `general-model` as the fallback candidate. |
| 10 | `general` | Nothing; the catch-all | Send the request to `general-model`. |

The greeting decision requires exactly one user message, no other message roles,
no tool definitions, required tool choice, tool calls, or tool results, and text
without image, audio, video, or file content.

The phrase list is `hi`, `hello`, `hey`, `good morning`, `good afternoon`,
`good evening`, `你好`, `您好`, `早上好`, `下午好`, and `晚上好`. Matching is
case-insensitive and covers the complete message. It allows surrounding
whitespace, one to three whitespace characters between English words, and up to
three trailing characters from `!！?？.。,，`. The request must also fit within an
estimated 16-token input budget, which counts padding and prompt-bearing
structure such as JSON schemas.

`Hi, can you review this function?`, `你好，请翻译这段话`, quoted greetings,
acknowledgements, unsupported phrases, and conversations with prior turns use the
general route. Explicit backend model requests retain normal direct-model
behavior. Removing the `standalone_greeting` decision restores general-only
routing.

Fallback is enabled for backend status 502, 503, and 504, with `general-model`
as the next candidate. The native gateway also fails over on transport failures.
In Envoy mode, a connection failure produces Envoy's normal local error response
without cross-model fallback. If no candidate can serve the request, normal error
handling applies; the rule does not bypass eligibility or force a downgrade.

## Requirements

- Reachable OpenAI-compatible endpoints for `greeting-model` and
  `general-model`. Choose a greeting backend that meets your quality and
  deployment requirements; the general backend must support the requests your
  application accepts. Normal model eligibility and protocol checks still apply.
- No decision model or other Router-side model. Every signal is deterministic
  and runs on CPU.
- The full request view. Do not add `routing_input` transformations that strip
  user text or prior messages; the keyword and conversation conditions must see
  the complete input to enforce the standalone-message boundary.

To adopt the rule in an existing recipe, copy its named signals and the
`standalone_greeting` decision, bind its model references, and keep that
recipe's fallback policy and eligible candidate pool. Place the decision below
applicable policy decisions and above the general catch-all, respecting both
tiers and priorities, and carry any required decision-scoped guardrail plugins
onto it.

## Data handling and safety

The checked-in recipe sets no `router_replay` plugin, so Router Replay keeps
only its default record of each request's routing data, with no request or
response text. Greeting recognition runs inside the Router and sends no request
text to a decision model; the request then goes to one selected provider.

Provider-side logging and retention still apply. This minimal example supplies
no application-specific guardrail policy. A keyword match is not a safety
assessment or permission to send data to another provider, so preserve existing
safety, privacy, and capability policies when adopting the rule.

## Quick start

Install the CLI using the [installation guide](https://vllm-sr.ai/docs/installation/)
and download the recipe. Replace the two `providers.models` entries with your
backends, then validate and serve it:

```bash
curl --fail --location --output standalone-greetings.yaml \
  https://raw.githubusercontent.com/vllm-project/semantic-router/main/config/recipes/standalone-greetings/config.yaml
vllm-sr config validate --config standalone-greetings.yaml
vllm-sr serve --config standalone-greetings.yaml
```

Send a greeting and inspect the selected decision and model:

```bash
curl --silent --include http://localhost:8899/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"vllm-sr/auto","messages":[{"role":"user","content":"Hi!"}]}' \
  | grep -i '^x-vsr-selected'
```

`x-vsr-selected-decision` is `standalone_greeting` and `x-vsr-selected-model`
is `greeting-model`. A request such as `Hi, can you review this function?`
selects `general` and `general-model`.

## Evaluation

The 24 probes cover English and Chinese greetings with case, punctuation,
Unicode whitespace, and padding variations, and requests that keep the general
route: greetings with a task in either language, quotations, acknowledgements,
unsupported phrases, extra spacing or punctuation, prior turns, tools, required
tool choice, tool history, and image, audio, video, and file parts. They assert every
configured signal and need no decision model.

The [gateway integration tests](../../../src/semantic-router/internal/gatewayparity/greeting_test.go)
load this configuration with mock backends. They check the selected decision,
model, and upstream call for each request shape against the same configuration
without the greeting decision, and cover policy precedence, explicit model
selection, and fallback after a backend error or connection failure. See
[`probes.yaml`](probes.yaml) and the [conformance guide](../CONFORMANCE.md).

## Limitations

- The phrase list is intentionally small and covers English and Simplified
  Chinese only. It does not classify small talk, infer intent from ambiguous
  text, or recognize greetings in ongoing conversations.
- System and developer messages exclude a request, even when they contain only
  initial instructions.
- The input budget limits request size and does not interpret response-format
  options.
- Unsupported content keeps normal protocol rejection behavior.
- The recipe does not provide a universal cost or latency improvement.

## References

- [Recipe metadata](metadata.yaml)
- [Runtime configuration](config.yaml)
- [Routing DSL](recipe.dsl)
- [Evaluation probes](probes.yaml)
- [Recipe authoring and conformance](../CONFORMANCE.md)
- [Keyword](../../../website/docs/tutorials/signal/heuristic/keyword.md),
  [context](../../../website/docs/tutorials/signal/heuristic/context.md),
  [conversation](../../../website/docs/tutorials/signal/heuristic/conversation.md),
  and [input modality](../../../website/docs/tutorials/signal/heuristic/input-modality.md)
  signals
