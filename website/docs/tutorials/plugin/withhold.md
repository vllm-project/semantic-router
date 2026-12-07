# Withhold

## Overview

`withhold` is a plugin that replaces every tool result a keyword rule matches with a fixed notice before the request is sent, so a credential an agent's tool read never reaches the model. The tool call and its result keep their place in the conversation; only the result's content is replaced, in full.

## What Problem Does It Solve?

A coding agent reads files and runs commands, so a cloud key, an access token or a private key can land in a tool result. The harness keeps that result in its history and sends it again on every later turn of the run.

A [keyword rule that reads tool results](../signal/heuristic/keyword#matching-tool-results) detects such a value, and a decision can act on it by refusing the turn or by moving the run to another model. Both interrupt the agent. `withhold` keeps the run on its model and lets the agent continue: the model receives a notice in place of the tool result, tells the user what happened, and works on without the value.

The whole result is replaced, never only the matched characters. An agent that edits the file it just read would write a placeholder back over the real value.

## When to Use

- agents send their tool results through the Router to a model that must not see credentials
- the run should stay on the model routing chose, and the agent should keep working
- a tool result that cannot be checked should stop the request rather than be sent

To send such a run to models you host instead, or to stop it, see [Route or block instead](#route-or-block-instead).

## Configuration

Declare the keyword rules under `recipes[].signals.keywords` and name them in the plugin. Under `recipes[].plugins` the plugin applies to every decision of the recipe, and to a request that matches none, without choosing a model:

```yaml
recipes:
  - name: default
    plugins:
      - type: withhold
        configuration:
          enabled: true
          rules:
            - {type: keyword, name: credential_cloud_keys}
            - {type: keyword, name: credential_access_tokens}
            - {type: keyword, name: credential_private_keys}
    signals:
      keywords:
        # The three rules of config/fragments/signal/keyword/credentials.yaml
        - name: credential_cloud_keys
          operator: OR
          method: regex
          case_sensitive: true
          keywords: ['\b((?:A3T[A-Z0-9]|AKIA|ASIA|ABIA|ACCA)[A-Z2-7]{16})\b']
          input: {tool_results: true, request: false}
        # ...
```

| Field | Meaning |
|---|---|
| `enabled` | Turns the plugin on. A decision sets `enabled: false` to turn the recipe's plugin off for itself. |
| `rules` | The rules that decide, as `{type: keyword, name}` references to keyword rules of the recipe. A tool result that any of them matches is withheld. Each rule must read tool results (`input.tool_results: true`) and must find text: an `OR` rule of literal or `method: regex` keywords, as [masking](./masking#masking-your-own-rules) asks of its rules. No decision has to read the rules. |
| `notice` | The text a withheld tool result is replaced with. Left out, it is: `The router withheld this tool result because it contains a credential or another secret. Tell the user that the output of this tool call was withheld, and continue without it.` |

[`credentials.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/keyword/credentials.yaml) carries the three rules above in full, and [`plugin/withhold/credentials.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/plugin/withhold/credentials.yaml) the plugin that names them.

## What the model receives

Each tool result is read on its own, the way a rule with `input.tool_results` reads it: its text blocks joined with a newline. When a rule matches, the result's whole content becomes one text block holding the notice. An image or a file in the same result goes with it.

A tool result with a block the Router cannot read as text, such as a screenshot or a PDF, is decided by each rule's [`on_unscanned`](../signal/heuristic/keyword#matching-tool-results), as a decision on the rule decides it. With `on_unscanned: match` the result is withheld even when no keyword was found in the text read. With the default, the plugin decides on the text alone, and a result that is only an image is sent. The call id and the error flag of the result stay, and so does the assistant message that made the call, including its tool arguments and any signed thinking, so the conversation is still valid for the provider.

The secret stays in the harness's history, so the same tool result arrives again on every later turn. The plugin replaces it on each of them, and the provider receives the same bytes for it every time. Nothing is added to the model's answer: the notice lets the model tell the user itself.

The plugin runs once the decision is final, before the response cache, context compression and Router Replay read the request, and again as the request is sent, so no path sends a tool result that was not checked. It works the same for Chat Completions, Responses and Anthropic Messages clients and backends.

## Fail-closed, with no override

If the recipe's rules are unavailable or a rule cannot answer, **the request is refused with a 503** rather than sent. The client's error, in its own API format, says `Tool results could not be checked; the request was not sent`; the cause stays in the Router's log. No other model is tried with the request, and there is no option to send it unchecked.

## What is deliberately not withheld

- **The user's own messages.** A key the user pastes into the prompt is the user's to send. The rules read tool results only.
- **Assistant messages and tool call arguments.** The model wrote them; changing them would invalidate signed thinking on Messages backends.
- **Results of Anthropic server tools**, such as `web_fetch` or code execution. They ran at the provider that receives the request. A decision on the same rule still sees them.
- **Images and files, unless a rule says `on_unscanned: match`.** The rules read text. A key in a screenshot is not found, and by default the screenshot is sent.
- **Requests that name a provider model directly.** Like every recipe plugin, `withhold` applies to requests that enter through a recipe's entrypoint. A request whose `model` is a concrete provider model skips the recipe's decisions and plugins.
- **Secrets the rules do not recognize.** The credential rules find provider-issued keys with a recognizable prefix and PEM private key blocks. A generic password or a high-entropy string without a prefix is out of their reach. [Measured precision and recall](../signal/heuristic/keyword#measuring-accuracy-of-the-credential-rules) are published with the rules.

A tool result that quotes a documentation example, such as `AKIAIOSFODNN7EXAMPLE`, matches the rules and is withheld like a real key.

## Route or block instead

Both alternatives are decisions on the same rules, with plugins and settings that already exist.

**Route** sends the run to models you host. `adaptations.mode: bypass` lets the decision switch models even inside the tool loop in which the tool result arrives, where [session protection](../learning/protection) would otherwise hold the run on its current model. The decision turns the recipe's `withhold` off for itself, since the model it selects is the one allowed to read the tool result:

```yaml
decisions:
  - name: credentials_to_self_hosted
    priority: 300
    rules:
      operator: OR
      conditions:
        - {type: keyword, name: credential_cloud_keys}
        - {type: keyword, name: credential_access_tokens}
        - {type: keyword, name: credential_private_keys}
    adaptations:
      mode: bypass
    modelRefs:
      - model: self-hosted-coder
    plugins:
      - type: withhold
        configuration:
          enabled: false
```

The decision matches on every later turn too, because the history still holds the secret, so the run stays on the model you host. A run that started on an Anthropic model carries that model's signed thinking, which a Chat or Responses backend cannot accept: the turn is refused with a 400 that names the field until `reasoning.signature` is listed in [`global.router.allow_lossy_translation`](../../installation/protocol-compatibility), after which the thinking text is sent without its signature.

**Block** answers the turn with a message and calls no model:

```yaml
decisions:
  - name: credentials_blocked
    priority: 300
    rules:
      operator: OR
      conditions:
        - {type: keyword, name: credential_cloud_keys}
        - {type: keyword, name: credential_access_tokens}
        - {type: keyword, name: credential_private_keys}
    plugins:
      - type: fast_response
        configuration:
          message: >-
            A credential is in this conversation, so the request was not sent
            to a model. Rewind past the command that printed it, or start a
            new session.
```

Every later turn is answered the same way until the history no longer holds the secret, so the message should say how to continue.

| Action | Secret reaches a model | Run stays on one model | Agent stops |
|---|---|---|---|
| `withhold` | No | Yes | No |
| Route with `adaptations.mode: bypass` | Only the models the decision names | No | No |
| Block with `fast_response` | No | Yes | Until the history no longer holds the secret |

## Observability

A response to a request in which a tool result was withheld carries `tool_result_withheld` in [`x-vsr-warnings`](../../api/headers). The [Router Replay](./router-replay) record reports `tool_results_withheld`, the number of tool results replaced in the request, and `withheld_rules`, the rules that matched, under `route_diagnostics`. The plugin's trace span carries the same count and rule names, and the Router logs a `tool_results_withheld` event.

None of these carries a tool result's text. Replay builds its record from the request after the plugin ran, so a route that captures raw tool results (`capture_tool_results`) stores the notice in place of a withheld result. A record written before the plugin checked the request, for a turn answered by `fast_response` or refused while routing, leaves the tool results out whatever the capture setting. A decision that turns the plugin off withholds nothing, and its record follows the route's capture settings.
