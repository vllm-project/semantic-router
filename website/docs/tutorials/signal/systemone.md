# System One Signal

## Overview

`systemone` asks the decision model a typed question you write, and turns the answer into a routing fact.
You write the question in plain language: pick one of a few options
(`choice`), yes or no (`noul`), a level on a scale (`score`), which of these
labels apply (`set`), or where in the text each label is (`span`). It is the
primitive the [application signals](./overview#application-signals) compile
into, and the [System One](../../system-one/overview) chapter explains the
model behind it.

## Key Advantages

- A new question works as soon as you write it; there is no classifier to train.
- Answers come with probabilities, so routes can require a confident answer.
- A rule reads what its question needs: the current turn, the earlier turns,
  tool results, the request's images, or the model's answer.
- Questions about the same request share one call with the request's other
  questions to the same deployment.

## What Problem Does It Solve?

Fixed-label classifiers answer only the questions they were trained for. A
System One model answers "does this need step-by-step reasoning?" or "is this
about our product?" from the question text alone.

## When to Use

Use it for a judgment about the request that no
[application signal](./overview#application-signals) already makes. Prefer a
heuristic signal for structural facts: length, keywords, input media,
identity. [Write custom questions](../../system-one/use/custom-questions) walks
from an idea to a tuned rule.

## Configuration

```yaml
recipes:
  - name: default
    signals:
      systemone:
        - name: needs_tools
          question:
            type: noul
            instructions: Does answering this request need a tool call?
          predicate:
            gte: 0.7
        - name: request_kind
          question:
            type: choice
            instructions: What kind of request is this?
            choices:
              - key: code
                description: Writing, reviewing or debugging code
              - key: math
                description: Mathematics or quantitative reasoning
              - key: chat
                description: Anything else
          labels: [code, math]
        - name: difficulty
          deployment: scorer
          question:
            type: score
            instructions: How difficult is this request?
            levels: [Trivial, Moderate, Hard]
          predicate:
            gte: 1.5
    decisions:
      - name: hard-code
        priority: 200
        rules:
          operator: AND
          on_unknown: no_match
          conditions:
            - type: systemone
              name: request_kind
              label: code
            - type: systemone
              name: difficulty
        modelRefs:
          - model: large-coder
global:
  model_catalog:
    deployments:
      scorer:
        provider: model_runtime
        artifact: vllm-sr/Decision-2.0-Kai-0.6B
```

A rule without `deployment` asks the decision model,
`global.model_catalog.system.decision_model` (vela3-fast unless you choose
another); [Choose a deployment](../../system-one/deploy/deployments) covers local,
attached and remote models. The deployment must answer the rule's question
type, or the configuration is refused when it loads. vela3-fast answers
`choice`, `noul` and `span` questions, and `set` questions as one `noul` per
label, but no `score` question, so `difficulty` asks a Decision 2.0
deployment.

Configurations written for earlier releases name this signal `decision`
(`recipes[].signals.decision` and `type: decision` conditions). They still
load, with a `renamed_signal_type` warning, and `vllm-sr config migrate`
rewrites them to `systemone`.

### Rule fields

| Field | Meaning |
| --- | --- |
| `name` | The rule's name, which conditions and projections use. |
| `question` | The typed question: `type`, `instructions`, and its `choices`, `levels` or `labels`. |
| `labels` | The options a `choice`, `set` or `span` rule matches. A condition on a `choice` rule can still name any option; one on a `set` or `span` rule names a counted label. |
| `ignore_labels` | `set` and `span` only: labels that never count toward the rule. |
| `predicate` | The probability or level the answer must meet (`gt`, `gte`, `lt`, `lte`). |
| `deployment` | The deployment that answers; without one, the decision model. |
| `stage` | `request` (default) or `response`. |
| `input` | What the rule reads besides the current user turn; see [Read more than the current turn](#read-more-than-the-current-turn). |
| `coverage` | `truncate` (default) reads what fits the model's input; `full` reads all of it. |
| `on_unscanned` | `coverage: full` only: what an answer that could not read the whole input means: `match`, `no_match` or `unknown` (default); `best_effort` reads as `unknown` here, since a `systemone` rule reads its input in one call. |
| `timeout_ms` | The answer's deadline, up to 60000 ms; else the deployment's, else 1000 ms. |

### What a rule matches

A condition `{type: systemone, name: <rule>}` matches when the rule does; a
condition with a `label` matches when that option or label does:

| Question type | The rule matches when | A condition's `label` matches when |
| --- | --- | --- |
| `noul` | the probability of yes meets `predicate` (default `gte: 0.5`) | (takes no label) |
| `score` | the expected level meets `predicate` (required; levels count from 0) | (takes no label) |
| `choice` | the chosen option is one of `labels`, and its probability meets `predicate` when one is set; a rule without `labels` matches only through a label | the label is the chosen option, and its probability meets `predicate` when one is set |
| `set` | a counted label matches | the label's probability meets `predicate`; without one, the model selected the label |
| `span` | a counted label matches | a span with the label has a probability that meets `predicate`; without one, the model found a span with the label |

A `span` rule says where in the text each label is, so the
[masking plugin](../plugin/masking#masking-your-own-rules) can hide what it
finds: name it in the plugin's `rules` as `{type: systemone, name: <rule>}`.

A `set` or `span` rule counts `labels`, or every label of the question
without them, less `ignore_labels`. A condition may add its own `predicate`;
for a condition with a `label`, it reads that label's value. The
configuration is refused when a `label` or an entry of `labels` or
`ignore_labels` is not an option of the question, when a condition names a
label a `set` or `span` rule does not count (an ignored one, or one outside
its `labels`), and when an unlabelled condition names a `choice` rule
without `labels`.

The rule publishes these values, which a condition's `predicate` and a
[projection score](../projection/scores) read:

| Question type | `systemone:<name>` | `systemone:<name>:<key>` |
| --- | --- | --- |
| `noul` | P(yes) | — |
| `score` | the expected level | — |
| `choice` | the highest P among `labels`; P(chosen) for a rule without them | P(key) for every option |
| `set` | the highest P among the counted labels | P(key) for every label |
| `span` | the highest probability among the counted labels | the label's most probable span (0 when none) |

A projection score reads them with `value_source: raw`: `name: <question>`
reads `systemone:<name>`, and `name: <question>:<key>` reads one option or
label of a `choice`, `set` or `span` question. The question is asked whenever
a used projection reads it:

```yaml
recipes:
  - name: default
    signals:
      systemone:
        - name: difficulty
          deployment: scorer
          question:
            type: score
            instructions: How much reasoning does a strong expert need to answer well?
            levels: [none, a little, multi-step, expert]
          predicate:
            gte: 2
        - name: needs
          question:
            type: set
            instructions: What does a good answer need?
            labels:
              - key: deliberation
                description: a derivation, proof or careful step-by-step check
              - key: tools
                description: calling external tools or functions
    projections:
      scores:
        - name: effort
          method: weighted_sum
          inputs:
            - type: systemone
              name: difficulty
              weight: 0.3
              value_source: raw
            - type: systemone
              name: needs:deliberation
              weight: 0.4
              value_source: raw
      mappings:
        - name: effort_band
          source: effort
          method: threshold_bands
          outputs:
            - name: effort_high
              gte: 0.9
    decisions:
      - name: deliberate
        priority: 200
        rules:
          operator: AND
          conditions:
            - type: projection
              name: effort_high
        modelRefs:
          - model: large-reasoner
global:
  model_catalog:
    deployments:
      scorer:
        provider: model_runtime
        artifact: vllm-sr/Decision-2.0-Kai-0.6B
```

### Read more than the current turn

A rule reads the current user turn. `input` adds named parts of the
conversation to what the model reads:

```yaml
recipes:
  - name: default
    signals:
      systemone:
        - name: escalation
          question:
            type: noul
            instructions: Has the user asked for the same fix more than once?
          input:
            history: true
            previous_turns: 6
            tool_results: true
```

- `history`: the earlier user turns.
- `history_turns` (0 to 32): only the last N earlier user instructions, not
  all of them. Text a client sends beside tool results, such as a harness
  reminder, continues a tool loop and is not an instruction. It reads the
  history without `history`.
- `previous_turns` (0 to 32): the last turns of the conversation, user and
  assistant, as a transcript.
- `render`: how a state that reads more than the current turn goes to the
  model, `parts` (default) or `text`; see
  [Send the conversation as one text](#send-the-conversation-as-one-text).
- `tool_results` includes the request's tool results.
- `recent_tool_calls: 2` gives the question the last two completed calls in
  issue order. The Router pairs each tool's name, target and result by call
  ID, including when parallel calls finish in reverse order. The accepted
  range is 0 to 32. A value of 0 disables this input.
- `active_tool_failures: true` reads errors among the two most recent
  completed calls and outstanding failed test summaries in this instruction.
  Only matching positive evidence clears a failure. Use paired inputs with
  request-stage, non-span questions rendered as parts.
- `task_tool_calls: 12` samples early and recent paired observations (0 to 32,
  default 0). About one third of the slots cover early observations. All
  tools count. A new user instruction resets the window.
- `tool_failure_review: true` reads one ambiguous result with a repeated
  operation, repeated output and a local failure hint. The excerpt is bounded
  to 1,200 bytes plus truncation markers. Set `request: false` and `render: parts`,
  with no other inputs. Use only request-stage, non-span questions. No
  eligible result means no model call. The answer cannot clear a known error.
- `tool_failure_probe: initial` asks about a first ambiguous report without
  waiting for a repeat. Use `tool_failure_probe: retry` to check the new
  result of the same operation or `tool_failure_probe: follow_up` to compare
  reports from different operations. Combine these signals as
  `initial AND (retry OR follow_up)` with `on_unknown: no_match` at the
  root. Each rule needs `request: false`, parts
  rendering, a request-stage non-span question and no other input.
  The router rebuilds these inputs from the current instruction's paired
  calls. A second ambiguous report or an explicit failure of the same
  operation makes the initial question read the earlier report again.
  For identical tools and arguments only `retry` reads the new result.
  Otherwise `follow_up` reads both reports, so ask whether they show the
  same failure. An intervening ordinary result expires the candidate. Unpaired, overlapping and background calls cannot confirm it.
  Neither answer clears a recorded tool failure.
- `request: false`: leave the current user turn out, so a request-stage rule
  reads only the earlier user turns or the tool results it names, as its
  request. It needs history or a tool input, takes no `previous_turns`
  or media, and is not asked, so it does not match, while those hold no
  text.
- `image`: every image the request carries, the earlier turns', tool
  results' and generated images' included, since the backend reads them all.
  `video`: the current turn's videos. The deployment must read that input, or
  the configuration is refused with `input_modality_unsupported`. No
  deployment reads audio yet, so `input.audio` is always refused.
  Images are read as inline PNG, JPEG or WebP data URLs. Any other image,
  such as a remote URL or a GIF, is left out, and so is an image older than
  the newest ones a deployment reads when its card limits the images of a
  request (`limits.max_images`): a `coverage: full` rule resolves a left-out
  image as `on_unscanned` says (see
  [Read the whole input](#read-the-whole-input)), and any other rule reads
  the images it can. The Router never fetches the image, and the backend
  gets the request as sent.
- `answer` and `context`: the model's answer and its grounding context, for
  a `stage: response` rule only.

Rules that read the same parts of the request share a call; when rules read
different parts, the call is a batch with an entry per text they read.

### Send the conversation as one text

A rule that reads more than the current turn sends the model an object state,
with a part per input. Some deployments take only text states, such as a
`systemone` deployment whose gateway accepts `vllm-sr/5.0` text states only.
`input.render: text` sends the same reading as one plain text, a labelled
section per turn in conversation order:

```yaml
recipes:
  - name: default
    signals:
      systemone:
        - name: role
          question:
            type: choice
            instructions: What does the instruction ask for?
            choices: [{key: plan}, {key: implement}, {key: quick}]
          input:
            history_turns: 1
            render: text
```

On an agent session's second instruction the model reads:

```text
Previous instruction:
Plan the cache migration.

Previous answer:
Plan: move the reads, then the writes.

Current instruction:
Now write the tests.
```

- An earlier instruction is a `Previous instruction:` section. An assistant
  turn the rule reads is a `Previous answer:` section: through
  `previous_turns`, or the answer the current instruction replies to, which a
  rule that reads earlier instructions (`history_turns`, `history`) and a
  `user_feedbacks` rule read.
- An answer goes as its first and last bytes, 2 KB at most, enough to read
  the current instruction against.
- A text state never carries tool results: the configuration refuses
  `render: text` with `input.tool_results`, at the response stage, and on a
  `span` question, whose spans are places in the text it reads.
- A state of the current turn alone, such as a session's first instruction, is
  that turn's text, without a label, as without `render`.
- `max_state_bytes` caps each section, the current instruction to its head and
  tail and an earlier one to its tail, and a long state is bounded section by
  section, so a long earlier turn never pushes the current instruction out.

[`user_feedbacks`](application/user-feedback) and
[`turn_relation`](application/turn-relation) rules take `input.history_turns`,
`input.render` and `input.max_state_bytes` too. Rules of one deployment that
read the same input, a `systemone` rule's and theirs alike, read the same
text: the stage asks all their questions about one state, in one call.

### Read the whole input

A rule reads what fits the model's input and drops the rest
(`coverage: truncate`). With `coverage: full` the model reads all of it, in
windows when it is longer than one input. When the answer could not cover the
whole input (the scan budget ran out, the model could not tell its coverage,
or the input exceeds the model's length), `on_unscanned` decides what the
rule reports: `match`, `no_match`, or `unknown` (default), which leaves the
decision's failure policy to decide. A tool result the Router cannot read as
text, such as an image or an unsupported block, is unread input of a rule that
reads `input.tool_results`, and an image no decision model decodes, or one
older than the newest its deployment reads, is unread input of a rule that
reads `input.image`. `on_unscanned` decides both the same
way:

```yaml
recipes:
  - name: default
    signals:
      systemone:
        - name: account_ids
          question:
            type: span
            instructions: Which spans are account or order numbers?
            labels:
              - key: account_number
                description: a customer account or order number
          coverage: full
          on_unscanned: match
```

### Questions about the answer

`stage: response` asks the question about the model's answer, with
`input.answer` and `input.context` naming what it reads. A response plugin
such as [`response_guard`](../plugin/response-guard) reads such a rule; a
decision's rules cannot, because a decision routes the request before an
answer exists, and the configuration is refused if one does.

### Set and span questions

A `set` question names labels and asks which apply; a `span` question asks
where in the request each label occurs. Both take `labels` instead of
`choices`, each with a `key` and an optional `description`, and conditions on
them name a label or, to match any counted label, none:

```yaml
recipes:
  - name: default
    signals:
      systemone:
        - name: support_topics
          question:
            type: set
            instructions: Which topics does the request mention?
            labels:
              - key: billing
                description: payments, invoices or refunds
              - key: shipping
                description: deliveries, tracking or returns
              - key: other
                description: anything else
          ignore_labels: [other]
        - name: account_ids
          question:
            type: span
            instructions: Which spans are account or order numbers?
            labels:
              - key: account_number
                description: a customer account or order number
    decisions:
      - name: billing-with-account
        priority: 200
        rules:
          operator: AND
          conditions:
            - type: systemone
              name: support_topics
              label: billing
            - type: systemone
              name: account_ids
        modelRefs:
          - model: support-model
```

- `threshold` (0 to 1) replaces the model's own decision threshold for the
  question. Without it the model applies its calibrated threshold, which is
  what decides `selected` labels and found spans.
- `head` (`span` only) names the span head that answers on models with two:
  `router` (trained on personal data, unsupported claims and toxic spans) or
  `broad` (open extraction). Without it the model chooses by its own rule.
  Only Vela 2.0 0.8B, 4B and 9B have a broad head; a rule that names
  `head: broad` on another built-in model (vela3-fast, the other Vela 3.0
  models, Vela 2.0 0.3B) fails to load with `span_head_unsupported`. A
  `systemone` deployment's heads are unknown at load; its API refuses a head
  it lacks.
- A rule's `predicate` replaces the model's selection: `gte: 0.8` on a `set`
  rule matches the labels whose probability is at least 0.8.
- A model without native `set` support answers a set as one `noul` question
  per label, in the same call.
- A `span` rule on a deployment that answers no span questions is refused
  with `span_required`. The default decision model returns spans; the d3
  family and Decision 1.0 and 2.0 do not.

### When the model gives no answer

While the model is loading, overloaded or slower than `timeout_ms`, the rule
is unknown. `rules.on_unknown` on the decision, or `on_error: match |
no_match` on a condition, decides what an unknown answer means. Truncating to
the deployment's scan budget shortens only what the rule reads; it does not
shorten the request sent to the selected backend.

To see which rules matched, use the routing preview
(`POST /api/v1/routing/preview`), or, for callers allowed debug headers, the
`signals` member of the `x-vsr-trace` response header, which lists each
matched rule as `systemone:<name>`.

### Questions for an agent session

Four fragments ask what an agent session's instruction means for the model
that serves the session. They read the input above, `history_turns: 1` as one
text, so the stage asks them in the instruction's one call:

- [`pace.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/systemone/pace.yaml):
  whether the instruction explicitly asks for speed or less depth (`faster`),
  for more careful reasoning (`deeper`), or for neither (`normal`).
- [`continuity.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/systemone/continuity.yaml):
  whether it continues the previous instruction's task (`continues`), starts
  a new subtask toward the same goal (`related`), goes back to a task from
  before the previous instruction (`returns:1` to `returns:3`, by its number in
  the session memory's list of earlier tasks), or starts an unrelated task or
  a question on another topic (`new`).
- [`feedback.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/systemone/feedback.yaml):
  whether it says the previous answer is wrong (`negative-explicit`), shows
  that the answer fell short without saying so (`negative-implicit`), approves
  it (`positive`), or says nothing about it (`neutral`).
- [`task-type.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/systemone/task-type.yaml):
  the kind of work it asks for. `code` means writing, changing, fixing,
  reviewing, testing, running or explaining code. `knowledge` is a question
  answered from facts or reasoning, even about programming, when it needs no
  code. `writing` is composing or editing prose, and `other` is anything else.
  A continuation has the type of the work it continues.

Each option quotes its cues and the counter-examples it is worded against.
"Good. Continue with the tests" continues the task and approves the answer. A
task that mentions failures, such as "fix anything that fails", says nothing
about the answer. A short question on another topic is a new task.

When the decision model gives no answer, a decision can still read the
conversation. The [`conversation`](heuristic/conversation#read-how-the-turn-is-going)
facts count failing tool results and test runs, an interrupt and a repeated
instruction. The anchored cues of
[`session-cues.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/keyword/session-cues.yaml)
read approval, a side question, a return to an earlier task, a complaint, a
bare re-ask, an ask for another approach, and an ask for speed or for more
careful reasoning, in English and Chinese. Its `wrong_cue` refers to
the last answer, as in "that's wrong" or "still fails", so a task that
mentions failures does not match it. A decision that keeps the session's model
on a continuation can read the answer, and the cue only when there is no
answer:

```yaml
recipes:
  - name: default
    signals:
      systemone:
        # Shortened; the whole question is in continuity.yaml.
        - name: continuity
          question:
            type: choice
            instructions: How does the current instruction relate to the task the previous instruction asked for?
            choices: [{key: continues}, {key: related}, {key: "returns:1"}, {key: "returns:2"}, {key: "returns:3"}, {key: new}]
          input: {history_turns: 1, render: text, max_state_bytes: 8000}
      keywords:
        # Shortened; the whole cue is in session-cues.yaml.
        - name: satisfied_cue
          operator: OR
          method: regex
          keywords: ['(?i)\A[\s"“*]*(?:good|great|thanks|continue|go on)\b']
    decisions:
      - name: keep-going
        priority: 300
        rules:
          operator: OR
          conditions:
            - {type: systemone, name: continuity, label: continues, on_error: no_match}
            - operator: AND
              conditions:
                - {type: systemone, name: continuity, label: continues, on_error: match}
                - {type: keyword, name: satisfied_cue}
        modelRefs:
          - model: session-model
```

An answer decides the first condition. The second passes an unknown answer
(`on_error: match`) and then needs the cue, so a given answer other than
`continues` matches neither.
