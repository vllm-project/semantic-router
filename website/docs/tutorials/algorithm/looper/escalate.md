---
title: Escalate
description: escalate calls a decision's candidates one at a time, in order, and returns the first answer it accepts.
---

# Escalate

## Overview

`escalate` calls a decision's candidates one at a time, in order, and returns
the first answer it accepts. It can start with a small or cheap model and pay
for a stronger one only when the first answer is not good enough.

It is an executor on both APIs:

- **Chat**: one accept check judges each answer, by its token confidence, by
  the decision model's `answer_check` question, or by the `refusal` question.
- **System One**: each stage answers the original typed request; native
  acceptance rules check every answer before the next stage is tried, and the
  complete response is returned unchanged.

## Key Advantages

- Escalates small-to-large or cheap-to-expensive instead of fixing a winner.
- Makes the stopping condition explicit and reviewable per decision.
- Bounds the worst case with the executor's `budget`: a deadline and a call
  limit shared by every attempt.
- Keeps System One answers intact: it never turns a native answer into Chat
  text or invents confidence for a missing answer.

## What Problem Does It Solve?

Always calling the strongest model spends its full cost on easy requests.
Escalate tries the cheaper candidate first and moves on only when its answer
fails an explicit check, so stronger models are paid for on the requests that
need them. The policy lives in router configuration instead of application
code.

## When to Use

- A route has candidates of different size or cost, and a cheaper answer is
  often good enough.
- You can state what makes an answer acceptable: token confidence, an
  answer-quality check, a refusal check, or, on System One, native answer
  probabilities.
- The route can accept the extra latency of a second call when the first
  answer is rejected.

## Configuration

Escalate's settings are the `escalate` block. Like every executor, it also
reads `budget` and `on_error` beside its type.

### On Chat

```yaml
recipes:
  - name: default
    decisions:
      - name: verified-answers
        priority: 100
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: qwen3-8b
          - model: qwen3-32b
        algorithm:
          type: escalate
          budget: {deadline: 60s, max_calls: 2}
          on_error: last_attempt
          escalate:
            order: size
            accept:
              confidence:
                method: hybrid
                gte: 0.72 # placeholder: choose it from your own scores, see below
```

`order` sets the escalation order: `size` tries the smallest
`providers.models[].param_size` first, `cost` the cheapest priced model
first, and omitting it keeps the `modelRefs` order. `size` reads the leading
count of a size, so `397B (17B active)` is 397B and `1.6T` is 1600B. A model
without a readable size, or for `cost` without pricing, is tried last; a Model
whose catalog [list price](../../../installation/catalog-backed-models#list-prices)
prices it is placed by that price.

`accept` names exactly one check:

| Check | Accepts an answer when |
| --- | --- |
| `confidence: {method, gte}` | The answer's confidence is at least `gte` |
| `systemone: {gte}` | The decision model's, or a named System One deployment's, `answer_check` question finds the answer acceptable with probability at least `gte` |
| `refusal: false` | The decision model's `refusal` question does not flag the answer as a refusal |

The confidence methods read token log probabilities from the candidate's
response, so the backend must return them:

| Method | Confidence |
| --- | --- |
| `avg_logprob` (default) | Average token log probability, mapped from `[-3, 0]` to `[0, 1]` |
| `margin` | Average margin between the top two token log probabilities, mapped to `[0, 1]` |
| `hybrid` | `logprob_weight × avg_logprob + margin_weight × margin`, with weights from `hybrid_weights`; both default to `0.5`, and the two weights must sum to `1` |
| `self_verify` | The same model grades its own answer in one extra call |

`gte` is required and lies in `[0, 1]`. `token_filter: tool_call_args`
scores only the generated tool-call arguments instead of every token;
`all` (the default) scores every token.

:::warning Confidence ranks answers; it is not a probability
A higher score means the model was more certain while writing the answer,
but the value is not calibrated: `gte: 0.72` does not mean "72% likely to be
correct". Averaged over a whole answer, most tokens are near certain, so
scores cluster near `1`, and where they fall differs by model, workload and
answer length. In the measurement reported in
[#8425](https://github.com/vllm-project/semantic-router/issues/8425)
(Qwen3-0.6B and Qwen3-1.7B on vLLM, 250 GSM8K and MBPP answers each), no
`avg_logprob` or `hybrid` score fell below 0.8, so `gte: 0.72` never
escalated, although the smaller model failed about half of the tasks. Choose
`gte` from your own scores, as described in [Choose `gte`](#choose-gte).
:::

`systemone: {gte, deployment, timeout_ms}` asks the decision model, or the
named System One deployment, its `answer_check` preset question about the
request and the candidate's answer. The request is the user's own words in the
last user turn that has some: its string content or its joined text parts,
without `<system-reminder>` blocks. A turn of reminders only leaves the request
to an earlier turn, and when no turn has words of its own, the last turn's
reminders are the request. `refusal: false` asks the `refusal`
preset question; `refusal: true` is rejected, because it would accept only
refusals. Both checks are one decision-model call per judged answer; the call
counts against the executor's `deadline` but not its `max_calls`. An answer
that calls tools is judged with each call's tool name and arguments after its
text.

`on_error` decides what happens when no answer is accepted:

- `last_attempt` (the default) serves the last answer whose check ran.
- `fail` fails the request.

A failed model call, or an answer whose check cannot run, such as one returned
without the log probabilities a confidence method needs, always moves on to the
next candidate. When no candidate returns a judged answer, the request fails.

`budget` bounds the run: `max_calls` caps the candidate calls (and
`self_verify`'s extra calls) below the Router's per-request limit, and
`deadline` caps their wall-clock time. A run that exhausts its budget fails.

#### Attempt observability

Escalate executions create a `looper.execute` trace span with one
`looper.attempt` child for each dispatched candidate or verifier call. Router
Replay stores the corresponding bounded, content-free attempt records under
`route_diagnostics.looper`, including status, threshold outcome, token usage,
latency, and the final attempt ordinal. Prompts, responses, reasoning, endpoint
URLs, credentials, and raw errors are never included in this structure.

Every escalation sends the request to another candidate model. Make sure every
candidate is allowed by the route's data policy, and bound latency and cost for
the worst-case chain.

#### Choose `gte`

Each attempt record in `route_diagnostics.looper.attempts` carries the judged
answer's `score`, the `threshold` it was compared with and whether it was
`accepted`; `ordinal: 1` is the first candidate. To pick a confidence threshold
from the traffic it will judge:

1. Serve a representative sample of requests with `gte: 0`. Every first answer
   that is scored is accepted, so it does not escalate, and Replay records its
   score. A first answer that cannot be scored, such as one returned without
   the log probabilities the method needs, still escalates, and its attempt has
   no `score`.
2. Read the first attempts from the management API (`limit` is capped at 100;
   page with `offset`). Keep only numeric scores, and report separately the
   share of first attempts that were not scored:

   ```bash
   curl -sS 'http://localhost:8080/api/v1/observability/replays?decision=verified-answers&limit=100' \
     -H "Authorization: Bearer ${VSR_MGMT_TOKEN}" |
     jq '[.data[].route_diagnostics.looper.attempts[]? | select(.ordinal == 1)]
       | {first_attempts: length,
          unscored_pct: (if length == 0 then 0
            else 100 * (map(select(.score | type != "number")) | length) / length end),
          scores: (map(.score | select(type == "number")) | sort)}'
   ```

   Unscored first answers escalate whatever `gte` is, so fix the backend's
   log probabilities before relying on a threshold if that share is not near
   zero.

3. Set `gte` to the percentile of those scores that matches the share of
   requests you are willing to escalate: the 20th percentile escalates about
   20% of similar traffic.
4. Check answer quality on graded samples before and after. A low score marks
   answers that are more often wrong, but it does not say which of them the
   next candidate answers correctly.

Derive `gte` again when the first candidate, its prompts, the confidence
method or `token_filter` change.

#### Check answers with your own verifier

When a request carries something an answer can be checked against, such as
example tests, a JSON schema or a reference value, a deterministic check is a
stronger accept rule than confidence. Put the check behind a
[remote System One deployment](../../../system-one/deploy/deployments.md#remote-system-one-apis)
and name it in `accept.systemone`:

```yaml
global:
  model_catalog:
    deployments:
      tests-verifier:
        provider: systemone
        schema: vllm-sr/5.0
        endpoint: http://tests-verifier.internal:8006/v1/systemone
        model: tests-verifier
        capabilities: {question_types: [noul]}
recipes:
  - name: default
    decisions:
      - name: code-with-tests
        priority: 200
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: qwen3-8b
          - model: qwen3-32b
        algorithm:
          type: escalate
          budget: {deadline: 120s, max_calls: 2}
          on_error: last_attempt
          escalate:
            accept:
              systemone: {gte: 0.5, deployment: tests-verifier, timeout_ms: 30000}
```

For each judged answer the Router sends one `answer_check` question. The state
holds two parts, `request` (the user's words, chosen as described above) and
`answer` (the candidate's text, then its tool calls), with
`roles: {request: user, answer: answer}`. The question is a `noul` with
`require_full_input: true`. The deployment replies like any
[System One answer](../../../system-one/use/api.md#the-response), with one
addition:

```json
{"answers": {"answer_check": {"type": "noul", "noul": 1.0, "input_coverage": "complete"}}}
```

- `noul` is the probability that the answer is acceptable. A deterministic
  check returns `1.0` or `0.0`, so any `gte` in `(0, 1]` gives the same
  decisions. For a model-based checker, choose `gte` from its scores as in
  [Choose `gte`](#choose-gte).
- A request with nothing to check should get `1.0`, so its first answer is
  served, or be kept off the decision by its `rules`.
- `input_coverage: "complete"` is required. The preset asks for the whole input
  to be read, so a reply without it, or with `partial`, is not trusted.
- A reply that is missing, carries an error, lacks `input_coverage`, or
  arrives after `timeout_ms` means the check could not run. The answer is
  then unusable, not rejected: the escalation moves on, and `last_attempt`
  never serves it. When no check runs, the request fails under either
  `on_error`, so a verifier that is down fails requests rather than letting
  unchecked answers through.
- In Replay, a checked attempt has `verifier_type: answer_check` with its
  `score` and `threshold`. An attempt whose check could not run has reason
  `unusable_response` and no score.

A verifier that runs model-written code must isolate it: no network, bounded
memory, CPU and time, a read-only filesystem, and an unprivileged user. Keep
`timeout_ms` above the slowest check, and the `deadline` above both candidate
calls plus their checks.

In the measurement reported in
[#9165](https://github.com/vllm-project/semantic-router/issues/9165)
(Qwen3-4B escalating to Qwen3-14B-AWQ on MBPP, whose prompts show one of the
grading asserts), a verifier that ran the 4B answer against that assert
escalated 12 to 14% of the code requests. Over 400 dev and 400 held-out items
it gained +0.045 over a random choice of the same share. Escalating the same
number of lowest-`avg_logprob` answers gained +0.008 and +0.025.
Requests without a check to run should keep a confidence or decision-model
rule, or none.

### On System One

A recipe published with `api: systemone` runs escalate with
`escalate.stages`. This guide starts with **Decision 2.0 Kai 0.6B → Vega 27B**:

- Kai answers the original request, and escalate checks that answer before
  deciding whether to call Vega.
- There is no separate mandatory Kai classification call, and the recipe does
  not run again after the first answer.
- It supports `choice`, `score`, `noul`, `box`, `set` and `span` requests, and
  keeps the original question bundle together. A stage runs only if its model answers
  what the request needs; see
  [Route by what each model answers](#route-by-what-each-model-answers).

#### Connect the models

Model aliases are shared resources under `providers.models`. A local alias
refers to a model runtime deployment; a remote alias refers to a concrete
Engine or compatible System One endpoint. Choose one transport per alias.

```yaml
providers:
  models:
    - name: kai
      api_format: systemone
      deployment: local-kai
    - name: vega
      api_format: systemone
      provider_model_id: vllm-sr/Decision-2.0-Vega-27B
      backend_refs:
        - provider: systemone-compatible
          endpoint: http://engine.example.com:8900/v1

global:
  model_catalog:
    deployments:
      local-kai:
        provider: model_runtime
        artifact: vllm-sr/Decision-2.0-Kai-0.6B
        device: auto
```

- `provider_model_id` is the model name sent to the remote endpoint.
- If a backend requires authentication, set `auth: {api_key_env: <VARIABLE>}`
  on its backend ref. Credentials stay on that backend.
- Replicas of the same remote model go in its `backend_refs`; different models
  are separate aliases and stages.

#### Publish an auto entrypoint

An API-scoped entrypoint makes the recipe available as `vllm-sr/auto`. The
listener must explicitly allow that native name. Chat and System One aliases
are separate: publishing this entrypoint does not change the Chat default
recipe.

```yaml
listeners:
  - name: inference
    address: 127.0.0.1
    port: 8801
    apis:
      systemone:
        models: [vllm-sr/auto]

entrypoints:
  - api: systemone
    model_names: [vllm-sr/auto]
    recipe: native-escalate
```

Add client authentication to the listener before exposing it beyond a trusted
development environment. To allow a concrete model as well, add its native
provider alias to `apis.systemone.models`.

#### Define the stages

The following fragment accepts `choice`, `score` and `noul` requests. Kai
exits early only when every answer passes its type-specific gate.

:::warning The threshold is a pilot operating point
It was frozen for Decision 2.0 Kai → Vega, and is not a recommended default
or an accuracy guarantee. The
[reproduction guide](https://github.com/vllm-project/semantic-router/tree/main/tools/calibration/systemone_auto)
pins that experiment's models and public benchmark. Choose thresholds on
independent calibration data for your workload, then freeze them before
evaluation.
:::

```yaml
recipes:
  - name: default
  - name: native-escalate
    decisions:
      - name: answer
        rules: {}
        modelRefs: [{model: kai}, {model: vega}]
        algorithm:
          type: escalate
          budget: {deadline: 10s, max_calls: 2}
          escalate:
            quality:
              type: uncalibrated
              accept:
                native:
                  - {question_type: choice, field: top_probability, gte: 0}
                  - {question_type: score, field: top_probability, gte: 0}
                  - {question_type: noul, field: top_probability, gte: 0}
            stages:
              - name: fast
                model: kai
                accept:
                  native:
                    - {question_type: choice, field: top_probability, gte: 0.6059704079536342}
                    - {question_type: score, field: top_probability, gte: 0.6059704079536342}
                    - {question_type: noul, field: top_probability, gte: 0.6059704079536342}
              - {name: strong, model: vega}
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    default: true
```

- **The common rules check validity, not accuracy.** The `gte: 0` rules
  require a valid distribution for every answer; they claim no accuracy floor.
- **Vega answers after Kai fails its gate.** Vega can return a complete valid
  answer after Kai fails the stricter early-exit gate.
- **The budget.** This sample has no model-backed routing signals, so its
  two-call budget covers Kai and, when needed, Vega. A transport retry that
  uses a call leaves fewer for later stages.

Stage rules:

- A stage runs a native model unless it says `kind: judge`, and is named by its
  model unless it sets `name`.
- `modelRefs` is the complete candidate roster. Each stage names one member,
  can set its own timeout, and cannot add a model the decision didn't declare.
- Stage names cannot use `abstain`, which is reserved for the judge's
  no-selection result.

Budget and deadline:

- **One budget per request.** The Router starts one deadline and
  physical-call ledger when the public request handler begins, before it reads
  the body.
- **The ceiling** is the largest `algorithm.budget.deadline` and
  `algorithm.budget.max_calls` among the recipe's native decisions. Once a
  decision is selected, both tighten to that decision's budget.
- **Signals count.** Decision signals and built-in model signals run inside
  the same deadline and ledger; their own timeouts remain upper bounds.
- **Every physical exchange counts,** including remote decision-model calls
  and provider transport retries. Signal telemetry tracks signal exchanges, and
  each stage's call telemetry includes its retries and judge calls.

When the budget runs out:

| Situation | What happens |
| --- | --- |
| Signals exhaust the request ceiling | The remaining signals stay unknown, and execution stops. |
| The selected decision's tighter budget is already spent | Its algorithm does not start. |

Both return `systemone_budget_exhausted` with `reason: max_calls` or
`reason: deadline`, and `model_calls` reports every physical exchange charged
so far. The ledger can't see work hidden inside an opaque external provider.

Acceptance:

- **Every required answer is validated** before a response is accepted.
  Missing answers, invalid values, unsupported question types and unproven
  full-input coverage never become successful results.
- **No stage accepted means unresolved.** System One escalate always fails
  rather than serving a rejected answer, so its `on_error` can only be `fail`.
- **Without `quality`,** a stage accepts any complete answer that passes its
  own rules.

:::note
The native budget does not replace HTTP server, proxy and client timeouts for
the complete request. Dashboard's operator diagnostics, for example, use the
management API's two-minute response write limit.
:::

#### Try the route

Combine the model, listener, entrypoint and recipe snippets in a configuration
file with `version: v0.5`, connect the Vega Engine endpoint, and start the Router:

```bash
vllm-sr serve --config config.yaml
```

Then send a request to its native endpoint. The question names and criteria
reach each attempted model unchanged. Use your listener's API key if
authentication is enabled.

```bash
curl -sS http://localhost:8801/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "vllm-sr/auto",
    "state": "I cannot sign into my account.",
    "questions": {
      "task": {
        "type": "choice",
        "require_full_input": true,
        "instructions": "Which team should handle this request?",
        "criteria": {
          "account": "Account access or authentication",
          "billing": "Payments, invoices or refunds"
        }
      }
    }
  }'
```

The response's `routing` field reports the selected model, stage and physical
algorithm model-call count, including retries. A `503` with
`systemone_unresolved` means no complete answer passed the configured rule; it
does not mean that an omitted answer was false. See the
[Router API (English)](https://vllm-sr.ai/docs/api/router#route-a-system-one-request)
for the response fields and error contract.

To try it in Dashboard:

1. Open **Models → Decision models**, select the **Playground** tab, and choose
   `vllm-sr/auto` under **Automatic routes**.
2. Load an example your recipe supports, or enter your own questions, then
   select **Run**. Dashboard uses your signed-in management permissions, so no
   public API key is needed.
3. Open the **Monitoring** tab for stage outcomes, request rates and latency.

These views describe live execution; evaluate labeled requests separately to
measure accuracy.

#### Route by what each model answers

Before the first stage, the Router compares what the request needs with what
each stage's model answers:

- **What a request needs:** its question types; `image` when it carries an
  image and `video` when it carries a video (in `images`, `videos` or
  `assets`); and `full_input` when a question sets `require_full_input`.
- **What a model answers** comes from the first of these that tells:
  - the card of the deployment its alias names, as the model runtime reports
    it or a `provider: systemone` API lists it;
  - the entry its backend lists for its `provider_model_id` (`GET /v1/models`
    beside the endpoint under `vllm-sr/5.0`, `GET <endpoint>/models` under
    `vllm-sr/4.0`), read once per configuration;
  - the deployment's `capabilities` (`question_types`, `modalities`), or the
    built-in catalog for a model the runtime serves.

  A model that nothing describes is asked as before.
- **A stage whose model lacks a need is skipped** without a call, and counted
  in `sr_systemone_stage_total` with `outcome="incapable"`.
- **When no stage's model can answer**, the request fails with `400` and
  `unsupported_capability`. Its `detail` names what is missing and each model,
  with what it lacks and where that came from:

  ```json
  {
    "detail": "no candidate model of decision \"answer\" answers this request, which needs box, image: kai lacks box, image (card); vega lacks box (listing)",
    "code": "unsupported_capability"
  }
  ```

- **A request that needs only `choice`, `noul` and `score` over text is not
  checked**, because every System One model answers it.

So one pool can hold a text model and a vision model: `choice` requests start
at the first stage as before, and `box` questions go to the vision model
alone. For an API that lists nothing, declare what its model answers on the
deployment its alias names:

```yaml
providers:
  models:
    - name: vision
      api_format: systemone
      deployment: gateway-vision

global:
  model_catalog:
    deployments:
      gateway-vision:
        provider: systemone
        endpoint: https://gateway.example.com/v1/systemone
        model: vision-27b
        capabilities:
          question_types: [choice, noul, score, box]
          modalities: [text, image]
```

A `box` answer counts as complete when its box lies within the image.
Acceptance rules can gate it with
`{question_type: box, field: confidence, gte: ...}`. A calibrated policy never
accepts it, because calibration covers `choice`, `score` and `noul`.

Auto needs a `set` question to name its labels in `criteria`. A `set` answer
counts as complete when `sets` gives every label a probability, selects only
those labels, and agrees with each label's own `<question>.<label>` answer.
Selecting no label is a complete answer. Acceptance rules can gate it with
`{question_type: set, field: probability_margin, gte: ...}`. A calibrated
policy never accepts it either.

Auto needs a `span` question to name its labels in `criteria`, and needs to
know the text the question reads: send a text state, or name a text part of an
object state with `over`. Any other request leaves the part to the model, so
auto refuses it with `400`. It also refuses two states that models read in
different ways:

- A text state that holds a JSON object, which some models read as that
  object. Send the object as the state and name its part with `over`.
- An object state without roles, which some models read as one text. A
  `vllm-sr/5.0` request has no roles unless it gives them, so give `roles`
  there.

A `span` answer counts as complete when the question's own answer is a valid
`noul` and `spans` lists its spans. Each span names a declared label, a
probability, and a `start` and an `end` in code points of the text the question
read, the end excluded, and its `text` is that range of the text. An empty list
is a complete answer; a missing or `null` list is not. Acceptance rules can
gate it on that `noul`, with
`{question_type: span, field: probability_margin, gte: ...}` or
`top_probability`. A calibrated policy reads that `noul` too.

Auto does not route `track` questions yet, so a request with one is refused
with `400`.

#### Add routing signals

Native signals inspect the complete task document, including its states and
questions. The request carries no Chat conversation or trusted identity, so
references to `authz`, `metadata`, `conversation`, `turn_relation`,
`user_feedback` and `input_modality` fail configuration validation, including
through projections.

Supported model-backed signals keep their own transport timeouts inside the shared request deadline and call ledger.

What a native recipe keeps and drops:

- **Kept:** the recipe's `strategy` still chooses among matching decisions,
  and provider-level retry and timeout settings still apply to remote
  exchanges.
- **Dropped:** native execution uses its explicit stages and budget instead of
  Chat fallback, candidate requirements, decision reliability, output
  contracts or adaptation controls. Keep Chat fallback disabled for this
  recipe.
- **Aliases only:** `modelRefs` declares aliases, and stage order decides
  selection, so Chat reasoning controls and model weights are rejected.

A recipe can contain several decisions, each with its own stages and budget.
For example, a keyword decision can send requests that mention an appeal
straight to Vega with one stage, while the default decision tries Kai → Vega.
Only the selected decision runs, and its budget tightens from the shared
request ceiling.

:::warning Keywords are hints, not authorization
Keywords inspect the task document, question text included, so callers can
trigger them deliberately. Don't use them for authorization or as a promise of
better accuracy.
:::

#### Choose acceptance evidence

An uncalibrated rule can inspect these observations:

| Field | Meaning |
| --- | --- |
| `top_probability` | Largest probability in the native answer distribution; for `noul`, `max(p, 1-p)`. For `span`, that of the question's `noul` |
| `confidence` | The confidence reported by the native model, when present: System One's published statistic for Choice and Score (see [Decisions](https://vllm-sr.ai/docs/model-runtime/reference/http-api#decisions)); since runtime contract 3.2.0 its values differ from earlier releases, so recheck thresholds |
| `probability_margin` | For `noul`, `2 × abs(p - 0.5)`; both confident true and confident false answers have a large margin. For `set`, the smallest such margin among its labels. For `span`, the margin of the question's `noul` |

- **Bounds.** A rule bounds its field with `gt`, `gte`, `lt` or `lte`, in
  `[0, 1]`.
- **Targets.** A rule can target a `question_type`, a named `question` or
  both, and optionally a named `state`. Every required answer needs rule
  coverage.
- **Stage rules only add.** A stage-local `accept` rule adds a condition; it
  cannot weaken the algorithm's common quality rule.

A high model probability is not a measured accuracy guarantee.
`quality.type: calibrated` instead names an immutable resource in
`evaluation.calibrations`, and declares `loss: bundle_error` and an explicit
`max_risk`. The runtime must verify the artifact's hash and its fit to the
deployed model, task and arrival population; a missing or incompatible
artifact never silently becomes an uncalibrated pass.

#### Use independently certified acceptance

:::warning Experimental
Calibrated execution is a narrower path. It currently supports native stages
in recipes without signals or projections; judges and model-backed signals
need more inference provenance before they can use it. Uncalibrated stages can
still use the full routing path and an optional judge.
:::

To prepare a `systemone-calibration/v1` artifact:

1. **Freeze the task:** its question instructions, criteria and inference
   options, the policy, and each probability bin's acceptance decision.
   - Input text can vary; changing a question creates a different task
     template.
   - `options.return_meta` controls evidence visibility, and doesn't change
     the task identity.
2. **Collect a fresh certification cohort,** independent from training and
   threshold selection.
   - Count source bundles, not their questions or augmented copies.
   - The statistics assume i.i.d. draws from the declared conditional
     population; a stratified benchmark average does not automatically
     satisfy that.
3. **Record the full native arrival history** and the actual model identity
   from each response. The runtime checks the model, revision, content hash,
   engine, dtype, numerics and accelerator; a model name alone is not enough.
4. **Record bundle-error counts in each frozen bin,** and keep the source
   manifest, labeling rules and gate-definition digest for audit.
   - A bundle is erroneous when any required answer fails the cohort's
     predeclared correctness rule.
   - The artifact's `certification` identifies the evaluated population and
     declares the independent sampling method.

How the runtime uses the counts:

- It computes a one-sided Clopper–Pearson upper bound, with a Bonferroni
  correction across all declared bins.
- Every predeclared accepting bin must meet `max_risk`, or loading fails.
- Counts can't turn a rejecting bin into an accepting one, because that would
  change the arrival population of later stages. An unvisited bin can have
  zero samples only while it stays rejecting.

What the artifact binds:

- **The recipe's execution semantics and frozen gates,** not a global
  configuration hash. Moving credentials, changing listeners or editing
  explanatory text doesn't invalidate it.
- **Unresolved requests:** missing runtime identity, an unknown task, an error
  history or an uncovered bin leave the request unresolved.
- **Its limits:** the declarations still need a dataset audit. The bound
  describes the evaluated population, and promises nothing about distribution
  shifts or an individual request.

The Go artifact helpers are `CalibrationTaskSHA256`, `CalibrationPolicySHA256`
and `CalibrationGateSHA256` in `pkg/systemone`.

:::note
Pilot tuning results are not certification artifacts. Even zero errors in 96
independent examples gives an upper risk bound of about 3.1% at 95%
confidence, before correcting for multiple bins.
:::

#### Add an optional LLM judge

A `kind: judge` stage calls a declared OpenAI-compatible provider alias and
selects a complete response from earlier native attempts. It preserves that
response's native answer probabilities; an LLM's self-reported confidence does
not replace them. Declare `generation.max_output_tokens` to bound its output.

For an uncalibrated experiment:

- Keep a minimum acceptance floor in the common quality rule, and put stricter
  early-exit thresholds in the native stages' `accept` rules.
- The judge can then choose a valid earlier answer that meets the common
  floor, even if it missed an early-exit threshold.
- If the common rule rejects an answer, the judge cannot make it pass by
  selecting it.

A judge is additional evidence to evaluate, not an accuracy guarantee.

```yaml
stages:
  - model: kai
    accept:
      native:
        - {question_type: choice, field: top_probability, gte: 0.9}
  - model: vega
    accept:
      native:
        - {question_type: choice, field: top_probability, gte: 0.9}
  - name: review
    kind: judge
    model: reviewer
    generation: {max_output_tokens: 256}
```

Add `reviewer` to the decision's `modelRefs` and connect it with
`api_format: openai` and increase this algorithm's budget to allow the third
call. The judge consumes the same shared request deadline and call ledger as
the native stages. Its output is a selection from prior complete native
responses, not a replacement answer synthesized by an LLM.

#### Measure the tradeoff

- **Compare on the same requests:** direct Kai, direct Vega and escalate.
- **Freeze before evaluating.** Choose acceptance thresholds on separate
  calibration data, then freeze the complete configuration.
- **Report together:** complete responses, unresolved requests, escalation
  rates and measured frontend latency.
- **Expect drift.** A threshold does not enforce a fixed fast-path fraction
  when the request distribution changes.

Count model-backed signals, retries and judge calls when measuring total
request cost; the algorithm call count covers only execution after the
decision is selected.

Offline replay helps choose experiments; it does not establish live latency or
GPU cost. The [calibration tools](https://github.com/vllm-project/semantic-router/tree/main/tools/calibration/systemone_auto)
include a pinned public JevBench command and separate research replay tools.

### Migrating from confidence and cascade

`escalate` replaces the Looper `confidence` algorithm and the native `cascade`.
`vllm-sr config migrate` rewrites both:

- `confidence.confidence_method` and `threshold` become
  `escalate.accept.confidence.method` and `gte`; `escalation_order: size` or
  `small_to_large` becomes `order: size`, `cost` stays `cost`, and `declared`
  keeps the `modelRefs` order.
- `confidence_method: automix_entailment` becomes `accept.systemone`: the
  decision model's `answer_check` question replaces the external verifier
  server, and its threshold becomes `gte`. Re-fit that threshold.
- `confidence.on_error: fail` becomes `algorithm.on_error: fail`, which now
  fails the request when no answer is accepted; a failed call moves on to the
  next candidate instead of stopping the run.
- A cascade's `quality` and `stages` move under `escalate`, each `acceptance`
  becomes `accept.native` with the predicate bounds on each rule, and native
  stages drop `kind: native`.

Reusable fragment: [`config/fragments/algorithm/looper/escalate.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/algorithm/looper/escalate.yaml).
