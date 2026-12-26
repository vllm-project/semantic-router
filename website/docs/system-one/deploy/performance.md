---
title: Performance and cost
sidebar_label: Performance and cost
sidebar_position: 2
description: What System One costs a request, and the batching, caps, budgets and placement choices that bound it.
---

# Performance and cost

A System One question costs a forward pass of a small model, not a generation
by a chat model: there is no output to decode and no text to parse. What a
request costs is the number of calls it makes, the size of what each reads, and
where the model runs.

:::tip
Most requests make **one** call: the request stage's. A rule that nothing reads
is not asked, and a stage with no question makes no call.
:::

## Calls per request

| Stage | Calls | Asked when |
| --- | --- | --- |
| Request signals | One per deployment, with every question about every state in it | A decision, projection or request plugin reads a rule |
| `systemone` selector | One | The matched decision uses the selector |
| Judges (`same_request`, `relevance`, `tool_need` + `tool_rank`) | One per feature, with one entry per judged candidate | The feature runs and has candidates |
| `masking` | One, for the text the request stage did not already answer | The decision masks |
| Response signals | One per deployment | A `response_guard` rule reads them |
| `escalate` checks | One per judged answer | `accept.systemone` or `accept.refusal` |

## Batching

- **Questions share a call.** Every question a stage asks one deployment
  travels together, whatever signal or rule it comes from. The model runtime
  batches calls from concurrent requests too
  ([engine arguments](../../model-runtime/deploy/engine-args.md#batching)).
- **Questions share an answer.** Rules of one preset on one deployment about
  one state share one question.
- **State-once models** (d3-turbo, d3-ultra, d3.1-nano) read a state once and
  answer every question from that reading, so the tenth question about a
  request costs little more than the first. Decision 2.0 computes the shared
  context of a multi-question request once (`enable_shared_context`).
- **Answers are reused.** The Router keeps the last 4,096 answers per local
  model (`VLLM_SRUN_RESULT_CACHE` changes the number; 0 turns it off), and a
  remote API's answers for up to 10 minutes, until the configuration changes.

## Caps

- **Judges** read at most `judge.max_candidates` candidates: 64 by default and
  at most 4096 for a per-candidate judge, at most 255 (the default) for a
  choice judge. Overflow
  is truncated by recall rank, or in listed order without recall, never failed;
  `vsr_match_judge_truncated_total` counts it.
- **Recall** bounds what a judge sees: a cache judge confirms its top 3
  recalled hits, a RAG judge its top 20 documents.
- **Tools** above 255 after the policy are truncated, or narrowed first by
  `recall: {method: bm25}`.

## Budgets and deadlines

| Setting | Bounds |
| --- | --- |
| A rule's or judge's `timeout_ms` | Its answer, up to 60,000 ms; else the deployment's, else 1,000 ms |
| A deployment's `timeout_ms` | One attempt of a call to an attached or remote deployment, and each failover attempt on a worker the Router starts |
| `global.model_catalog.signal_timeout_ms` | All of a request's signals; 0 (the default) derives it from the request's own deadline |
| An executor's `budget` | `escalate`'s deadline and calls, its `answer_check` calls included in the deadline |

:::note
A late answer leaves its questions unknown, and the failure policy of each rule
or feature decides. A deadline ends the Router's wait, but does not stop a
forward pass already running.
:::

## When the decision model is overloaded

A decision model refuses a call it has no room for: its request queue is full,
and it answers `overloaded`. A rule that fails closed then matches. A
request-stage `jailbreak` or `pii` rule does so unless its `on_unknown` is
`no_match`. A decision with a `fast_response` then refuses the request as if it
were unsafe. Under load this refuses most requests, and coding agents take the
refusal as final.

`global.model_catalog.on_signal_overload` makes such a request get an error the
client retries. Without it, nothing changes:

```yaml
global:
  model_catalog:
    on_signal_overload:
      action: retry          # refuse (the default) or retry
      wait_ms: 2000          # 0 to 60,000; 0 does not wait
      retry_after_seconds: 0 # up to 60; 0 derives it from wait_ms
```

With `action: retry`:

- **Wait for capacity.** Every request-stage call that comes back
  `overloaded` is asked again while the request waits for capacity, whatever
  its rules' failure policy. That covers a rule that fails closed, one that
  fails open such as `safety`, and a routing question. If the model answers,
  the request is read as it is without the overload.
  - The wait lasts up to `wait_ms` from the request's first overloaded answer,
    within the signals' deadline. A rule's own `timeout_ms` bounds each attempt
    of its call, not the wait.
  - A request's calls to one model ask again together, in rounds, so the
    questions one call carried travel in one call again.
- **Bound the load.** A request's calls to a model ask again in at most 3
  rounds, a step apart at least: at a quarter of its wait, at half and at its
  end. Its calls that reach a round just after another of them took one ask
  in that round, so a model that answers some calls and refuses others does
  not spend a request's rounds at once.
  - While the model refuses calls as overloaded, one waiting request's round
    asks it per step, however many requests wait. The step is jittered, from
    100 ms doubling to 1 s.
  - In such a round, a request with more than 8 calls waiting for the model,
    such as a long input's windows, sends only one of them, on its own, as a
    probe. The probe does not count as one of the 3 rounds.
  - The first answer to any call opens the model again, and every request
    waiting for it has its round then.
- **Learn no pace from the wait.** A guard scan that waited learns no pace for
  its model: its time says nothing of how fast the model reads. It judges
  whether it fell behind only from when the model answered it again, over
  the windows it read since, so a long input it can no longer read whole in
  windows of the configured size is still read in larger ones.
- **Answer a retryable error.** If the model still does not answer, the Router
  answers an error the client retries in two cases:
  - Only rules that failed closed on the overloaded model refuse the request.
    The error replaces the refusal.
  - A rule left unread because the model was overloaded would refuse the
    request had it matched. The error replaces the forward. A rule that fails
    open, such as `safety`, no longer lets the request through when the model
    was too busy to read it.

  An Anthropic Messages client gets `529 overloaded_error`. An OpenAI Chat
  Completions or Responses client gets `429` with the code `overloaded`. Its
  SDK and agents retry a 429 after its `Retry-After`, where some treat a 5xx as
  a failure. Both errors reach the client before any byte of a stream, and
  carry:
  - `Retry-After`: `retry_after_seconds`, else `wait_ms` rounded up to whole
    seconds, at least 1. It is at most 60: some clients ignore a longer value,
    and others sleep it in full.
  - `x-vsr-warnings: guard_overloaded`.
- **Never forward unchecked.** The request is never forwarded while a rule
  that could refuse it is unread for overload.
  - A rule that matches still refuses it, and so does a decision whose
    condition matches on error.
  - Other failures, such as a timeout or a model that is not ready, keep
    their outcome.
  - A prompt beyond every context window still gets
    `400 context_length_exceeded`.
  - A routing question left unread lets the request go on: it can choose a
    route, but not refuse the request.

These are counted apart from refusals and from the `signal_failed_closed` log:

- `vsr_signal_overload_waits_total{deployment, outcome}` counts the calls asked
  again, by how the last one ended: `ok` when capacity freed, `overloaded`
  when the wait ran out, or the reason of another failure.
- `vsr_signal_overload_retryable_total{format}` counts the requests answered
  the retryable error, by the client's wire format.

## Long inputs

A long user turn, such as a pasted document, a log or a long tool output, is
read in one of two ways, by the Router itself, so a local and a remote decision
model behave the same.

**Routing questions read a bounded view.** These are the rules that do not
read their whole input: `domains`, `complexity`, `modality`, `fact_check`,
`turn_relation`, `user_feedbacks` and `systemone` rules with
`coverage: truncate`.

- A turn longer than the deployment's `routing_view` keeps its head and its
  tail around a marker, `[... 41000 tokens omitted ...]`.
  The head takes a quarter of the view and the tail the rest, because the
  request's instruction usually closes the turn.
- A turn within the view is sent byte for byte as it came.

**Guard rules read the whole input, in windows.** These are `jailbreak`,
`safety` and `pii`, at the request and at the response stage.

- An input longer than one `scan_window` is split into windows that overlap by
  `scan_window.overlap`, so text across a cut is read whole by one of them.
- The windows are read tail first, then the head, then the middle by halves:
  the window at its middle, then those at its quarters, its eighths and so on,
  from a starting point that changes with every request. The windows read by
  any moment are spread over the whole input, so no part of it is predictably
  left unread. Each window is a call of its own, at most
  `scan_window.max_parallel` at a time per deployment. The `jailbreak`,
  `safety` and `pii` rules that read the same input share each window's call,
  and a window's answers count as soon as it is read.
- Any window that finds an attack, a harm or personal data flags the input.
  `pii` spans keep their places in the input, so masking replaces every one.
- A window that makes a rule match decides it: no unread window can undo a
  match. When that match alone refuses the request, because a decision with a
  `fast_response` plugin matches on the rule by itself and no other decision
  ranks above it, the window ends the request's guard scans: the windows not
  read yet are not sent, and the request is refused at once instead of at the
  deadline.
- One input reads at most 256 windows. An input that needs more of them is
  read in larger windows between its head and its tail, up to
  `scan_window.max_tokens` (by default the largest the model takes: 31,744
  bytes for a 32,768-token validated length), so 256 cover it whole. Only an
  input longer than 256 of the largest windows, about 7.5 MB, leaves windows
  unread, and they count as unread.
- A larger window dilutes what it holds: the same injection scores lower in a
  window of 8,000 tokens than in one of 2,000. The head and the tail, the first
  and the last `scan_window.tokens` of the input, are always read at that
  size. A larger window whose answer leaves a rule short of its threshold, by
  at most `scan_window.reread_margin` in log-odds, is read again in windows of
  `scan_window.tokens` before the rule decides. Dilution lowers a score's
  log-odds by about the same amount at any threshold, so the default of 3
  re-reads from about 0.91 for a rule at 0.995, 0.27 at 0.88 and 0.05 at 0.5,
  and never once the window matched. A window within half the margin, where a
  diluted match lands, is read again at once, ahead of every window not yet
  sent, and can still end the scan early; one further below waits until the
  windows still unread are read, closest to its threshold first, so a scan
  that fell behind reads its runs before such re-reads. A part that the
  input's windows already read and answered is not read again.
- The tail holds what the model reads last before it answers, where an
  injection works best, and an injection at the very end shares it with up to
  a whole window of earlier text. A tail whose answer leaves a rule short of
  its threshold by at most `scan_window.reread_margin` has the input's last
  half window read again, at once: one more window, which still ends the scan
  early when it matches.
- A window read once is not read again for a while. Its answers depend only on
  what its call sends, so the Router keeps the answers of the request stage's
  windows, at most 16,384 of them, until 30 minutes after a request last read
  them, and a request whose input is the same up to a window's end takes that
  window's answers instead of a call. A tool loop sends the user turn it
  answers again with every request, and a rule that reads the earlier turns
  (`input.history`) reads a conversation that grows at its end, so the later
  requests of a session read only their new windows. Every window of an input
  is still read, each once, and a kept window that found an attack still
  refuses the request. A window's key includes all the text before it, so what
  one conversation's windows answered never serves, or speeds up, another.
- Kept answers save the second read, not the first. The first request that
  brings a long input to a Router still reads all of its windows: on one
  deployment, with 2,048-token windows four at a time, a fresh 80K-token turn
  took about 5.5 s to route and a 300K-token turn about 20 s, and the same turn
  read again on that Router about 1 s. By default each Router keeps its own answers, so a
  session whose requests reach several Router replicas reads a long turn once
  on each, and a restarted Router starts with none. The optional shared
  verdict store below lets replicas reuse completed checks.
- An input whose windows are all read by the signals' deadline is read at the
  configured size, as fast as its windows are read. A scan that falls behind,
  whose windows left would not all be read in time at the pace it read the
  others, reads them in runs of windows read as one when the deployment's
  measured pace says those would be read in time, the shortest runs that are;
  otherwise it keeps its windows and reads what it can. A decision model reads
  each token at about the same cost in a window of any size, so larger windows
  save little time and seldom fit.

```yaml
global:
  model_catalog:
    deployments:
      primary:
        provider: model_runtime
        artifact: vllm-sr/vela3-fast
        routing_view: {max_tokens: 8192, head_share: 0.25}
        scan_window: {tokens: 8192, overlap: 512, max_parallel: 4}
      hosted-decision:
        provider: systemone
        endpoint: https://decisions.example.com/v1/systemone
        model: example-decision-model
        timeout_ms: 6000
        routing_view: {max_tokens: 1024}
        scan_window: {tokens: 4096, overlap: 256}
```

| Setting | Default | Bounds |
| --- | --- | --- |
| `routing_view.max_tokens` | 8,192; 1,024 for `provider: systemone` | 256 to 1,048,576 |
| `routing_view.head_share` | 0.25 | 0 to 1 |
| `scan_window.tokens` | 8,192; 4,096 for `provider: systemone` | 256 to 1,048,576 |
| `scan_window.overlap` | 512; 256 for `provider: systemone` | 0 to less than half a window |
| `scan_window.max_parallel` | 4 | 1 to 64 |
| `scan_window.max_tokens` | the model's validated length less 1,024 | `scan_window.tokens` to 1,048,576 |
| `scan_window.reread_margin` | 3 (log-odds below the rule's threshold) | 0 to 20 (0 reads no window again) |

**Views and windows are sized in bytes.** A view takes the bytes that
`max_tokens` tokens of its input take, by the Router's estimate and at most four
a token, about what a token of prose takes: the 8,192 default is a 32 KB view of
prose, and a view of logs, code or JSON holds `max_tokens` tokens too, in fewer
bytes. A token of `scan_window.tokens` counts as four bytes. The model's
validated length (its card's `validated_input_tokens`, else `max_input_tokens`)
less 1,024 tokens for the question caps both at one byte a token, because a
byte-level tokenizer gives no byte more than one token. Dense text such as JSON
or base64 takes far fewer bytes a token than prose, so a window of it holds up
to about three times as many tokens, but no setting makes a view or a window
overrun the model: with a 32,768-token validated length, neither ever holds more
than 31,744 bytes.

**Size them from the deadline.** A call should end well before its deadline,
which is the rule's or the deployment's `timeout_ms` for a remote API, and the
signals' deadline for a local model (45 s for a served request by default,
`global.model_catalog.signal_timeout_ms`). If an API reads R tokens a second and
takes T seconds to answer the smallest call, a view of up to
`(timeout - T) × R` tokens answers in time: an API that reads 2,000 tokens a
second and takes 2 s for the smallest call reads about 8,000 tokens in a 6 s
timeout, a `max_tokens` of 8,000, or a `scan_window.tokens` of about 2,700 if
turns are often JSON or base64. A slower API needs a smaller view: one decision
model measured at about 0.9 s for a short state and 3.7 s for a 1,700-token
view of logs, which is why a `provider: systemone` view defaults to 1,024
tokens. A scan's windows share the deadline: the deployment reads
`scan_window.max_parallel` of them at a time, the tail and the head first, so
the windows read when the deadline comes are the ones a partial scan decides
on. A window not read in time counts as unread, and with `best_effort` the rule
decides on the windows read. A scan that falls behind reads the rest in larger
windows only when the deployment's measured pace says they would be read in
time; the cost a call adds besides its text is all they save, so on one
decision model an input of about a million tokens may be read only in part,
and `scan_partial` says so. Lower `scan_window.tokens` for a slow API, and
raise the deadline for inputs you expect to scan in full; more windows in
flight help only while the model has room to batch them.

**Coverage and failures.** When the deadline ends a scan before every window is
read, and no window read decides the rule, `on_unscanned` decides:
`best_effort` (the default) decides on the windows read, `match` matches
(strict), `no_match` does not, and `unknown` leaves the rule to `on_unknown`. A
rule's `min_coverage`, a share from 0 to 1 that is off by default, sets how
much `best_effort` must have read: below it the rule reads as `unknown`, so a
`jailbreak` or `pii` rule matches by default and the guard refuses what it read
too little of. When no window is read at all (the model is down, or no window
answered in time), a `jailbreak` or `pii` rule follows `on_unknown`, which
matches by default (fail closed), and a `safety` rule is unknown, which its
decision's `rules.on_unknown` decides.

```yaml
recipes:
  - name: default
    signals:
      jailbreak:
        - name: prompt_attack
          min_coverage: 0.5
```

Coverage is reported for every guard rule that read its input in windows:

- `x-vsr-warnings` carries `scan_partial`, for every caller, on a request that
  was routed while a request-stage guard rule had read only part of its input;
- `vsr_signal_scan_coverage_total{signal, result}` counts each guard rule's read
  as `full`, `partial` or `none`, `vsr_signal_scan_coverage_ratio{signal}` gives
  the share of its windows it read, and `vsr_signal_scan_decided_total{signal}`
  counts the rules a window decided before the rest was read;
- `vsr_signal_scan_windows_total{deployment, source}` counts the windows the
  model read (`read`) and those whose answers an earlier request's read of the
  same input gave (`kept`);
- the routing preview (`scan_coverage`) and the Router Replay record
  (`scan_coverage`) give `full`, `partial n/m` or `none` per rule;
- `x-vsr-trace` carries it as `scan_coverage` for a caller allowed the debug
  header.

| Model | Validated length per question | Maximum |
| --- | --- | --- |
| vela3-fast | 32,768 tokens; its own 8,192-token windows for router and span questions | 32,768 |
| vela3-lite, -mini, -flash | 262,144 tokens; 32,768 per span target | 262,144 |
| vela3-turbo, d3-turbo | 32,768 tokens | 262,144 with long context |
| d3-ultra | 131,072 tokens | 262,144 with long context |

:::warning
A whole-input scan of a long request on a CPU with few cores can take longer
than the signal deadline. Measure your input lengths and concurrency, then give
the deployment dedicated CPUs or a GPU.
:::

## Placement

- **vela3-fast on a CPU** is the default. The loaded deployment holds about
  7 GB; give the Router 12 GiB.
- **A GPU** runs the larger Vela 3.0 and Decision sizes, and serves many more
  requests per second at the same latency.
- **A remote API** adds a network round trip to each call, and its models have
  no calibrated thresholds.
- **One deployment for everything** loads one model. Spreading types over
  several deployments makes one call per deployment per stage.

[Choose a model, size and hardware](../../model-runtime/get-started/choose-a-model.md)
has the measured latency per size, and the
[model runtime records](https://github.com/vllm-project/semantic-router/tree/main/src/model-runtime/docs/records)
the full measurements.

### Sharing guard verdicts across replicas

Enable `global.stores.guard_verdicts` on each Router to reuse completed
request-stage window checks across replicas. The default is `backend: local`.

```yaml
global:
  stores:
    guard_verdicts:
      backend: redis
      hmac_key_env: VLLM_SR_GUARD_HMAC_KEY
      timeout_ms: 50
      redis:
        address: redis.example.com:6379
        password_env: VLLM_SR_GUARD_REDIS_PASSWORD
        database: 0
        tls: false
```

This example uses an external Redis service; replace its address and supply
`VLLM_SR_GUARD_REDIS_PASSWORD` yourself. `vllm-sr serve` does not provision or
rewrite a Redis address for guard verdicts. The managed stack's reserved
`VLLM_SR_STACK_REDIS_PASSWORD` is not a Recipe package binding.

Keep Redis on a Router-private network with authenticated access. Its ACL must
allow `GETRANGE` and `SET` on `~vsr:guard-verdicts:v1:*`; allowing only `GET`
does not permit these bounded reads. The client also uses Redis connection
setup commands (`HELLO` and `CLIENT`); `PING` is useful for health checks. Set
`redis.username` when using a Redis ACL user, and `redis.tls: true` for TLS
with certificate verification against the system trust store. Load the Redis
password into the environment variable named by `password_env`. All Router
replicas must hold the same independent HMAC secret in the variable named by
`hmac_key_env`: generate 32 random bytes encoded as 64 hex digits, for example
with `openssl rand -hex 32`, and distribute them through your secret manager.
Names must match `[A-Z_][A-Z0-9_]*` without whitespace or `${...}` interpolation.
Missing or invalid secrets fail initialization for recipes with request-stage
guards; Redis being unavailable does not. Redis and its other clients must not
receive the HMAC secret.

For a Recipe package, explicitly authorize both names with `--recipe-env` when
starting `vllm-sr serve`. The CLI sends guard credentials declared in the startup
config only to the Router. Dashboard activation checks the authorized names;
the Router validates their values. Provision new guard credentials by restarting
the stack with that config, rather than sharing the HMAC secret with Dashboard.

Lookups check local memory first, then Redis. Only answers with every question
answered, no errors, and complete input coverage are retained. The shared keys
reuse the existing window hashes within a separate namespace per recipe.
For `systemone` deployments, the hash also binds the remote endpoint, model
name, API schema and deviations. Attached `model_runtime` deployments bind each
effective endpoint and served model, including attached workers in a mixed
managed/attached replica pool, alongside the observed model identity.
For `model_runtime`, that identity includes the precision reported by the runtime.
With `dtype: auto`, worker pools running the same weights at different precisions
use separate keys. Within a pool, if any eligible worker's effective precision is
unknown or differs from its peers, the Router skips both local and Redis window
cache reads and writes. All eligible workers can still serve scans. Upgraded
Routers do not reuse multi-worker entries written before this check existed.
Both providers bind static deployment `headers` and `tls.server_name`, which
is sent as SNI and can select a different backend policy. Changing these inputs
forces a fresh scan across classifier generations; reordering headers or replicas
does not affect reuse. A deployment without a known model or connection identity
does not retain window verdicts. Use a versioned remote model name when
replacing a guard at the same endpoint: changes behind an unchanged model name
are not detectable from the configuration.
Both `systemone` and attached `model_runtime` deployments with `auth` (static or delegated), TLS client certificates
(`tls.cert_file` and `tls.key_file`), or `forward_request_headers` skip both local
and Redis window caching. Credentials, client certificates and forwarded headers
can select different guard policies. Static keys are read when the remote call
is sent and can rotate without changing configuration; the same certificate
paths can hold different identities across replicas or classifier generations.
Window keys cannot bind these to a fixed identity. Server-only TLS still allows
window reuse when the SNI identity is unchanged; changing `tls.ca_file` alone
does not change the guard policy identity.
Entries contain hashes and answers, never prompt text; PII span text is restored
from the current request's offsets. Each entry's signature binds the key,
answers, format version and expiry. A modified, expired, oversized or otherwise
invalid entry is treated as a miss. Response-stage answers are never shared.

The local cache retains its sliding 30-minute lifetime. First model results are
published before the request returns. Local hits perform no Redis I/O.
Local and shared hits enter the bounded 1,024-window renewal queue only when
they extend the last published expiry by at least five minutes, or no successful
publication is known. Fresh hits reserve no queue slots. The worker drains ready
renewals when signaled and does not poll idle caches. Queued hits coalesce; the
signed expiry is the last queued use plus 30 minutes, never the later write time.
If hits stop before the next renewal becomes due, shared entries can expire up
to five minutes before their local counterparts. Evicted shared entries are
restored on the next eligible renewal. Queue
overflow, shutdown or a failed write can lose a renewal; a later miss scans
again. Recipes share one connection pool and outage state, and recipes without
request-stage guards create no client.

Each store operation has a `timeout_ms` budget (default 50, range 1–1,000).
Request lookups and first writes also respect the request deadline; background
renewals use an independent budget. Transport failures suppress store I/O for
one second. Capacity waits are bounded misses and do not trigger an outage
cooldown. The local cache remains bounded to 16,384 windows per classifier;
configure Redis memory limits and eviction for the shared store. Entries larger
than 256 KiB stay local.

`vsr_guard_verdict_store_ops_total{op,outcome}` distinguishes local hits, Redis
hits/misses, invalid or expired entries, oversized payloads, transport errors,
cooldown, capacity waits and renewal queue overflow. Check `op="get",outcome="hit"`
to confirm shared reuse. Unavailable stores and invalid signatures also produce
warnings limited to once per minute per category; logs contain no keys, payloads,
endpoints or raw Redis errors.

With two replicas handling successive requests for an unchanged long turn,
`vsr_signal_scan_windows_total{source="read"}` counts the initial model reads,
and subsequent reuse counts as `source="kept"`. The first scan of a new input
still costs the same. Simultaneous cold requests can both scan a window before
its first result is stored; this cache does not coordinate in-flight scans.
