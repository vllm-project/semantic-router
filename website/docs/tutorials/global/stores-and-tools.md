---
title: Stores and Tools
description: Router-wide storage and tool settings, which back route-local plugins and the Router's tool behavior.
---

# Stores and Tools

## Overview

This page covers the shared storage and tool blocks inside `global:`.

These settings back route-local plugins and router-wide tool behavior.

## Key Advantages

- Centralizes shared backing stores instead of repeating them per route.
- Keeps response cache, memory, retrieval, and tool catalogs consistent.
- Lets route-local plugins stay small and focused.
- Makes shared infrastructure dependencies explicit.

## What Problem Does It Solve?

Route-local plugins often depend on shared storage or tool state. If those dependencies are configured ad hoc inside each route, the system becomes inconsistent and harder to operate.

These `global:` blocks solve that by defining shared backing services once.

## When to Use

Use these blocks when:

- multiple routes depend on the same response cache or memory backend
- retrieval features need one shared vector store
- the router should expose one shared tool catalog
- backing-store configuration belongs to the whole router rather than one route

## Configuration

### Response Cache

```yaml
global:
  stores:
    response_cache:
      backend_type: memory
  plugins:
    - type: response_cache
      configuration:
        enabled: true
        semantic:
          match:
            recall: {top_k: 1, min_similarity: 0.8}
```

The store holds the cache backend. A
[`response_cache` plugin](../plugin/response-cache) turns caching on: in
`global.plugins` for every request, or in a decision's plugins for that
decision's requests.

#### Negation guard

Bi-encoder similarity cannot tell *"turn on dark mode"* from *"turn off dark
mode"*: opposite-meaning queries often score above the recall's
`min_similarity` while real paraphrases score below it, so raising the
threshold does not reliably prevent false hits.

Every cache backend therefore applies a lexical guard before it serves a
semantic candidate:

- **What it catches:** negation cues and known antonym swaps in
  near-identical English token sets.
- **What it needs:** no model and no setting. It runs for the in-memory,
  Redis, Valkey, Milvus, Qdrant and hybrid caches.
- **What it misses:** changes with no cue, word-order-only changes and
  non-English changes.

Rejections are logged as `cache_negation_reject`, count as misses, and still
surface the rejected score as `cache_similarity` in `x-vsr-trace`. Remote and hybrid
backends reject candidates without an original query and continue checking the
bounded fetched candidate set. The same check also applies to hybrid's Milvus
fallback.

Earlier releases configured it with `polarity_guard`, including an NLI tier
(`nli`, `lexical+nli`) on the in-memory backend. The NLI model is retired and
the router refuses `polarity_guard`; `vllm-sr config migrate` removes it.

### Memory

The memory store supports three backends: `milvus` (default), `valkey`, and `qdrant`.
A [`context` plugin](../plugin/context#memory-sources) with a `memory` source
reads and writes it, in `global.plugins` for every request or in a decision's
plugins for that decision's requests:

```yaml
global:
  plugins:
    - type: context
      configuration:
        enabled: true
        sources:
          - type: memory
```

**Milvus backend** (default):

```yaml
global:
  stores:
    memory:
      milvus:
        address: milvus:19530
        collection: agentic_memory
        dimension: 256
```

**Valkey backend** (requires Valkey with Search module):

```yaml
global:
  stores:
    memory:
      backend: valkey
      valkey:
        host: valkey
        port: 6379
        dimension: 256
        collection_prefix: "mem:"
        index_name: mem_idx
        metric_type: COSINE
```

**Qdrant backend**:

```yaml
global:
  stores:
    memory:
      backend: qdrant
      qdrant:
        host: qdrant
        port: 6334
        collection: agentic_memory
        dimension: 256
      default_retrieval_limit: 5
      default_similarity_threshold: 0.30
```

All three examples embed with Vela Embedding, which `embeddings.default`
names, so `dimension` is one of its sizes: 64, 128, 256, 512 or 768.

- **Another model.** A store indexed with another model names its deployment
  and dimension in an `embedding` block; see
  [Embeddings](../../model-runtime/guides/embeddings.md#stores-indexed-with-another-model).
- **Any other size** makes the Router log
  `Failed to create memory store: … Memory will be disabled`, and run without
  memory.

:::note
The Qdrant example's 0.30 threshold, on plain cosine scores, is a starting
point, not a calibrated value. Check unrelated queries and corrected facts
before using it with your data.
:::

For full deployment instructions, see:

- [Valkey Agentic Memory](../../installation/valkey-memory) — Docker, Kubernetes, config reference, tuning, and troubleshooting
- [Qdrant](../../installation/qdrant) — Docker, Kubernetes, config reference, tuning, and troubleshooting
- `config/runtime/memory/` for backend-specific configuration references

`query_rewrite.deployment` names the `openai_chat` deployment that rewrites a
query with its conversation before memory search; without it the query is
searched as written. The deployment's `limits.max_response_bytes` bounds each
rewrite response (1 MiB by default):

```yaml
global:
  model_catalog:
    deployments:
      rewriter:
        provider: openai_chat
        endpoint: http://llm.example.com:8000/v1
        model: qwen3
  stores:
    memory:
      query_rewrite: {deployment: rewriter}
```

#### Hybrid search and reflection

`hybrid_mode` and `reflection.algorithm` can be set globally under
`global.stores.memory` and overridden in a memory source of a decision's
`context` plugin. The
router refuses to start with any other value, including one set in a recipe's
decisions:

| Field | Accepted values | Default |
|-------|-----------------|---------|
| `hybrid_mode` | `weighted`, `rrf` (exact, lowercase) | `weighted` |
| `reflection.algorithm` | `heuristic`, `noop` | `heuristic` |

`hybrid_mode` takes effect only with `hybrid_search: true`. In `rrf` mode,
equal scores from one retriever share a rank. For example, if two memories
tie for first, the next ranks third. The router breaks ties in the combined
score by memory ID before applying the result limit.

With `rrf`, the similarity threshold applies to cosine scores before
ranking. Adaptive thresholding also uses the original cosine scores.
For example, at a floor of 0.7, a memory scoring 0.9 remains eligible
even if its reciprocal rank score is only 0.04.

Older configs that use `hybrid_mode: rerank` or `algorithm: recency_semantic`
fail at startup.
Replace them with `weighted` and `heuristic`, which is how those values
already ran.

#### Corrections

Memory stores each turn as it was said, so a fact and its later correction can
both be retrieved for the same request. The default memory filter
(`reflection.algorithm: heuristic`) drops the older turn when the user reports
a change to the same subject and fact. That can be a move, a job change or a
statement that something is no longer true. A move changes the
speaker's residence, not their parents' residence or their own work location.
A workplace type ("in a hospital") doesn't replace a work city ("in Boston").
A negative correction only rules out what it names: "I don't live in Boston
anymore" can retire Boston, but not Denver. Leaving a nursing role does not
retire a paramedic role. Changing Biscuit's breed does not change his weight
or another dog's breed.
A shared verb must keep its complement and a shared noun its purpose, so
"I work as a paramedic now" doesn't correct "I work out every
morning" and "my budget for groceries" doesn't correct "my budget for the Japan
trip". Moving to Denver does not change unrelated facts about Denver.
A quoted example (including a Markdown blockquote), a question,
a change made by someone else, or one that is
negated, hypothetical or only planned doesn't count. A session-window memory
loses only the corrected turn. New writes escape literal `Q:`, `A:` and `---`
lines and leading backslashes inside a message. Retrieval parses the stored
turn boundaries before restoring the original text in the prompt. Older
records keep their original decoding: a backslash that might have been
literal is not removed.
Windows stored before turn-boundary escaping can still lose a corrected turn, but
their turns never correct other memories.

Stored records don't change. An old turn is hidden only when its correction
belongs to the same user and project, passes the request's similarity bound
and optional judge, and fits the injection budget. The old turn must state a
single fact. A turn with
several sentences or clauses, such as "I live in Boston and work as a nurse" or
"I live in Boston, my dog is Biscuit", is kept because it may hold other facts.
When a turn is hidden, a reply sentence about something else stays in the
prompt, such as "Your dog Biscuit is a Boston terrier" after a move away from
Boston. Windows keep the current turn and the newest complete earlier turns
that fit. A resumed window uses the original time of a historical turn when the
retrieved memories include a unique matching standalone question and reply in
the same scope. Otherwise the window only establishes the order of its own
turns, not an earlier turn's time in another session.
New Milvus rows retain the fraction of the creation second in metadata. A
correction can therefore replace a fact written earlier in the same second.
Equal timestamps, or legacy rows without that precision in the same second,
do not establish an order between separate memories.
Corrections phrased another way or written in another language aren't
recognized yet. Setting `reflection.algorithm: noop` turns this off along with
the rest of the filter.

#### Write path bounds

Automatic persistence first respects the server's restrictions: Memory
enablement, the retention policy, and an explicit `store: {auto: false}` on the
selected decision's memory source. A Responses request can opt out, but cannot
override them. When policy permits persistence, the value comes from, most
specific first:

1. the Responses request's `auto_store`;
2. the decision's value;
3. `global.stores.memory`.

Only an omitted value falls back to the next level.

Response handling doesn't wait for persistence. Identity checks and capacity
reservation come before the bounded history snapshot, which is taken while the
response path still owns the conversation state; protocol encoding and writes
then run in the background. Other response-path Replay operations stay
synchronous.

Configure `global.stores.memory.persistence`:

| Field | Meaning | Default |
| --- | --- | --- |
| `timeout_seconds` | Seconds from reservation to timeout, including preparation, queue wait, and writing; 0–9,223,372,036 | 30 |
| `concurrency` | Worker slots, including preparation and writes; 0–64 | 8 |
| `queue` | Reserved attempts waiting for a worker; 0–1024 | 64 |
| `shutdown_grace_seconds` | Seconds to drain writes on reload or shutdown before cancellation; 0–9,223,372,036 | 5 |

Omit a field or set it to `0` to take the default. Negative values and values
above the listed limits fail configuration validation, before workers or queue
storage are allocated. That includes the initial `config_source: kubernetes`
document, before the controller loads routing CRDs.

Each persistence attempt has these limits:

| Limit | Value |
| --- | --- |
| Payload: request history, retained Responses history and the current assistant response, counted before think-tag stripping | 1 MiB, shared |
| History items | 256 messages or items |
| Nesting | 32 content levels |
| Structure: history and the current response together | 4096 nodes |

Length checks run before persistence capacity is reserved; text assembly and
history copying run only after admission. When an attempt is skipped:

| Outcome | Cause |
| --- | --- |
| `skipped` / `history_too_large`, `fail_open=true` | A limit is exceeded. No capacity is used, and nothing is truncated. |
| `skipped` / `memory_info_unavailable`, `fail_open=true` | User identity is missing. |
| `policy_blocked` | The jailbreak or hallucination policy blocked the response. |

Background contexts keep only the span context and tracestate.

For requests with a Router Replay record, accepted attempts reserve capacity
for `scheduled` and one terminal receipt, protecting both from queue
saturation:

- **Receipts can still be lost** to storage errors, an expired shutdown drain
  or a process crash.
- **Full capacity** rejects new writes with `queue_full` or
  `receipt_queue_full`; retired pools use `shutting_down`. These stay
  fail-open and are logged by request ID.
- **Monitor**
  `llm_plugin_execution_total{plugin_type="memory_persistence", status="rejected"}`.

Timeout and cancellation report one terminal outcome even while queued; cancelled
jobs do not start. Native embedding calls cannot be interrupted, so active work
retains its worker slot and resources until exit. Cancellation does not undo
writes already accepted by a backend.

### Vector Store

```yaml
global:
  stores:
    vector_store:
      enabled: true
      backend_type: milvus
      metadata_store: postgres
```

Supported backends: `memory`, `milvus`, `llama_stack`, `valkey`, `qdrant`.

The uploaded files themselves stay on the Router's disk, in `file_storage_dir`
(`/var/lib/vsr/data` by default).
[Files on the Router's disk](../../installation/storage-overview#router-local-files)
explains how each deployment keeps that directory writable and how to make it
persistent.

`metadata_store` controls the registry for vector-store and uploaded-file
metadata. Use `postgres` for restart-safe local or production-like stacks; the
CLI local runtime will provision Postgres and fill `metadata_postgres` connection
defaults when `metadata_store: postgres` is set. Use `memory` only for ephemeral
local experiments because store and file metadata is lost on router restart.

With embeddings from the [model runtime](../../model-runtime/guides/embeddings.md),
including Vela Embedding, each new vector store records the identity of the
representation that created its vectors:

- **Existing stores** stay visible, and their uploaded files are kept.
- **An incompatible or untagged store** returns
  `409 EMBEDDING_REINDEX_REQUIRED` on search or file attach. Create a new
  vector store and reattach the original uploaded file IDs to generate
  compatible vectors.
- **The identity is the Router's.** Client metadata cannot replace the
  `_router_embedding_identity` field.
- **RAG too.** The same check applies to request-time RAG and cached retrieval
  results.

:::note
The `llama_stack` backend embeds search queries remotely, so it can't be
combined with identity-bound runtime document embeddings. Use `memory`,
`milvus`, `valkey` or `qdrant` for that. Remote provider identity verification
is a separate capability.
:::

### Shared Redis connection

`global.stores.redis` is the connection the Router's Redis-backed stores share
when they name no address of their own: the
[learning state store](../learning/overview.md) (`state_store.backend: redis`)
and the Response API store (`response_api.store_backend: redis`). Several
Routers that share it hold the same sessions, so any replica serves any
session.

```yaml
global:
  stores:
    redis:
      sentinel:
        master_name: primary
        addresses: [valkey-sentinel-0:26379, valkey-sentinel-1:26379, valkey-sentinel-2:26379]
      username: router
      password_env: VALKEY_PASSWORD
      # tls: {ca_file: /etc/ssl/valkey/ca.pem}
  router:
    learning:
      state_store:
        backend: redis
        timeout_ms: 500
        redis: {key_prefix: "stg:router-session:v1:"}
  services:
    response_api:
      enabled: true
      store_backend: redis
      redis: {key_prefix: "stg:resp"}
```

- **One server or Sentinels.** `address` names one server. `sentinel` names the
  Sentinels that monitor a primary, and the clients follow the primary they
  announce after a failover.
- **Secrets stay out of the config.** `password_env` and
  `sentinel.password_env` name environment variables that hold the passwords.
  A named variable that is unset stops the store from starting, instead of
  connecting without a password.
- **Prefixes keep stores apart.** Each store keeps its own `key_prefix`, so
  environments that share one Redis keep their keys apart.
- **A store's own address wins.** A store that names an address, a cluster or
  a config file keeps using it, so existing configs don't change.
- **Failover.** During a failover no node takes writes until the Sentinels
  promote a replica, typically a second after their down timeout. The
  learning state store fails open to the Router's own memory: give it a
  `timeout_ms` of a few hundred milliseconds so its retries ride over the
  switch. The Response API store waits up to 10 s for a writable primary
  (`redis.failover_budget`, seconds), or less if the request has an earlier
  deadline; time spent in a Redis command counts toward that limit. It retries
  what a failover causes: a dial or Sentinel lookup that failed or timed out,
  `READONLY`, `LOADING`, `MASTERDOWN` and `NOREPLICAS` (a primary with
  `min-replicas-to-write` waiting for a replica). A create whose reply was lost
  is sent again, and finding its key then counts as success, since response ids
  are never reused. Set the budget above your measured failover time. If a
  buffered response's write still fails, the client gets `503`
  `response_store_unavailable`, which it can retry, instead of a completed
  response whose id no `previous_response_id` could find.
- **Each store keeps its timeouts.** The learning state store's `timeout_ms`
  and the Response API's `redis.dial_timeout`, `read_timeout` and
  `write_timeout` (seconds), with its `pool_size` and `max_retries`, apply to
  its client on the shared connection. A client asks a Sentinel for the
  primary on every new connection, and a Sentinel that went down with the old
  primary costs a dial timeout before the next one is asked; give the Response
  API a `dial_timeout` of 1 so history reads ride over the switch.
- **Guard verdicts** keep their own connection (`guard_verdicts.redis`), a
  Router-private store with its own credentials.

### Tools

Tool catalogs belong to decisions, not to `global`: the `select.tools_db_path`
of a decision's [tools plugin](../plugin/tools.md) names the catalog its
add mode chooses from.

## Data and Security

- Cache, memory, and vector stores can contain prompts, responses, embeddings,
  retrieved documents, or extracted memories. Configure authentication,
  encryption, retention, and tenant/user scope for the selected backend.
- Embedding dimensions must match existing collections. Rebuild or migrate an
  index when the embedding model or dimension changes.
- Tool selection controls what is shown to a model; it does not authorize tool
  execution. Enforce permissions at the tool service.
- See
  [complete backend examples](https://github.com/vllm-project/semantic-router/tree/main/config/runtime)
  and the full configuration contract in
  [`config/config.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/config.yaml).
