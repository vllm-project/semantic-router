---
title: Milvus
sidebar_label: Milvus
description: Use Milvus as the durable vector backend for response cache and other Router storage features.
---

# Milvus

Milvus is a distributed vector database that Semantic Router can use for a
durable response cache and other vector-backed features. Choose it when the
dataset must outgrow a single Router process, survive restarts, or be shared by
several Router replicas.

For a small local deployment, an in-memory cache is simpler. Valkey or Redis
may be a better fit when your team already operates their vector-search
extensions. Qdrant is another dedicated vector-store option. See
[Data and Storage](storage-overview) before selecting a backend.

## What this page configures

The examples below use Milvus for `global.stores.response_cache`. A decision
still needs a `response_cache` plugin before requests use that store.

Milvus can also back agentic memory or the general vector store, but those
features have separate schemas and retention requirements. Use distinct
collections when their data lifecycle differs.

## Prerequisites

- a Kubernetes cluster and Helm, or an existing reachable Milvus deployment
- persistent storage appropriate for your durability target
- private network access from every Router replica to Milvus gRPC (19530 by
  default)
- an embedding dimension that matches the Router's selected embedding model

## Deploy Milvus with Helm

The Milvus project maintains the Helm chart. The following starts a standalone
deployment suitable for development and evaluation:

```bash
helm repo add milvus https://zilliztech.github.io/milvus-helm/
helm repo update

helm upgrade --install milvus milvus/milvus \
  --namespace milvus \
  --create-namespace \
  --set cluster.enabled=false
```

Wait for the workload and inspect its Service:

```bash
kubectl get pods,service -n milvus
kubectl wait --for=condition=Ready pod \
  -l app.kubernetes.io/instance=milvus \
  -n milvus --timeout=10m
```

For production, use the topology, object storage, metadata store, persistence,
backup, and upgrade procedure documented by your Milvus distribution. Pin a
chart version and review its values rather than copying development defaults.

## Configure response cache

Use the `response_cache` key. A configuration that still writes
`semantic_cache` fails to load; `vllm-sr config migrate` renames it. The store
holds the backend, and a [`response_cache` plugin](../tutorials/plugin/response-cache)
turns caching on and sets the recall's `min_similarity`.

```yaml
global:
  stores:
    response_cache:
      backend_type: milvus
      max_entries: 50000
      ttl_seconds: 7200
      milvus:
        connection:
          host: milvus.milvus.svc.cluster.local
          port: 19530
          database: default
          timeout: 30
        collection:
          name: semantic_router_response_cache
          description: Semantic Router response-cache vectors
          vector_field:
            name: embedding
            dimension: 768
            metric_type: COSINE
          index:
            type: HNSW
            params:
              M: 16
              efConstruction: 200
        search:
          params:
            ef: 64
          topk: 10
          consistency_level: Bounded
        development:
          drop_collection_on_startup: false
          auto_create_collection: true
```

Set `dimension` to the size of the vectors the cache embeds: 768 with Vela
Embedding, which `embeddings.default` names, or the store's
`embedding.dimension` when it names another deployment. A mismatch causes
inserts or searches to fail.

Enable the route plugin on decisions that may read or populate the cache:

```yaml
recipes:
  - name: default
    decisions:
      - name: general-chat
        description: General requests that may use response cache.
        priority: 100
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: local/general
        plugins:
          - type: response_cache
            configuration:
              enabled: true
              semantic:
                match:
                  recall: {top_k: 3, min_similarity: 0.86}
```

Run configuration validation before rollout:

```bash
vllm-sr config validate --config config.yaml
```

## Network and transport security

The current response-cache connector opens an unauthenticated, plaintext gRPC
connection using `connection.host` and `connection.port`. It does not apply
Milvus username/password or TLS settings, so do not add those fields expecting
the response-cache client to enforce them.

Keep this connection on a private network. In Kubernetes, use NetworkPolicy to
allow only Router workloads to reach the Milvus Service and deny unrelated
namespaces. Do not expose the Service publicly. If your environment requires
authenticated or end-to-end TLS database connections, use a backend whose
current Router integration supports that requirement, or place a reviewed
in-cluster transport proxy in front of Milvus and test the complete path before
production rollout.

## Verify behavior

After deployment:

1. confirm the Router becomes ready and logs a successful Milvus connection;
2. send a request through a decision with the `response_cache` plugin;
3. repeat an equivalent request and inspect cache metrics or routing metadata;
4. confirm that the expected collection exists and its vector dimension is
   correct; and
5. exercise the same path from every Router replica.

Do not use a fixed latency expectation as a health check. Lookup time depends on
network distance, index size, index parameters, consistency level, storage, and
hardware. Measure it with your dataset and deployment.

## Migrate from another cache

Response-cache entries are derived data, so the safest migration is usually to
start a new empty Milvus collection and allow it to warm:

1. deploy and secure Milvus;
2. add the Milvus config without removing the old deployment's rollback path;
3. validate and roll out to a small traffic slice;
4. monitor connection errors, cache hit rate, memory, and request latency;
5. expand the rollout; and
6. retire the previous cache after its rollback window expires.

If the collection contains durable memory or uploaded documents rather than
reconstructible cache entries, follow a data migration and backup procedure
specific to that feature. Do not treat those collections as disposable.

## Backup and retention

Define retention from the data being stored, not from Milvus alone. Response
cache may contain request-derived embeddings, metadata, or responses. Limit
access, set TTLs, and document deletion behavior.

Use the Milvus project's supported backup tooling for durable collections and
test restoration into an isolated environment. Record the Milvus version,
collection schema, embedding model, and dimension with the backup.

## Router Memory updates across replicas

Each `MilvusStore.Update` resolves the configured collection name or alias
once. The Router reads and writes the same physical collection even if the
alias moves during the update. The next update follows the new binding.
For each physical collection, the Router creates or loads a separate
`sr_memory_updates_<collection ID>` collection in the same Milvus database.
Give each writer permission to describe the memory collection and to create,
index, load, insert, query and delete rows in the claims collection. Upgrade
all writers sharing the memory collection before allowing concurrent updates.

Each update registers a unique claim for the memory ID before reading the
record. If another claim is present, the caller receives
`memory.ErrMemoryUpdateConflict` and can retry the original patch with backoff.
Claims coordinate calls to `Update`. Direct Milvus writes and deletes from
other replicas can still race with an update.

The Router sends the merged row once. If the write times out or the reply
is lost, the Router retains the claim because the write may still complete.
Custom Go clients wrapping the Milvus SDK must implement
`memory.MilvusUpdateWriter` to support single-attempt updates.
For collections configured with session consistency, Router Memory uses
strong reads so the writer can see its own changes. Other collection
defaults are unchanged.

Claims have no expiry because a paused writer could resume after a timeout.
A crashed writer, an unconfirmed upsert, or a failed cleanup can leave a
claim that blocks updates to that memory ID. If conflicts persist, pause all
writers to that collection and verify that outstanding writes have finished.
Read the affected memory with strong consistency, then remove the abandoned
claim by `claim_id` from the claims collection before resuming updates.

## Troubleshooting

### `milvus configuration is required`

`backend_type: milvus` requires the nested
`global.stores.response_cache.milvus` block. Check indentation and validate the
complete config.

### Collection does not exist

For development, set `development.auto_create_collection: true`. In a
controlled production environment, pre-create the collection and leave
automatic creation disabled. Ensure the schema and vector dimension match the
Router config.

### Existing collection has the wrong vector dimension

At startup, the response cache and Router Memory check an existing collection's
vector field against the resolved embedding dimension. If they differ, the
error names the collection, stored dimension, and expected dimension. Use a
new collection for the new dimension, or migrate and re-embed the existing
data. The check does not modify the collection.

### Rebuild a vector store index with cosine

The general vector store scores matches by cosine similarity. Collections
created by earlier releases have an inner product (`IP`) index. The Router keeps
searching them with inner product and logs a warning that names the collection.
If your embeddings are not unit length, their scores do not match the configured
similarity threshold and results can be ranked incorrectly.

Rebuilding the index fixes this without re-embedding or re-inserting data.
Searches of the collection fail from `release_collection` until
`load_collection` finishes, so run it in a maintenance window:

```python
from pymilvus import MilvusClient

client = MilvusClient(uri="http://localhost:19530")
name = "vsr_vs_<vector-store-id>"

client.release_collection(name)
for index_name in client.list_indexes(name, field_name="embedding"):
    client.drop_index(name, index_name)

index_params = client.prepare_index_params()
index_params.add_index(
    field_name="embedding",
    index_type="HNSW",
    metric_type="COSINE",
    params={"M": 16, "efConstruction": 200},
)
client.create_index(name, index_params)
client.load_collection(name)
```

Router replicas pick up the new index on their next search, without a restart.

### Upgrade or roll back with cosine vector stores

Releases that create `IP` indexes search every collection with inner product, so
they cannot search a `COSINE` collection. Milvus rejects the search with
`metric type not match`. Both versions can search `IP` collections.

To upgrade without failed searches:

1. Upgrade every Router replica. Existing `IP` collections stay searchable
   throughout.
2. Until the last old replica is gone, do not create vector stores or rebuild
   indexes with cosine.
3. Rebuild existing indexes with cosine if you need to.

To roll back:

1. Stop creating vector stores, and keep the upgraded Router running.
2. List the metric of each vector store collection. Replace `vsr_vs_` if you
   configured another `collection_prefix`:

   ```python
   from pymilvus import MilvusClient

   client = MilvusClient(uri="http://localhost:19530")
   for name in client.list_collections():
       if name.startswith("vsr_vs_"):
           for index_name in client.list_indexes(name, field_name="embedding"):
               index = client.describe_index(name, index_name)
               print(name, index["metric_type"])
   ```

3. For each `COSINE` collection, run the rebuild script above with
   `metric_type="IP"`. Its searches fail until the script finishes. The upgraded
   Router then searches it with inner product.
4. Roll back the Router replicas.

If you have already rolled back, run steps 2 and 3 anyway. Searches of `COSINE`
collections fail until then. With `IP` indexes, embeddings that are not unit
length are scored incorrectly again.

### Connection timeout

Check the Service and endpoints, DNS from the Router namespace, NetworkPolicy,
and the configured database:

```bash
kubectl get service,endpoints -n milvus
kubectl get networkpolicy -A
```

### Search quality is poor

Verify that training and inference use the same embedding model and dimension.
Then tune the response-cache similarity threshold and Milvus search/index
parameters against representative traffic. Do not copy thresholds from another
embedding model without evaluation.

## References

- [Milvus documentation](https://milvus.io/docs)
- [Response Cache plugin](../tutorials/plugin/response-cache)
- [Data and Storage](storage-overview)
