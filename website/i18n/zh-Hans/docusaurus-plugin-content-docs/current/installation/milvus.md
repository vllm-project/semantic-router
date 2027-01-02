---
is_mtpe: false
title: Milvus 向量库
sidebar_label: Milvus 向量库
description: 将 Milvus 用作响应缓存和其他 Router 存储功能的持久向量后端。
translation:
  source_commit: "ef4a437acbded2fd2931fd4e5aea1e1522902a4d"
  source_file: "docs/installation/milvus.md"
  outdated: false
---

# Milvus 向量库

Milvus 是一个分布式向量数据库，Semantic Router 可以将其用于持久响应缓存和其他向量支持的功能。当数据集必须超出单个 Router 进程、在重启后保留，或由多个 Router 副本共享时，选择它。

对于小型本地部署，内存缓存更简单。当团队已经在运维其向量搜索扩展时，Valkey 或 Redis 可能更合适。Qdrant 是另一个专用向量存储选项。在选择后端之前，参见[数据与存储](storage-overview)。

## 本页配置的内容

下面的示例将 Milvus 用于 `global.stores.response_cache`。决策仍需要 `response_cache` 插件，请求才会使用该存储。

Milvus 也可以支撑智能体记忆或通用向量存储，但这些功能有单独的 schema 和保留要求。当它们的数据生命周期不同时，使用不同的 collection。

## 前置条件

- Kubernetes 集群和 Helm，或现有可到达的 Milvus 部署
- 适合你持久性目标的持久存储
- 每个 Router 副本到 Milvus gRPC（默认 19530）的私有网络访问
- 与 Router 所选嵌入模型匹配的嵌入维度

## 用 Helm 部署 Milvus

Milvus 项目维护 Helm chart。以下启动适合开发和评估的独立部署：

```bash
helm repo add milvus https://zilliztech.github.io/milvus-helm/
helm repo update

helm upgrade --install milvus milvus/milvus \
  --namespace milvus \
  --create-namespace \
  --set cluster.enabled=false
```

等待工作负载就绪并检查其 Service：

```bash
kubectl get pods,service -n milvus
kubectl wait --for=condition=Ready pod \
  -l app.kubernetes.io/instance=milvus \
  -n milvus --timeout=10m
```

对于生产，使用你的 Milvus 发行版所记录的拓扑、对象存储、元数据存储、持久化、备份和升级流程。固定 chart 版本并复核其 values，而不是复制开发默认值。

## 配置响应缓存

使用 `response_cache` 键。仍写 `semantic_cache` 的配置无法加载；`vllm-sr config migrate` 会将其改名。store 只提供后端，[`response_cache` 插件](../tutorials/plugin/response-cache)负责开启缓存并设置召回的 `min_similarity`。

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

将 `dimension` 设置为缓存嵌入出的向量大小：用 `embeddings.default` 指定的 Vela Embedding 时是 768；库指定了别的部署时，就是它的 `embedding.dimension`。不匹配会导致插入或搜索失败。

在可能读取或填充缓存的决策上启用路由插件：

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

在发布前运行配置校验：

```bash
vllm-sr config validate --config config.yaml
```

## 网络和传输安全

当前响应缓存连接器使用 `connection.host` 和 `connection.port` 打开未认证的明文 gRPC 连接。它不会应用 Milvus 用户名/密码或 TLS 设置，因此不要添加这些字段并期望响应缓存客户端强制执行它们。

将此连接保留在私有网络上。在 Kubernetes 中，使用 NetworkPolicy 仅允许 Router 工作负载到达 Milvus Service，并拒绝无关命名空间。不要公开暴露该 Service。如果你的环境要求经过认证或端到端 TLS 的数据库连接，使用当前 Router 集成支持该要求的后端，或在 Milvus 前面放置经过审核的集群内传输代理，并在生产发布前测试完整路径。

## 验证行为

部署之后：

1. 确认 Router 变为就绪，并记录成功的 Milvus 连接；
2. 通过带有 `response_cache` 插件的决策发送请求；
3. 重复等价请求，并检查缓存指标或路由元数据；
4. 确认预期 collection 存在，并且其向量维度正确；以及
5. 从每个 Router 副本演练同一路径。

不要将固定的延迟预期作为健康检查。查找时间取决于网络距离、索引大小、索引参数、一致性级别、存储和硬件。用你的数据集和部署来测量。

## 从其他缓存迁移

响应缓存条目是派生数据，因此最安全的迁移通常是启动一个新的空 Milvus collection 并让它预热：

1. 部署并保护 Milvus；
2. 添加 Milvus 配置，但不移除旧部署的回滚路径；
3. 校验并向一小部分流量发布；
4. 监控连接错误、缓存命中率、内存和请求延迟；
5. 扩大发布范围；以及
6. 在回滚窗口过期后退役先前的缓存。

如果 collection 包含持久记忆或已上传文档，而不是可重建的缓存条目，请遵循该功能专用的数据迁移和备份流程。不要将这些 collection 视为可丢弃。

## 备份和保留

根据所存储的数据定义保留，而不是仅根据 Milvus。响应缓存可能包含从请求派生的嵌入、元数据或响应。限制访问，设置 TTL，并记录删除行为。

对持久 collection 使用 Milvus 项目支持的备份工具，并在隔离环境中测试恢复。将 Milvus 版本、collection schema、嵌入模型和维度与备份一起记录。

## 跨副本更新 Router 记忆

每次调用 `MilvusStore.Update` 时，Router 都会解析一次配置的 collection 名称或别名。即使更新期间别名指向了其他 collection，本次读写仍在同一个物理 collection 上完成。下一次更新会使用新的绑定。

Router 会在同一个 Milvus 数据库中为每个物理 collection 创建或加载独立的 `sr_memory_updates_<collection ID>`，用于存放写入声明（claim）。每个写入方都需要查看记忆 collection 元数据的权限，以及创建和加载声明 collection、建立索引、插入、查询和删除声明的权限。启用并发更新前，请先升级共享该记忆 collection 的所有写入方。

每次更新会先为记忆 ID 登记一条唯一的写入声明，再读取记忆。如果已有其他声明，调用方会收到 `memory.ErrMemoryUpdateConflict`，可以在退避等待后重试原始修改。声明只协调 `Update` 调用。直接写入 Milvus 或从其他副本删除记忆仍可能与更新冲突。

Router 只发送一次合并后的整行数据。如果写入超时或回复丢失，写入仍可能完成，因此 Router 会保留声明。封装 Milvus SDK 的自定义 Go 客户端需要实现 `memory.MilvusUpdateWriter`，确保每次更新最多发起一次写入。

对于配置为会话一致性的 collection，Router 记忆使用强一致性读取，确保写入方能读到自己的修改。其他 collection 的默认一致性设置保持不变。

写入方暂停后可能恢复执行，因此声明不会自动过期。写入方崩溃、写入结果不明或清理失败，都可能留下阻塞该记忆 ID 后续更新的声明。如果冲突持续，请暂停向该 collection 写入的所有客户端，确认在途写入已经结束。使用强一致性读取受影响的记忆，按 `claim_id` 从声明 collection 中删除遗留的声明，再恢复写入。

## 故障排查

### `milvus configuration is required`

`backend_type: milvus` 需要嵌套的 `global.stores.response_cache.milvus` 块。检查缩进并校验完整配置。

### Collection 不存在

对于开发，设置 `development.auto_create_collection: true`。在受控生产环境中，预先创建 collection 并禁用自动创建。确保 schema 和向量维度与 Router 配置匹配。

### 现有 collection 的向量维度不匹配

启动时，响应缓存和 Router Memory 会检查现有 collection 的向量字段维度是否与实际使用的嵌入维度一致。不一致时，错误会指出 collection 名称、当前维度和预期维度。请为新维度使用新的 collection，或迁移现有数据并重新生成嵌入。此检查不会修改 collection。

### 用余弦重建向量存储的索引

通用向量存储按余弦相似度为匹配结果评分。早期版本创建的 collection 使用内积（`IP`）索引。Router 会继续用内积搜索这些 collection，并记录一条包含 collection 名称的警告。如果嵌入向量不是单位长度，其分数就与配置的相似度阈值不匹配，结果排序也可能出错。

重建索引即可解决此问题，无需重新生成嵌入或重新插入数据。从 `release_collection` 到 `load_collection` 完成期间，对该 collection 的搜索会失败，因此请在维护窗口内执行：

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

Router 副本会在下一次搜索时使用新索引，无需重启。

### 使用余弦向量存储时的升级和回滚

创建 `IP` 索引的旧版本会用内积搜索所有 collection，因此无法搜索 `COSINE` collection，Milvus 会以 `metric type not match` 拒绝搜索。新旧版本都可以搜索 `IP` collection。

要在升级期间避免搜索失败：

1. 升级所有 Router 副本。现有的 `IP` collection 在整个过程中都可以搜索。
2. 在最后一个旧副本下线之前，不要创建向量存储，也不要用余弦重建索引。
3. 如有需要，再用余弦重建现有索引。

要回滚：

1. 停止创建向量存储，并让升级后的 Router 继续运行。
2. 列出每个向量存储 collection 的度量。如果配置了其他 `collection_prefix`，请替换 `vsr_vs_`：

   ```python
   from pymilvus import MilvusClient

   client = MilvusClient(uri="http://localhost:19530")
   for name in client.list_collections():
       if name.startswith("vsr_vs_"):
           for index_name in client.list_indexes(name, field_name="embedding"):
               index = client.describe_index(name, index_name)
               print(name, index["metric_type"])
   ```

3. 对每个 `COSINE` collection，将上面重建脚本中的参数改为 `metric_type="IP"` 后运行。脚本完成之前，对该 collection 的搜索会失败；完成后，升级后的 Router 会用内积搜索它。
4. 回滚 Router 副本。

如果已经回滚，仍需执行第 2 步和第 3 步，在此之前对 `COSINE` collection 的搜索会失败。使用 `IP` 索引时，非单位长度的嵌入向量会再次出现评分错误。

### 连接超时

检查 Service 和端点、Router 命名空间的 DNS、NetworkPolicy，以及配置的数据库：

```bash
kubectl get service,endpoints -n milvus
kubectl get networkpolicy -A
```

### 搜索质量差

确认训练和推理使用相同的嵌入模型和维度。然后对照有代表性的流量调整响应缓存相似度阈值和 Milvus 搜索/索引参数。不要在未经评估的情况下从另一个嵌入模型复制阈值。

## 参考

- [Milvus 文档](https://milvus.io/docs)
- [Response Cache 插件](../tutorials/plugin/response-cache)
- [数据与存储](storage-overview)
