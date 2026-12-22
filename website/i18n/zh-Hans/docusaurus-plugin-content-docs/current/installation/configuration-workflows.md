---
is_mtpe: false
title: 配置工作流
description: 了解如何用 CLI、Dashboard、Helm、Operator 和 DSL 编写并应用同一份符合规范的 Router 配置。
translation:
  source_commit: "d1212e0dd936878c2a490c7b737f16891b63d70f"
  source_file: "docs/installation/configuration-workflows.md"
  outdated: false
---

# 配置工作流 {#configuration-workflows}

所有受支持的工作流都使用同一种标准配置格式。每个部署应指定一个权威配置源。其他界面可用于查看和校验配置，避免多个界面各自写入、互相覆盖。

## CLI 和 YAML {#cli-and-yaml}

如果要把配置纳入版本控制或接入现有的部署流水线，可以使用 YAML。

```bash
vllm-sr config init --output config.yaml
vllm-sr config validate --config config.yaml
vllm-sr serve --config config.yaml
```

- **从模板开始。** `config init` 将内置的最小标准配置模板写入文件。只有指定 `--force` 才会覆盖已有文件。
- **从运行中的 Router 开始。** 如果 Router 已经在运行，先用 `vllm-sr config get` 获取当前配置，以保留与本次修改无关的设置。
- **配置模型和决策。** 在 `providers.models` 中声明物理模型，然后在 `recipes[].decisions` 下每条决策的 `modelRefs` 中引用模型名称。内置配方在发布入口时才分配模型。
- **维护模型信息。** 把各配方共用的模型信息保存在 `providers.models` 的对应条目中。根据所选算法或功能的需要补充上下文长度上限、LoRA 适配器等信息。

本地运行时会将每个服务栈专用的服务地址保存在自身状态中，源文件保持不变。同一服务栈一次只能执行一个 `serve` 或 `stop` 操作。如果操作冲突，请等当前操作完成后重试。

## Dashboard {#dashboard}

如果本地工作区为空，Dashboard 会进入设置模式。绑定模型端点、选择基线策略并预览结果后，激活完整配置。等待中的 `vllm-sr serve` 随即使用这份配置启动 Router。

使用 `vllm-sr serve --recipe <id|link>` 时，Dashboard 会直接打开指定配方的设置页。此时 Router 已经用占位模型运行该配方。你可以在页面上连接模型提供商，为每一档绑定并测试模型，再预览路由结果。激活配置后，Router 会热重载。详见[快速开始（Router 模式）](quickstart.md)。

如果采用配置即代码的方式部署（例如在 Kubernetes 上），可以先将配方配置导出到文件。

```bash
vllm-sr recipe export 'https://recipes.vllm-sr.ai/r/software-engineering?style=closed-models&hardware=mi300x' --output config.yaml
```

导出的配置会把每条决策绑定到所选模型组合中的相应模型。模型从配置中指定的环境变量（如 `ANTHROPIC_API_KEY`）读取凭据，文件中不含密钥。命令会在写入前校验配置，只有指定 `--force` 才会覆盖已有文件。使用 `--output -` 可将配置打印到标准输出。通过 `--style`、`--decision-model` 和 `--platform`（`cpu`、`rocm` 或 `cuda`）可以覆盖链接中的选项。使用 `vllm-sr serve --config config.yaml` 启动服务，在 Kubernetes 上则运行 `vllm-sr serve --target kubernetes --config config.yaml`。

激活后，打开 **Models → Backend models** 连接实际提供对话服务的后端。**Routing → Recipes** 包含三个选项卡。

- **Public models** 用于发布和管理公开模型入口。
- **Recipes** 用于管理各入口选用的策略，也列出随 vLLM-SR 安装的路由配方。点击配方的 **Set up this recipe** 即可查看启动该配方设置流程的 `vllm-sr serve --recipe` 命令。
- **Probes** 用于检查配方场景，既可以验证生成结果，也可以只验证路由。

**Models → Decision models** 另有 **Deploy**、**Playground** 和 **Monitoring** 三个选项卡，分别用于部署判断模型、测试指定类型的问题和查看运行时数据。

请分别验证模型提供商的生成能力和路由结果。即使探针选中了预期路由，对应的后端也可能无法生成内容。

**Routing → Config editor** 用于编辑路由规则。替换路由配置时，编辑器会保留监听器、模型提供商、全局设置和当前设置进度。涉及多个配方的生命周期操作应通过 **Routing → Recipes** 或管理 API 完成，以免编辑一个配方时意外丢弃其他配方。

在 Dashboard 中保存完整配置时，如果提交的配置含有未知字段，Dashboard 会指出该字段的路径，并保留原有配置。

## Helm {#helm}

直接使用 Helm 部署时，`configOverride` 必须包含完整的标准配置。Chart 会用它整体替换示例配置，然后按 Kubernetes 集成要求改写指定字段。示例中的模型和决策不会混入你的策略。请先将配置写入 `config.yaml` 并校验，再把文件内容放到 Helm values 文件的 `configOverride` 下。

```yaml title="values.yaml"
configOverride:
  version: v0.5
  listeners:
    - name: http-8899
      address: 0.0.0.0
      port: 8899
      timeout: 300s
  providers:
    defaults:
      model: local/general
    models:
      - name: local/general
        provider_model_id: my-served-model
        capabilities: [chat]
        backend_refs:
          - name: primary
            endpoint: model-server.default.svc.cluster.local:8000
            protocol: http
            provider: vllm
            weight: 100
  recipes:
    - name: default
      strategy: priority
      decisions:
        - name: default-route
          description: Route requests to the configured model.
          priority: 1
          rules:
            operator: AND
            conditions: []
          modelRefs:
            - model: local/general
              use_reasoning: false
  global:
    services:
      response_api:
        enabled: false
        store_backend: memory
```

```bash
vllm-sr config validate --config config.yaml

helm upgrade --install semantic-router \
  oci://ghcr.io/vllm-project/charts/semantic-router \
  -f values.yaml
```

安装时，Helm 使用 values 文件初始化 Router 的 ConfigMap。

- **保留在线修改。** 常规 Helm 升级会保留安装后通过 Dashboard 或 Router API 保存的配置变更。
- **应用新版 `configOverride`。** 在本次升级时更改 `configMap.applyValuesRevision` 的值。后续升级沿用相同的修订值，即可保留此后的在线修改。
- **滚动更新。** 保存 ConfigMap 后，Router 要等到 Deployment 完成滚动更新才会应用修改。Dashboard 通过 Kubernetes API 读取已保存的 ConfigMap，几秒内就能在配置页和模型健康状态中反映这些修改，无需重启。

`vllm-sr serve --target kubernetes --config config.yaml` 将所选配置作为一个整体传入，避免混入 Chart 的示例路由。该命令会拒绝空配置或仅含初始设置的配置，也不会注入本地 Docker 服务地址或知识库路径。请先运行 `vllm-sr config validate`，以便在部署前发现配置结构或引用错误。

在 Kubernetes 上，除非已显式指定镜像，`--platform rocm` 和 `--platform cuda` 会分别选择 ROCm 和 CUDA 版 Router 镜像。系统根据标准配置中的设备序号申请 `amd.com/gpu` 或 `nvidia.com/gpu` 资源。共用同一设备的副本只需一块 GPU，每个不同的设备序号各需一块 GPU。

Pod 会调度到设备插件能提供所需 GPU 的节点上。节点选择器、容忍度、其他资源以及设备插件本身都通过 Helm values 或 Operator 配置。

Chart 为 Dashboard 单独创建 Deployment 和 Service，默认禁用该 Deployment。Router 的 Service 只提供 gRPC 和 HTTP API 端口。启用 Dashboard 后，集群内才会开放端口 8700。

```bash
helm upgrade --install semantic-router \
  oci://ghcr.io/vllm-project/charts/semantic-router \
  -f values.yaml --set dashboard.enabled=true

kubectl --namespace vllm-semantic-router-system port-forward \
  svc/semantic-router-dashboard 8700:8700
```

## Operator {#operator}

Operator 根据两类 Kubernetes 原生输入生成标准配置。

- `spec.vllmEndpoints` 用于发现模型服务并创建与模型提供商的绑定。
- `spec.config.recipes`、`spec.config.entrypoints`、`spec.config.plugins` 和 `spec.config.models` 分别接收标准格式的配方、入口、默认插件和模型信息。

- **模型目录。** 通过 `spec.config.model_deployments`、`model_bindings` 和 `decision_model` 配置模型目录。详见[模型部署与决策模型](../api/semantic-router-crd#model-deployments-and-the-decision-model)。
- **类型化适配器。** 其他 `spec.config` 字段（例如响应缓存、推理强度、API 和可观测性设置）是 Operator 提供的类型化适配器。Operator 会将它们转换为标准配置中的 `providers` 和 `global` 部分。
- **不支持的字段。** Operator 会拒绝 `spec.config.routing` 及已移除功能的字段，例如 `classifier` 和 `prompt_guard`。

```yaml
spec:
  vllmEndpoints:
    - name: local-backend
      model: local/model
      backend:
        type: service
        service:
          name: model-server
          port: 8000
  config:
    recipes:
      - name: default
        strategy: priority
```

请勿将任意 `providers` 或 `global` 键直接复制到 `spec.config` 下。这些键不属于 CRD 字段。详见 [Kubernetes Operator](k8s/operator) 和 [SemanticRouter CRD 参考](../api/semantic-router-crd)。

## 路由 DSL {#routing-dsl}

使用 DSL 可以编写模型信息、信号、投影、决策、算法、插件、入口和配方。模型提供商、监听器、凭据和全局服务仍由 YAML 配置。

如果希望简明地表达路由策略，方便审阅，可以使用 DSL。部署时请使用完整的标准 YAML 配置。

## 避免多方同时维护配置 {#avoid-split-ownership}

- 不要把生成的运行时配置当作源文件编辑。
- 在 GitOps 与 Dashboard 交互式操作之间切换时，先明确交接配置管理权，避免双方同时写入同一部署。
- 不要在 DSL、ConfigMap 或提交到版本库的 YAML 中存放密钥。
- 路由评估通过后，还要验证后端能否实际生成内容。
- 将变更应用到正在运行的服务栈前，先预览并校验完整的变更。

管理端点和并发约定见[管理 API 参考](../api/apiserver)。
