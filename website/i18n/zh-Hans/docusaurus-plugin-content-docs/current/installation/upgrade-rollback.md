---
title: 升级与回滚
description: 在生产环境中升级、固定和回滚 vLLM Semantic Router 的每个发行组件。
is_mtpe: false
sidebar_position: 10
translation:
  source_commit: "bc5c6bfb747ffe9c5f35d98b203427dada8c4c56"
  source_file: "docs/installation/upgrade-rollback.md"
  outdated: false
---

# 升级与回滚

本运行手册介绍如何在生产环境中升级、固定和回滚 vLLM Semantic Router 的每个发行表面。

---

## 发行通道

| 通道 | 标签模式 | 更新时机 | 用途 |
|---------|-------------|------------|----------|
| **Versioned** | `v0.4.0` / `0.4.0` | 仅带标签的发行 | 生产发行标识符；在需要不可变时验证并固定 digest |
| **Nightly** | `nightly-YYYYMMDD` | 带日期戳的构建 | 预发行测试 |
| **Latest** | `latest` | 合并到 `main`（连续合并时取最新一次）+ 发行 | 仅用于开发 |

:::tip 建议
在生产中使用 **versioned** 发行，然后记录已解析的产物 digest。标签是可读的发行标识符；只有经过验证的 digest 才是不可变引用。已发布的发行见 [GitHub Releases 页面](https://github.com/vllm-project/semantic-router/releases)。
:::

---

## 前置条件

- 使用 `--reset-then-reuse-values` 时需要 `helm` ≥ 3.14
- 已为你的目标集群配置 `kubectl`
- `pip` ≥ 22（用于 Python CLI）
- `docker` 或 `podman`（用于直接镜像操作）

---

## 1. 检查当前版本

### Helm release

```bash
helm list -n vllm-semantic-router-system
helm history semantic-router -n vllm-semantic-router-system
```

`CHART` 列显示 chart 版本（例如 `semantic-router-0.2.0`），`APP VERSION` 显示该 chart 部署的镜像标签。

### 正在运行的容器镜像

```bash
# 获取 extproc deployment 当前使用的镜像标签
kubectl get deployment -n vllm-semantic-router-system \
  -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.spec.template.spec.containers[0].image}{"\n"}{end}'
```

### Python CLI

```bash
vllm-sr --version
pip show vllm-sr
```

---

## 2. 升级

### 2a. Helm chart 升级

始终升级到特定版本。在生产中永远不要依赖 `latest`。

```bash
# 先拉取 chart 元数据（可选，但有助于验证它存在）
helm show chart oci://ghcr.io/vllm-project/charts/semantic-router --version 0.4.0

# 升级到特定版本
# --reset-then-reuse-values（Helm ≥ 3.14）先重置为新 chart 的默认值，
# 然后在其上重新应用你先前的覆盖。复核结果清单，因为重命名
# 或不兼容的 values 仍需要迁移。
helm upgrade semantic-router \
  oci://ghcr.io/vllm-project/charts/semantic-router \
  --version 0.4.0 \
  --namespace vllm-semantic-router-system \
  --reset-then-reuse-values \
  --wait \
  --timeout 10m
```

在源码检出中，`make helm-upgrade-version CHART_VERSION=0.4.0` 会以配置的集群上下文使用同一个带版本的 chart。

:::caution 每次 chart 升级前都要复核 values

- `--reuse-values` 会跳过新的 chart 默认值，并可能在发行添加必需 values 时失败。
- `--reset-then-reuse-values`（Helm ≥ 3.14）从新默认值开始，但不能迁移已重命名、已删除或不兼容的 values。
- 如果你使用 Helm < 3.14，请用 `-f your-values.yaml` 显式提供经过复核的 values 文件。

无论哪种方式，都要先阅读发行说明，并在应用之前渲染或 diff 拟议清单。
:::

:::warning chart 默认运行 standalone 模式
从第一个包含 standalone 模式（[#4623](https://github.com/vllm-project/semantic-router/issues/4623)）的发行版起，chart 默认设置 `gateway.mode: standalone`：Router 在自己的 listener 上提供 OpenAI 兼容 API，不再在 50051 端口提供 ext_proc。

- **通过 ext_proc 调用的网关。**如果 Envoy Gateway、Agent Router、Istio、KServe、llm-d 或其他网关通过 ext_proc 调用 Router，请在升级时加上 `--set gateway.mode=extproc`（或在 values 文件中写 `gateway: {mode: extproc}`）。
- **旧的默认 listener。**如果在线配置仍带有旧的默认 listener `grpc-50051` 和 `http-8080`，standalone 模式下的升级会在渲染阶段失败，不会改动任何资源。
- **回滚。**`helm rollback` 会恢复上一个发行版及其模式。
:::

升级后验证：

```bash
helm status semantic-router -n vllm-semantic-router-system
kubectl rollout status deployment/semantic-router -n vllm-semantic-router-system
```

### 2b. Docker 镜像升级（非 Helm 部署）

在 [GitHub Releases 页面](https://github.com/vllm-project/semantic-router/releases)查找最新版本，然后：

```bash
# 按版本标签拉取（如果使用 podman，将 docker 替换为 podman）
docker pull ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0

# 读取多架构索引 digest，而不是平台特定清单。
DIGEST=$(docker buildx imagetools inspect \
  ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 \
  --format '{{.Manifest.Digest}}')
echo "Use digest: ${DIGEST}"
```

在源码检出中，`make docker-pull-release DOCKER_TAG=v0.4.0` 会拉取整套生产发行镜像。

对于 Kubernetes 清单，固定到 digest，而不是标签：

```yaml
image: ghcr.io/vllm-project/semantic-router/vllm-sr@sha256:<digest>
```

完整发行的已发布版本化镜像：

| 镜像 | 典型所有者 |
|-------|---------------|
| `ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0` | 供 `vllm-sr serve`、Helm 和 Operator 使用的 Router 镜像（CPU） |
| `ghcr.io/vllm-project/semantic-router/vllm-sr-cuda:v0.4.0` | 面向 NVIDIA GPU 的 Router 镜像 |
| `ghcr.io/vllm-project/semantic-router/vllm-sr-rocm:v0.4.0` | 面向 AMD GPU 的 Router 镜像 |
| `ghcr.io/vllm-project/semantic-router/dashboard:v0.4.0` | 控制面板后端/前端镜像 |
| `ghcr.io/vllm-project/semantic-router/operator:v0.4.0` | Kubernetes operator 镜像 |
| `ghcr.io/vllm-project/semantic-router/operator-bundle:v0.4.0` | Operator bundle 镜像 |

镜像仓库不一定发布相同的发行通道。在将平台特定镜像添加到生产清单之前，先在 GHCR 中验证精确的标签或 digest。

v0.4.0 及更早的发行版还发布了 Kubernetes 专用的 Router 镜像 `extproc` 和 `extproc-rocm`。从第一个包含 standalone 模式的发行版起，一个镜像家族服务所有启动方式；该发行版还会以相同的 digest 将 `vllm-sr` 发布为 `extproc`、将 `vllm-sr-rocm` 发布为 `extproc-rocm`，使已固定的清单在你迁移到 `vllm-sr` 之前继续可用。

### 2c. Python CLI 升级

```bash
pip install --upgrade vllm-sr==0.4.0
vllm-sr --version    # 验证
```

升级到最新稳定发行：

```bash
pip install --upgrade vllm-sr
```

#### Fleet Simulator 已移除

Fleet Simulator（`vllm-sr-sim`）不再是 Semantic Router 的一部分：发行版既不发布它的包，也不发布它的镜像，CLI 也从不启动它。已安装的副本照常可用。如果早先的 `vllm-sr serve` 自动启动过它的 sidecar，请一次性移除该容器（如果当时使用的是 podman，请替换为 `podman`）：

```bash
docker container inspect vllm-sr-sim-container \
  --format '{{.Name}}\t{{.Config.Image}}\t{{.State.Status}}'
docker stop vllm-sr-sim-container
docker rm vllm-sr-sim-container
```

#### 内置配方现在是路由配方 {#built-in-recipes}

早先的版本内置了五个 MoM V1 模型（`vllm-sr/mom-v1-blend`、`-lite`、`-flash`、`-ultra` 和 `-vault`），以及 `config/recipes/` 下的独立配方（accuracy、agent、amd-ai-pc、balance、feedback、knowledge、multi-objective、privacy、standalone-greetings 和 vela-amd）。本版本用路由配方取代了两者：每个场景一个智能体原生配方，它的模型以等级表示，由推荐风格填充。[recipes.vllm-sr.ai](https://recipes.vllm-sr.ai) 列出了它们的模型、风格和支持的 harness。

以前的版本接受、本版本拒绝的用法如下，每一项都会给出替代方案：

- 用 `catalog:` 指名 MoM V1 模型的配置，以及请求 MoM V1 模型的请求；
- `vllm-sr recipe builtin export mom-v1`，以及使用 MoM V1 名字的 `vllm-sr serve --recipe` 或 `vllm-sr recipe export`；
- `vllm-sr recipe builtin init`，它曾把一个 bundle 的决策绑定到你的模型。现在请用 `vllm-sr serve --recipe <id>` 启动配方并在 Dashboard 中设置它的模型，或者用 `vllm-sr recipe export <id>` 写出配置，以配置即代码的方式管理。

请按要服务的工作选择路由配方。旧模型的目标（均衡、快速、低成本、精确、私有）与它们并非一一对应：

| 路由配方 | 模型名 | 适用于 |
| --- | --- | --- |
| [Software Engineering](https://recipes.vllm-sr.ai/r/software-engineering) | `vllm-sr/software-engineering` | 编程智能体和开发者对话：强模型做规划和评审，通用模型负责实现，简单问题保持低成本。 |
| [Research](https://recipes.vllm-sr.ai/r/research) | `vllm-sr/research` | 论文、实验和机器学习工程：强模型设计实验、评判结果，通用模型编写代码。 |
| [Business](https://recipes.vllm-sr.ai/r/business) | `vllm-sr/business` | 财务、法务、人事和行政，成本优先：结账、合同和政策充分推理，信函保持低成本。 |
| [Hardware Engineering](https://recipes.vllm-sr.ai/r/hardware-engineering) | `vllm-sr/hardware-engineering` | 芯片设计与验证：规划和设计评审用强模型，RTL 修改和日志排查保持低成本。 |
| [IT](https://recipes.vllm-sr.ai/r/information-technology) | `vllm-sr/information-technology` | 基础设施和服务台：上线和根因分析用强模型，脚本和工单保持低成本。 |
| [Operations](https://recipes.vllm-sr.ai/r/operations) | `vllm-sr/operations` | 制造和供应链：计划和表格模型用强模型，请求和报告保持低成本。 |
| [Sales & Marketing](https://recipes.vllm-sr.ai/r/sales-marketing) | `vllm-sr/sales-marketing` | 提案、营销活动、文案和客户邮件，成本优先：草稿保持低成本，被否定的草稿升级。 |
| [Solutions & Field](https://recipes.vllm-sr.ai/r/solutions) | `vllm-sr/solutions` | 解决方案架构师和现场工程师：参考设计用强模型，客户答复和部署步骤保持低成本。 |
| [Private Assistant](https://recipes.vllm-sr.ai/r/private-assistant) | `vllm-sr/private-assistant` | 个人 AI 和本地部署团队：日常和私密工作留在本地等级，只有困难或失败的工作才升到 strong 等级，可以是本地模型，也可以是云端模型。 |

以前的配方仍可在 [v0.5.0 标签](https://github.com/vllm-project/semantic-router/tree/v0.5.0/config/recipes)中查看。要继续原样使用其中某个，请固定 `vllm-sr==0.5.0`。独立配方的 `config.yaml` 指名的是它自己的模型，而不是目录中的虚拟模型；用本版本运行之前，请先用 `vllm-sr config validate` 校验它。

---

## 3. 回滚

### 3a. Helm 回滚（最快路径）

Helm 为每个 revision 存储发行 values 和清单。回滚会创建一次新的发布；节点可能仍需要拉取较旧的镜像，因此在将其视为完成之前，等待工作负载就绪。

```bash
# 查看历史
helm history semantic-router -n vllm-semantic-router-system

# 回滚到上一个 revision
helm rollback semantic-router -n vllm-semantic-router-system --wait

# 回滚到特定 revision 编号（例如 revision 3）
helm rollback semantic-router 3 -n vllm-semantic-router-system --wait

# 验证
helm status semantic-router -n vllm-semantic-router-system
kubectl rollout status deployment/semantic-router -n vllm-semantic-router-system
```

如果 Helm 历史不可用，仅用为该发行保存并测试过的 values 安装较旧的 chart：

```bash
helm upgrade semantic-router \
  oci://ghcr.io/vllm-project/charts/semantic-router \
  --version 0.2.0 \
  --namespace vllm-semantic-router-system \
  -f values-0.2.0.yaml \
  --wait
```

### 3b. Docker / Kubernetes 清单回滚

如果直接管理 Kubernetes 清单（不使用 Helm），使用内置发布历史将 Deployment 回滚到上一个 revision：

```bash
# 查看发布历史
kubectl rollout history deployment/semantic-router -n vllm-semantic-router-system

# 撤销上一次发布
kubectl rollout undo deployment/semantic-router -n vllm-semantic-router-system

# 撤销到特定 revision
kubectl rollout undo deployment/semantic-router \
  --to-revision=3 -n vllm-semantic-router-system

# 验证
kubectl rollout status deployment/semantic-router -n vllm-semantic-router-system
```

如果使用固定的镜像 digest，将清单更新为先前的镜像 digest 并 `kubectl apply`。

### 3c. Python CLI 回滚

```bash
pip install vllm-sr==0.2.0
vllm-sr --version
```

---

## 4. 版本固定参考

### Helm values 文件

创建一个显式固定镜像标签的 `values-production.yaml`：

```yaml
image:
  tag: "v0.4.0"   # 可读的发行标签；在需要不可变时使用 digest
  pullPolicy: IfNotPresent
```

然后用以下方式部署：

```bash
helm upgrade semantic-router \
  oci://ghcr.io/vllm-project/charts/semantic-router \
  --version 0.4.0 \
  -f values-production.yaml \
  --namespace vllm-semantic-router-system
```

---

## 5. Nightly 构建

Nightly 镜像使用 `nightly-YYYYMMDD`，nightly chart 版本使用 `0.0.0-nightly.YYYYMMDD`：

- **每日验证。**每天 02:00 UTC，`main` 的最新提交会用完整的 CPU 测试套件验证；通过后，以当天的日期发布。没有新提交或提交验证失败的日子不会发布新日期。
- **已发布的日期永不改变。**同一日期的再次验证不会发布任何内容，其提交会出现在之后的日期下，因此你固定的镜像和 chart 始终是你测试过的那些。
- **仅用于预发行。**Nightly 只用于预发行测试，较旧的日期可能不再保留。

在固定之前先发现可用日期：

```bash
# 需要 oras CLI。检查两个仓库，因为镜像和 chart
# 的保留可能不同。
oras repo tags ghcr.io/vllm-project/semantic-router/vllm-sr \
  | grep -E '^nightly-[0-9]{8}$' | sort -V | tail
oras repo tags ghcr.io/vllm-project/charts/semantic-router \
  | grep -E '^0\.0\.0-nightly\.[0-9]{8}$' | sort -V | tail
```

选择两个列表中都存在的日期，然后在部署之前验证精确产物：

```bash
export NIGHTLY_DATE=<available-YYYYMMDD>

docker pull \
  "ghcr.io/vllm-project/semantic-router/vllm-sr:nightly-${NIGHTLY_DATE}"

helm show chart oci://ghcr.io/vllm-project/charts/semantic-router \
  --version "0.0.0-nightly.${NIGHTLY_DATE}"

helm install semantic-router \
  oci://ghcr.io/vllm-project/charts/semantic-router \
  --version "0.0.0-nightly.${NIGHTLY_DATE}" \
  --namespace vllm-semantic-router-system --create-namespace
```

Nightly 构建不会自动晋升为带版本的发行。将它们用于预发行验证，而不是作为未固定的生产通道。

---

## 6. 故障排查

### Helm：`Error: chart not found`

```bash
# 列出 OCI 注册表中的可用版本（需要 oras CLI）
oras repo tags ghcr.io/vllm-project/charts/semantic-router

# 在安装之前验证特定版本存在
helm show chart oci://ghcr.io/vllm-project/charts/semantic-router --version 0.4.0
```

### Helm：失败升级后 release 处于损坏状态

```bash
helm rollback semantic-router -n vllm-semantic-router-system --wait
# 如果回滚也因不良状态失败，强制重新安装：
helm uninstall semantic-router -n vllm-semantic-router-system
helm install semantic-router \
  oci://ghcr.io/vllm-project/charts/semantic-router \
  --version <last-known-good> \
  -f your-values.yaml \
  --namespace vllm-semantic-router-system --create-namespace
```

### Kubernetes：升级后出现 `ImagePullBackOff`

镜像标签可能尚不存在（发行仍在发布），或缺少 pull secret。检查：

```bash
kubectl describe pod -n vllm-semantic-router-system <pod-name>
# 查找 "ErrImagePull" 以及失败的精确标签
```

如果标签确实不存在，在发行完成期间回滚：

```bash
helm rollback semantic-router -n vllm-semantic-router-system
```
