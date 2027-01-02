---
is_mtpe: false
title: Gateway 模式
description: 选择客户端流量从哪里进入 Router：standalone 直接服务，或放在基于 Envoy 的网关之后；适用于 docker 和 kubernetes 两种目标。
translation:
  source_commit: "9156d5bc1ed9edff626b95a2b8260a77cb1712c5"
  source_file: "docs/installation/gateway-modes.md"
  outdated: false
---

# Gateway 模式

**gateway 模式**决定客户端流量从哪里进入，**目标**决定整套服务在哪里运行。它们与 `--engine` 是不同的选择：`--engine` 提供原生判断请求，不启用 Chat 路由；省略时启动 Router 模式。共用的前端与模型运行时见[组件架构](../overview/component-architecture)。

| 模式 | 客户端流量进入 | 适用场景 |
| --- | --- | --- |
| `standalone`（默认） | Router 本身，它在配置的 `listeners` 上提供 OpenAI 兼容接口 | 单机、开发、边缘、大多数自托管 |
| `extproc` | Router 前面的基于 Envoy 的网关，Router 提供 ext_proc | 需要限流、mTLS、高级路由匹配等 Envoy 能力，或接入你已有的网关 |

| 目标 | `standalone` | `extproc` |
| --- | --- | --- |
| `docker`（默认） | Router 容器服务 listener，没有 Envoy 容器 | CLI 启动的 Envoy 容器位于 Router 之前，与以前的版本一致 |
| `kubernetes` | Router Pod 服务 listener，由 Service 暴露 | Router 为你的 Envoy Gateway、Envoy AI Gateway、Istio 或 KServe 提供 ext_proc |

```bash
vllm-sr serve                                      # standalone，docker
vllm-sr serve --gateway extproc                    # Envoy 在前，docker
vllm-sr serve --target kubernetes --config config.yaml
```

除非你需要上面列出的 Envoy 功能，否则先用 `standalone`。在 docker 目标上，切换模式就是用当前生效的配置重启：运行 `vllm-sr serve --gateway extproc`，再运行普通的 `vllm-sr serve` 即可切回。standalone 模式下没有 Envoy 容器，所以 `vllm-sr logs envoy` 和 `x-envoy-*` 响应头只属于 `extproc`。

两种模式运行同一个路由核心，因此同一个请求在两种模式下得到相同的决策、相同的上游请求和相同的响应变换。
[设计文档](../proposals/standalone-mode#与-envoy-模式的差异)列出了少数有意为之的差异，例如只有 Envoy 才会添加的
`x-envoy-*` header。

项目提供的 Envoy 配置使用 `failure_mode_allow: false`。如果 Envoy 无法联系 Router 的 ExtProc 服务或等待处理超时，受影响的请求会失败，包括发往公开入口的请求。部署时请监控 ExtProc 的可用性和延迟。

:::note 升级
以前的版本总是在 Router 前面放 Envoy。现在默认是 standalone；`vllm-sr serve --gateway extproc` 会恢复 Envoy 入口。
参见[发布说明](../release-notes/standalone-mode)。
:::

## standalone 模式下 Router 做什么

- **根路径** — 在 Router 模式下，默认 listener 完成必要的鉴权后，会直接对 `GET /` 和 `HEAD /` 返回 `404 not_found`，不会请求模型后端。显式配置 `apis` 时，listener 仍按原有规则对未提供服务的路径返回 404。列出模型请用 `GET /v1/models`，发起对话请用 `POST /v1/chat/completions`。
- **listener：** `listeners` 中的每一项都以 HTTP/1.1 和基于先验知识的 HTTP/2（明文 `h2c`）提供服务，与 Envoy 的自动编解码行为一致。不再支持 HTTP/1.1 `Upgrade: h2c`（`101 Switching Protocols`），携带 `Upgrade: h2c` 的请求会直接按 HTTP/1.1 处理（需要 HTTP/2 的客户端请使用 prior-knowledge HTTP/2 或基于 TLS ALPN 的 HTTP/2）。`timeout` 限制读取请求的时间（客户端停止发送请求体时返回 408）和空闲连接保持的时间，
  不限制后端仍在流式返回的响应。请求体上限 500 MiB，每个 listener 最多 50,000 个连接，与 Envoy 模板的限制一致。
- **入口鉴权** 在 `entrypoints[].client_auth` 中配置 `type: bearer_api_key` 和 `api_key_envs: [WORKSHOP_KEY]`。客户端通过 `Authorization: Bearer <key>` 发送密钥。省略策略表示公开，缺失或错误的密钥访问受保护入口时返回 401。需要统一保护整个监听端口时，在部署网关上配置访问控制。`POST /v1/systemone/rules` 不指定模型，入口密钥无法保护该接口。若规则评估或规则元数据需要限制访问，请在部署网关上保护该接口和 `GET /v1/systemone/models`。
- **模型白名单：** 设置 `models` 后，该 listener 只接受这些请求模型（见[模型白名单](#model-allow-list)）。
- **TLS：** `tls` 让该 listener 以 TLS 1.2 及以上提供服务，通过 ALPN 协商 HTTP/2 或 HTTP/1.1。相对路径相对于配置
  文件所在目录。证书文件变化时 Router 会重新加载密钥对，因此续期后的证书（轮换的 Kubernetes Secret、cert-manager）
  无需重启即可用于新连接；加载失败时继续使用之前的密钥对。`--gateway extproc` 不提供该能力。

  ```yaml
  listeners:
    - name: https-8443
      address: 0.0.0.0
      port: 8443
      tls:
        cert_file: certs/tls.crt
        key_file: certs/tls.key
  ```

- **边缘的信任边界：** 客户端发送的两类 header 永远不会进入路由或到达后端：
  - 身份 header（`x-authz-*`，以及 `global.services.authz.identity` 指定的名称），除非 listener 信任它们（见[身份 header](#identity-headers)）；
  - 只有可信代理才能设置的代理控制 header：`x-envoy-internal` 以及 Envoy 的重试、超时和追踪控制，例如 `x-envoy-max-retries`、`x-envoy-retry-on` 和 `x-envoy-upstream-rq-timeout-ms`。这份清单就是 Envoy 从外部请求中剥离的那一份。

  Router 之后的基于 Envoy 的组件（例如 sidecar 或模型服务前的网关）会听从 Router 发来的这些控制。剥离它们能让 Router 的可靠性策略始终是唯一的重试和超时权威。
- **探针：** 进程运行时 `GET /health` 就会应答；路由核心可以接收流量后 `GET /ready` 才应答。Prometheus 指标仍在
  Router 的指标端口（9190，`-metrics-port`），监听所有网络接口，除非 `-metrics-bind` 指定了一个地址，例如只允许同一主机抓取时的 `127.0.0.1`。
- **重新加载：** Router 原地重新加载配置。修改 listener 的地址、端口、超时或 `tls` 路径，或者新增、删除 listener，
  都会以 `restart_required` 被拒绝，直到 Router 重启。`apis` 及其模型白名单和身份信任可原地重新加载。
- **关闭：** 收到 SIGTERM 后，`GET /ready` 返回 503，listener 停止接受连接，每个 HTTP/2 连接（包括 h2c）都会收到
  GOAWAY。正在处理的请求有 `global.router.drain_timeout_seconds` 秒（默认 25）完成；见[关闭时的排空](#draining-on-shutdown)。

### 模型白名单 {#model-allow-list}

listener `apis` 中某个 API 的 `models` 列出该 API 接受的全部请求 `model` 值。下例将公开 listener 限制为只接受 `vllm-sr/auto`，内部 listener 仍可访问所有模型。
两个 listener 上的 `vllm-sr/auto` 都要求客户端提供有效的入口密钥。

```yaml
listeners:
  - name: dashboard-internal   # 第一个 listener：Dashboard Playground 使用它
    address: 127.0.0.1
    port: 8898
  - name: public
    address: 0.0.0.0
    port: 8899
    apis:
      chat_completions: {models: [vllm-sr/auto]}
      responses: {models: [vllm-sr/auto]}
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    client_auth: {type: bearer_api_key, api_key_envs: [WORKSHOP_KEY]}
```

- 名称精确匹配（区分大小写，请求值去除首尾空白后比较），不展开别名：请列出客户端可能发送的每个名称。为空或不设置时，
  listener 接受所有模型。
- 模型白名单检查在入口密钥校验之后、任何 signal、缓存或 decision 之前进行，使用的是 Router 为路由解析出的同一个模型。Router
  提供的其他模型（包括原本会直通的 provider 模型）得到 `403`，错误码 `model_not_allowed`，并以客户端协议返回。Router
  在任何 listener 上都不提供的模型得到 `404` `model_not_found`，与 OpenAI SDK 的预期一致。没有模型的请求得到
  `400 model_required`。
- 该 listener 上的 `GET /v1/models` 只列出目录中存在的允许名称。
- decision 在进程内发起的模型调用（Looper 和 request-graph hop）不是客户端请求，不受限制，因此 `vllm-sr/auto`
  仍可到达其 decision 指定的所有 provider 模型。
- 即使开启了 `global.router.skip_processing.enabled`，该 listener 也会忽略 `x-vsr-skip-processing`，因为跳过的请求
  会绕过检查。
- `--gateway extproc` 会以 unsupported 拒绝带 `models` 的 listener：CLI 生成的 Envoy listener 目前还不执行它。

### 身份 header {#identity-headers}

默认情况下，listener 会丢弃客户端发送的身份 header，因为 Router 前面没有任何组件认证过它：任何人都可以冒充任何
用户。standalone 模式下由 Router 自己丢弃；使用 `--gateway extproc` 时，CLI 生成的 Envoy listener 会在任何过滤器或 Router
读取它们之前删除它们。在认证代理之后，或者对自行设置用户的可信应用服务器，可以让 listener 保留这些 header：

```yaml
listeners:
  - name: http-8899
    address: 0.0.0.0
    port: 8899
    identity:
      trust_headers: true
      # 可选：只在来自代理所在网络的连接上保留它们。
      trusted_peers: ["10.0.0.0/8"]
```

- `trust_headers` 保留 `x-authz-*` header（`x-authz-user-id`、`x-authz-user-groups`、`x-authz-team-id`、
  `x-authz-tenant-id`）以及 `global.services.authz.identity` 指定的名称。standalone Router 还会保留
  `global.services.authz.delegated_credential` 的 header，Chat 和 System One 请求都一样；无论如何，`--gateway extproc`
  listener 都会删除客户端发送的副本。
- `trusted_peers`（CIDR）只在连接的对端地址属于其中某个网络时才保留它们；Router 不会为此读取 `X-Forwarded-For`。
  为空时，信任 header 的 listener 信任所有对端。只有 standalone 模式检查对端：`--gateway extproc` 拒绝
  `trusted_peers`，这时请只保留 `trust_headers`，并放在会删除客户端身份 header 的代理之后。
- 每个 listener 只为自己的请求做决定，重新加载会应用修改。在不信任身份的 listener 上，请求是匿名的。
- 两种模式下，身份 header 都不会到达模型提供方：Router 和生成的 Envoy listener 会从每个上游请求中删除它们。

Memory 和 router replay 会记录每个请求的用户。没有信任身份的 listener
时，它们仍会加载，并把每个请求视为匿名请求；Router 会在启动时记录一条点名这些功能的警告。

### 关闭时的排空 {#draining-on-shutdown}

Kubernetes 删除 pod 时，先运行容器的 `preStop` hook（如果有），再向 Router 发送 SIGTERM，并在删除开始
`terminationGracePeriodSeconds` 秒后强制终止它。Router 把这段时间分成三部分：

1. **`preStop`：** Router 仍在服务，负载均衡器和 Service 的 endpoints 在此期间把 pod 移出轮转。
2. **排空：** `GET /ready` 返回 503，listener 关闭，所有协议（HTTP/1.1、基于 TLS 的 HTTP/2 和 h2c）上正在处理的请求有
   `global.router.drain_timeout_seconds` 秒完成：未设置时为 25 秒；设置为 `0` 时不排空，正在处理的请求只剩下面的 5 秒。最后一个请求一结束，排空就结束。
3. **5 秒**，供 Router 自身的资源退役。

请给 pod 至少 preStop + 排空 + 5 秒的宽限期，并留出余量：宽限期用完时，Kubernetes 会强制终止 Router，不管它在做什么。
Helm chart 的默认值（5 秒 preStop sleep、25 秒排空、40 秒宽限期）留有 5 秒余量；在 values 中设置的 `lifecycle` 会替换这个
preStop，设置为 `{}` 则去掉它。旧版 chart 创建的 pod 没有 preStop hook，因此首次升级到本 chart 时，在替换这些 pod 的过程中仍可能拒绝连接；之后的升级则不受影响。没有 preStop 时，25 秒排空刚好用满 Kubernetes 的 30 秒，没有余量。对于运行更久的请求，例如长时间生成或 agent
会话，请同时调大排空时间和宽限期。例如请求最长约 100 秒时：

```yaml
global:
  router:
    drain_timeout_seconds: 120
```

并在 Helm chart 的 values 中设置：

```yaml
# 10 秒 preStop + 120 秒排空 + 5 秒，再留 15 秒余量
terminationGracePeriodSeconds: 150
lifecycle:
  preStop:
    exec:
      command: ["sleep", "10"]
```

- 排空结束时仍有请求在处理，Router 会记录 `standalone_drain_incomplete` 并给出数量（`in_flight`）；这些请求会在
  Router 退出时被中断。所有请求都完成的排空会记录 `standalone_drain_completed` 及其耗时。
- 只有 standalone 模式支持 `drain_timeout_seconds`：在 Envoy 之后，由 Envoy 排空客户端连接，设置了它的配置在
  `--gateway extproc` 下无法加载。
- operator 既不设置宽限期，也不设置 `preStop` hook，因此它的 pod 使用 Kubernetes 的 30 秒，正好适合默认的排空时间；
  它暂时还不能设置 `drain_timeout_seconds`。
- `vllm-sr serve` 用 `docker stop --time 40` 停止 Router 容器，可容纳最长 35 秒的排空。

### 哪些需要 `extproc`

按客户端身份执行访问控制的策略需要身份来源。当没有任何 listener 设置 `identity.trust_headers` 时，Router 会在启动和重新加载
时拒绝这类配置，错误信息会同时指向该选项和 `--gateway extproc`：

- 基于 `authz`（角色绑定）信号的决策；
- 匹配 `user` 或 `group` 的限流规则；
- 解析按用户 API key 的 `global.services.authz.providers`。

有两种方式提供身份来源：

- **Standalone：** 在认证代理之后的 listener 上设置 `identity.trust_headers`。
- **`--gateway extproc`：** 在能认证客户端、并删除客户端所发身份 header 的网关之后运行。CLI 生成的 Envoy listener 不认证任何人，所以它同样需要在认证代理之后设置 `identity.trust_headers`。

否则每个请求都是匿名的，角色绑定会拒绝它要评估的请求。

:::note
令牌桶限流、mTLS、JWT 或 OIDC 以及高级路由匹配已计划在 standalone 模式中支持。在那之前，它们需要 Envoy。
:::

## 目标与平台

`--platform auto` 自动检测部署目标的执行后端。显式选择 `cpu`、`rocm` 或
`cuda` 时，分别使用 `vllm-sr`、`vllm-sr-rocm` 或 `vllm-sr-cuda` 镜像。

- **docker：** `rocm` 透传 ROCm 设备，`cuda` 透传 NVIDIA GPU；使用 `--device-ids` 为默认模型部署选择宿主机 GPU。
- **kubernetes：** 生成的 Helm values 会设置 `gateway.mode`、镜像仓库，以及模型放置所需的 GPU 资源
  （`amd.com/gpu` 或 `nvidia.com/gpu`）。集群需要相应的设备插件。在 YAML 中使用 `rocm:0` 等分配序号；
  宿主机 `--device-ids` 仅用于 Docker。`--target k8s` 是 `--target kubernetes` 的旧名，仅在本版本中继续可用。

不使用 CLI 时，Helm chart 读取同一个值 `gateway.mode`（默认 `standalone`）；Operator 默认以 standalone 模式运行 Router，只有当 `spec.gateway` 指定一个 Gateway 时才选择 extproc。迁移由基于 Envoy 的网关调用的现有发行版，请参阅[升级与回滚](upgrade-rollback)。

### macOS

在 macOS 上 docker 目标只使用 CPU：内置模型在 arm64 镜像中以 CPU 运行，因为 Apple 的虚拟化不向 Docker 的 Linux
虚拟机提供 Metal 或 GPU 计算。在那里使用 `--platform rocm` 或 `--platform cuda` 会以明确的错误信息失败。通过宿主机使用
GPU 的支持见 [#4636](https://github.com/vllm-project/semantic-router/issues/4636)。

- **在 CPU 上运行轻松：** 默认决策模型 vela3-fast（加载后约 7 GB）、307M 的 Vela embedding 模型、Vela Omni Nano，以及
  Decision 2.0 的 Kai-0.6B 和 Eos-0.8B 决策模型。
- **更大的模型：** 在 CPU 上每个参数约需 4 字节，因此 2B 的决策模型约需 8 GB。请把 Docker 虚拟机的内存（Docker
  Desktop：Settings、Resources）调到高于配置中各模型所需，或选用更小的模型。参见[选择模型](../model-runtime/get-started/choose-a-model)。

## `vllm-sr serve` 的选项

`vllm-sr serve [MODEL]` 每次默认启动 Router；`--engine`（`-e`）启动 Engine。
两者使用同一前端和模型池，保留已保存的路由配置。Dashboard 只展示启动模式，
不提供运行时切换入口。MODEL 只覆盖默认判断 deployment 的 artifact；未填写的
引擎参数和副本位置保留原值，全新配置默认 Vela 3.0 vela3-fast。

| 范围 | 选项 |
| --- | --- |
| 模型与运行 | `MODEL`、`--engine`、`--revision`、`--data-parallel-size` / `-dp`，以及引擎参数 `--max-num-seqs`、`--max-num-batched-tokens`、`--batch-window-ms`、`--dtype`、`--enable-shared-context`、`--batch-invariant` |
| 平台 | `--platform auto/cpu/cuda/rocm`，auto 检查实际 Docker 主机或目标 Kubernetes 集群 |
| Docker 设备 | `--device-ids` 使用主机编号，按已有可见掩码映射；一个编号允许同卡多副本，N 个编号对应 N 个副本 |
| 配置 | `--config`、`--target`、`--gateway`、`--minimal`、`--readonly`、`--algorithm` |
| Docker 部署 | `--image-pull-policy`、`--container-runtime`、`--router-image`、`--envoy-image`、`--dashboard-image`、`--startup-timeout`、`--replace-active-config`、`--recipe-env` |
| Kubernetes 部署 | `--namespace`、`--context`、`--profile`、`--chart-dir` |

Kubernetes 使用 pod 分配后的设备序号，通过 canonical replicas 请求 GPU 资源，
不接受物理主机 `--device-ids`。模型运行时的引擎参数与 Kubernetes 部署的 `--profile` 相互独立。
`--revision` 可填分支、tag 或 commit，启动前只解析一次并记录不可变 SHA；内置模型
省略时使用发布 pin。监听地址、端口和公开模型授权始终通过 config 控制。
完整参数以 [CLI 参考](/docs/api/cli) 为准。
