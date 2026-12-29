---
is_mtpe: false
title: 快速开始：Router 模式
sidebar_label: 快速开始：Router 模式
sidebar_position: 2
description: 从路由配方启动 Router，在 Dashboard 中接入你的模型，并发出第一个经过路由的请求。
translation:
  source_commit: "0638639a4a6eeb7241d2d0ebfffe9a221aef169c"
  source_file: "docs/installation/quickstart.md"
  outdated: false
---

# 快速开始：Router 模式 {#quickstart-router-mode}

在 Router 模式下，vLLM Semantic Router 提供兼容 OpenAI 和 Anthropic 的 API，并把每个请求路由到你的某个模型。本快速开始从一个路由配方启动 Router，在 Dashboard 中接入你的模型，然后发送一个请求。

**你需要** 已安装的 `vllm-sr` CLI（见[安装](installation.md)），以及模型运行的地方：托管 API 的密钥、兼容 OpenAI 或 Anthropic 的网关，或本地的 vLLM、Ollama 服务。

`vllm-sr serve` 在 Docker 中运行整套服务：

| 组件 | 端口 | 作用 |
| --- | --- | --- |
| **Router** | 8899 | 提供模型 API，并为每个请求做路由 |
| **Dashboard** | 8700 | 设置、模型、路由和可观测性 |
| **[模型运行时](../model-runtime/get-started/overview.md)** | 内部 | 运行 Router 的决策模型；某个功能需要时，也运行嵌入模型 |

## 1. 选择配方 {#1-pick-a-recipe}

[recipes.vllm-sr.ai](https://recipes.vllm-sr.ai) 上的路由配方是面向某类工作负载的现成策略，例如 `software-engineering`。它定义若干档模型（如 Fast、General、Strong），以及在它们之间做路由的决策模型。每个配方都有 ID 和链接，链接的查询参数可以选择：

| 参数 | 选择什么 | 默认值 |
| --- | --- | --- |
| `style` | 推荐的模型组合：`open-weights`、`closed-models` 或 `hybrid-ai` | 配方自己的设置 |
| `decision_model` | 决策模型，用简称（`d3-flash`）或 ID（`vllm-sr/d3-flash`） | 配方针对该硬件的默认值 |
| `hardware` | 决策模型运行的硬件，如 `mi300x`、`h100` 或 `cpu` | `vllm-sr serve` 检测到的硬件 |

CLI 用自带的配方离线解析 ID 和链接。

## 2. 启动 Router {#2-start-the-router}

```bash
vllm-sr serve --recipe software-engineering
# 或者使用链接；& 是 shell 运算符，所以要加引号
vllm-sr serve --recipe 'https://recipes.vllm-sr.ai/r/software-engineering?style=open-weights&hardware=cpu'
```

首次启动要拉取镜像，需要几分钟。Router 会立即按配方启动，先用推荐模型作为占位。完成设置之前，请求会得到 `503 model_not_ready`。`vllm-sr serve` 会打印还有多少个决策需要模型，以及 Dashboard 的地址，然后等待。

在 CPU 上，配方的决策模型为每条指令做路由约需 2 秒；工具调用轮次直接保持，不做决策。在 GPU 上，配方默认使用 d3-flash。

## 3. 在 Dashboard 中完成设置 {#3-finish-setup-in-the-dashboard}

打开 [http://localhost:8700](http://localhost:8700)。Dashboard 只监听 `127.0.0.1`；在远程主机上，先运行 `ssh -L 8700:127.0.0.1:8700 <host>`。

1. **创建第一个管理员：** 填写名字、邮箱和密码。
2. **连接（Connections）：** 添加模型来源：兼容 OpenAI 或 Anthropic 的网关、某个提供方的 API，或你机器上的 vLLM、Ollama。密钥作为 secret 保存在本实例中。每个来源都会列出它的模型，以及其中有几个是配方推荐的。
3. **模型（Models）：** 每一档都列出推荐模型。来源里有的推荐会直接绑定；没有的，从列出的模型中挑一个满足该档需要的。每个绑定的模型都会收到一次真实的测试调用。
4. **试路由（Try routing）：** 输入一个提示词，查看它会得到哪个决策、匹配了哪些条件。不会调用任何模型。
5. **激活（Activate）：** 每个需要调用模型的决策都要有一个通过测试的模型。Router 随后用你的模型重新加载。
6. **接入你的 agent：** Dashboard 会给出端点、模型名，以及每个 agent harness 的 `vllm-sr connect` 命令。

正在等待的 `vllm-sr serve` 随后打印同样的接入命令并退出。

## 4. 发送请求 {#4-send-a-request}

```bash
curl -s -D - http://localhost:8899/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'x-vsr-debug: true' \
  -d '{
    "model": "vllm-sr/auto",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

`vllm-sr/auto` 表示由 Router 来选择。响应头说明了它的选择：`x-vsr-selected-decision` 是路由，`x-vsr-selected-model` 是模型。`x-vsr-trace` 列出匹配到的信号，只返回给 `global.router.headers.debug` 允许的调用方；在本地服务上可以把它设为 `any`。见 [Router 响应头](../api/headers)。

## 运维服务 {#operate-the-stack}

```bash
vllm-sr status            # 正在运行什么，是否有待完成的设置或重启
vllm-sr logs router -f    # 跟踪 Router 日志
vllm-sr stop              # 停止服务
```

Dashboard 中的大多数修改会立即生效。运行中的容器无法接受的修改（例如 listener 换了端口）会先保存，Dashboard 显示 "Restart required"；运行 `vllm-sr serve` 即可应用。见[配置管理](configuration-management)。

:::tip 不使用配方
不带配方、当前目录也没有 `config.yaml` 时，`vllm-sr serve` 以设置模式启动：在 Dashboard 中接入一个模型并选择 **From scratch**，它会创建一条指向该模型的路由。第一个本地模型可以按[用 Ollama 配置模型](ollama)来接入。如果想把配置保存成文件（例如用于 Kubernetes），用 `vllm-sr recipe export` 导出配方的配置（见[配置工作流](configuration-workflows)）。
:::

## 下一步 {#next}

[接入你的 agent](agent-harness)：每个 harness 一条命令。
