---
is_mtpe: false
title: 安装
sidebar_label: 安装
sidebar_position: 1
description: 在 Linux、macOS 或 WSL2 上安装 vllm-sr CLI，了解每类主机的要求，以及如何卸载。
translation:
  source_commit: "0638639a4a6eeb7241d2d0ebfffe9a221aef169c"
  source_file: "docs/installation/installation.md"
  outdated: false
---

import Link from '@docusaurus/Link'
import Tabs from '@theme/Tabs'
import TabItem from '@theme/TabItem'
import CodeBlock from '@theme/CodeBlock'
import {
  AGENT_INSTALL_DOC_PATH,
  AGENT_INSTALL_PROMPT,
  AGENT_SKILL_PATH,
  CURL_INSTALL_COMMAND,
  PIP_INSTALL_COMMAND,
  UV_INSTALL_COMMAND,
} from '@site/src/data/installation'

# 安装 vLLM Semantic Router {#install-vllm-semantic-router}

`vllm-sr` CLI 安装在你的机器上，并在 Docker 中运行 vLLM Semantic Router。一次安装同时支持 [Router 模式](quickstart.md)和 [Engine 模式](../model-runtime/get-started/quickstart.md)。

## 系统要求 {#requirements}

| 主机 | 你需要 |
| --- | --- |
| 所有主机 | Linux、macOS 或 WSL2；Docker（Linux 也可以用 Podman）；Python 3.10 或更高版本；约 5 GB 可用磁盘放镜像，路由用到的每个内置模型另需 1–1.5 GB |
| CPU | 无需其他。默认决策模型 vela3-fast 加载后约占 7 GB 内存，因此请给 Router 约 12 GiB |
| AMD Instinct MI300X 或 MI325X | ROCm 驱动、Docker 能访问 `/dev/kfd` 和 `/dev/dri`，运行时加上 `--platform rocm`。`vllm-sr-rocm` 镜像下载约 6.5 GB |
| NVIDIA | NVIDIA Container Toolkit，运行时加上 `--platform cuda` |

在 macOS 上容器拿不到 GPU，因此 Router 在 CPU 上运行；见[网关模式](gateway-modes#macos)。

## 安装 CLI {#install}

<Tabs groupId="install-method" defaultValue="curl" values={[
  {label: 'curl', value: 'curl'},
  {label: 'pip', value: 'pip'},
  {label: 'uv', value: 'uv'},
  {label: 'Agent', value: 'agent'},
]}>
  <TabItem value="curl">
    <CodeBlock language="bash">{CURL_INSTALL_COMMAND}</CodeBlock>
    安装脚本还会以设置模式启动一次服务。选项写在 <code>--channel dev</code> 之后：<code>--no-launch</code> 跳过这次启动，<code>--runtime podman</code> 使用 Podman，<code>--runtime skip</code> 不改动容器运行时。
  </TabItem>
  <TabItem value="pip">
    <CodeBlock language="bash">{PIP_INSTALL_COMMAND}</CodeBlock>
  </TabItem>
  <TabItem value="uv">
    <CodeBlock language="bash">{UV_INSTALL_COMMAND}</CodeBlock>
  </TabItem>
  <TabItem value="agent">
    把下面的提示词复制给你的编程 agent：
    <CodeBlock language="text">{AGENT_INSTALL_PROMPT}</CodeBlock>
    提示词指向公开的 <a href={AGENT_SKILL_PATH}>vLLM SR agent skill</a>。
    它会做什么、有哪些安全边界，见<Link to={AGENT_INSTALL_DOC_PATH}>用 Agent 安装</Link>。
  </TabItem>
</Tabs>

检查 CLI：

```bash
vllm-sr --version
```

:::note 发布渠道
本文档跟随 `main`，因此上面的命令安装的是开发渠道：curl 安装脚本使用 `--channel dev`，pip 和 uv 允许预发布版本。升级或回滚某个版本，见[升级与回滚](upgrade-rollback)。
:::

想用 Tab 键补全 `vllm-sr` 命令，见 [Shell 补全](shell-completion)。

## 卸载 {#uninstall}

在 CLI 还在的时候先运行 `vllm-sr stop`，它会删除服务的容器和网络。然后删除安装脚本写入的内容（`--install-root` 和 `--bin-dir` 可以改变这些位置）：

| 路径 | 内容 |
| --- | --- |
| `~/.local/share/vllm-sr/venv/` | CLI 的虚拟环境 |
| `~/.local/share/vllm-sr/runtime.env` | 安装时选定的容器运行时 |
| `~/.local/share/vllm-sr/first-run.log` | 首次启动的日志，只在等待设置或启动失败时保留 |
| `~/.local/bin/vllm-sr` | 启动器 |
| `~/.bashrc` 或 `~/.zshrc` 中的一行，或 `~/.config/fish/completions/vllm-sr.fish` | Shell 补全（如果你安装过） |

卸载会保留这些内容：`vllm-sr serve` 拉取的镜像、服务的 Redis 和 Postgres 数据卷、安装脚本补装的系统软件包（Python、Docker 或 Colima），以及服务在运行目录中写下的状态：`config.yaml`、`.vllm-sr/` 和 `models/`。

## 下一步 {#next}

[快速开始：Router 模式](quickstart.md)从路由配方启动 Router，并发出你的第一个经过路由的请求。
