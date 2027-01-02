---
sidebar_position: 1
title: 快速开始
description: 安装 vLLM Semantic Router 并发送你的第一条已路由请求。
translation:
  source_commit: "12c2aa4feb5c5d40d90104d8b09cade1facf0bf5"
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
} from '@site/src/data/installation'

# 快速开始

安装 vLLM Semantic Router，启动本地栈，并发送一条请求。

## 系统要求

- Linux、macOS 或 WSL2
- Python 3.10 或更高版本
- Docker；Linux 可以回退到 Podman

使用 curl 安装脚本时，可传入 `--runtime podman` 强制使用 Podman，或传入
`--runtime skip` 跳过容器运行时准备。例如：

```bash
curl -fsSL https://vllm-sr.ai/install.sh | bash -s -- --pip-spec vllm-sr==0.4.0 --runtime skip
```

这些参数属于安装脚本。`vllm-sr serve --runtime` 用于选择容器运行时
（`docker` 或 `podman`）；`skip` 不是 `serve` 的运行时选项。

## 安装

下面的 `curl`、`pip` 和 `uv` 命令均锁定为 `vllm-sr==0.4.0`，与本页 v0.4 文档保持一致。如需安装最新版本或开发渠道，请查看<Link to="/docs/installation">最新版安装指南</Link>。

<Tabs groupId="install-method" defaultValue="curl" values={[
  {label: 'curl', value: 'curl'},
  {label: 'pip', value: 'pip'},
  {label: 'uv', value: 'uv'},
  {label: 'Agent', value: 'agent'},
]}>
  <TabItem value="curl">

```bash
curl -fsSL https://vllm-sr.ai/install.sh | bash -s -- --pip-spec vllm-sr==0.4.0
```

  </TabItem>
  <TabItem value="pip">

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade vllm-sr==0.4.0
```

  </TabItem>
  <TabItem value="uv">

```bash
uv tool install --upgrade vllm-sr==0.4.0
```

  </TabItem>
  <TabItem value="agent">
    <p>
      <strong>仅支持当前版本构建：</strong>公开的 <a href={AGENT_SKILL_PATH}>vLLM SR agent skill</a> 仅支持当前版本构建（v0.5 / <code>main</code>），不支持 v0.4。如需安装 <code>vllm-sr==0.4.0</code>，请使用上方锁定版本的 <code>curl</code>、<code>pip</code> 或 <code>uv</code> 标签页。如需通过 Agent 安装当前版本，请参考<Link to={AGENT_INSTALL_DOC_PATH}>最新版用 Agent 安装指南</Link>（或<Link to="/docs/installation">最新版安装指南</Link>）。
    </p>
    <p>将此提示词复制到你的编码 Agent 中（仅适用于当前版本构建）：</p>
    <CodeBlock language="text">{AGENT_INSTALL_PROMPT}</CodeBlock>
    <p>
      该提示词指向公开、自包含的 <a href={AGENT_SKILL_PATH}>vLLM SR agent skill</a>。
      最新工作流和安全边界见<Link to={AGENT_INSTALL_DOC_PATH}>最新版用 Agent 安装指南</Link>，v0.4 归档页见<Link to="/docs/v0.4/installation/agent">使用 Agent 安装（v0.4）</Link>。
    </p>
  </TabItem>
</Tabs>

验证 CLI：

```bash
vllm-sr --version
```

curl 安装程序会自动启动栈。使用 pip 或 uv 安装后，用以下命令启动：

```bash
vllm-sr serve
```

打开 [http://localhost:8700](http://localhost:8700)，添加模型端点，并激活生成的配置。Agent 可以通过 CLI 和 Router 管理 API 完成同样的工作，而无需使用控制面板。

## 发送请求

```bash
curl http://localhost:8899/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "vllm-sr/auto",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

## 下一步

- [选择部署方式](deployment-options)
- [配置模型](model-configuration)
- [配置路由](configuration)
- [使用 Router API](../api/router)
- [排查安装问题](../troubleshooting/common-errors)
