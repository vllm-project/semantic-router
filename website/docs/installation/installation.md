---
title: Install
sidebar_label: Install
sidebar_position: 1
description: Install the vllm-sr CLI on Linux, macOS or WSL2, check what each host needs, and remove it again.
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

# Install vLLM Semantic Router

The `vllm-sr` CLI installs on your machine and runs vLLM Semantic Router in
Docker. One install covers both [Router mode](quickstart.md) and
[Engine mode](../model-runtime/get-started/quickstart.md).

## Requirements

| Host | You need |
| --- | --- |
| Every host | Linux, macOS or WSL2; Docker (Linux can use Podman instead); Python 3.10 or newer; about 5 GB of free disk for the images, plus 1–1.5 GB for each built-in model your routes use |
| CPU | Nothing else. The default decision model, vela3-fast, holds about 7 GB of memory once loaded, so give the Router about 12 GiB |
| AMD Instinct MI300X or MI325X | The ROCm driver, Docker access to `/dev/kfd` and `/dev/dri`, and `--platform rocm` when you serve. The `vllm-sr-rocm` image is a 6.5 GB download |
| NVIDIA | The NVIDIA Container Toolkit and `--platform cuda` when you serve |

On macOS, containers get no GPU, so the Router runs on the CPU; see
[Gateway Modes](gateway-modes#macos).

## Install the CLI {#install}

<Tabs groupId="install-method" defaultValue="curl" values={[
  {label: 'curl', value: 'curl'},
  {label: 'pip', value: 'pip'},
  {label: 'uv', value: 'uv'},
  {label: 'Agent', value: 'agent'},
]}>
  <TabItem value="curl">
    <CodeBlock language="bash">{CURL_INSTALL_COMMAND}</CodeBlock>
    The installer also starts the stack once, in setup mode. Options go after
    <code>--channel dev</code>: <code>--no-launch</code> skips that first
    start, <code>--runtime podman</code> uses Podman, and
    <code>--runtime skip</code> leaves the container runtime as it is.
  </TabItem>
  <TabItem value="pip">
    <CodeBlock language="bash">{PIP_INSTALL_COMMAND}</CodeBlock>
  </TabItem>
  <TabItem value="uv">
    <CodeBlock language="bash">{UV_INSTALL_COMMAND}</CodeBlock>
  </TabItem>
  <TabItem value="agent">
    Copy this prompt into your coding agent:
    <CodeBlock language="text">{AGENT_INSTALL_PROMPT}</CodeBlock>
    The prompt points to the public <a href={AGENT_SKILL_PATH}>vLLM SR agent skill</a>.
    See <Link to={AGENT_INSTALL_DOC_PATH}>Install with an agent</Link> for what it does and its safety boundaries.
  </TabItem>
</Tabs>

Check the CLI:

```bash
vllm-sr --version
```

:::note Release channel
These docs follow `main`, so the commands above install the development
channel: the curl installer uses `--channel dev`, and pip and uv allow
prereleases. To upgrade or roll back a release, see
[Upgrade and Rollback](upgrade-rollback).
:::

To complete `vllm-sr` commands with Tab, see [Shell Completion](shell-completion).

## Uninstall

Run `vllm-sr stop` while the CLI is still installed; it removes the stack's
containers and networks. Then delete what the installer wrote
(`--install-root` and `--bin-dir` move these):

| Path | What it is |
| --- | --- |
| `~/.local/share/vllm-sr/venv/` | The CLI's virtual environment |
| `~/.local/share/vllm-sr/runtime.env` | The container runtime chosen at install time |
| `~/.local/share/vllm-sr/first-run.log` | The log of the first start, kept only when it waited for setup or failed |
| `~/.local/bin/vllm-sr` | The launcher |
| A line in `~/.bashrc` or `~/.zshrc`, or `~/.config/fish/completions/vllm-sr.fish` | Shell completion, if you installed it |

Uninstalling keeps the images `vllm-sr serve` pulled, the stack's Redis and
Postgres volumes, system packages the installer added (Python, Docker or
Colima), and the state the stack wrote where it ran: `config.yaml`,
`.vllm-sr/` and `models/`.

## Next

[Quickstart: Router mode](quickstart.md) starts the Router from a routing
recipe and sends your first routed request.
