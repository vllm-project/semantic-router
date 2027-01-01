---
sidebar_position: 1
title: Quickstart
description: Install vLLM Semantic Router and send your first routed request.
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

# Quickstart

Install vLLM Semantic Router, start the local stack, and send one request.

## Requirements

- Linux, macOS, or WSL2
- Python 3.10 or newer
- Docker; Linux can fall back to Podman

For the curl installer, pass `--runtime podman` to force Podman or
`--runtime skip` to skip container-runtime preparation. For example:

```bash
curl -fsSL https://vllm-sr.ai/install.sh | bash -s -- --pip-spec vllm-sr==0.4.0 --runtime skip
```

These are installer options. `vllm-sr serve --runtime` selects a container
runtime (`docker` or `podman`); `skip` is not a `serve` runtime.

## Install

The `curl`, `pip`, and `uv` commands below pin `vllm-sr==0.4.0` to match this
v0.4 documentation. For the latest release or development channel, see the
<Link to="/docs/installation">current installation guide</Link>.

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
      <strong>Current builds only:</strong> the public <a href={AGENT_SKILL_PATH}>vLLM SR agent skill</a> supports current builds (v0.5 / <code>main</code>), not v0.4. To install <code>vllm-sr==0.4.0</code>, use the pinned <code>curl</code>, <code>pip</code>, or <code>uv</code> tabs above. To install a current build with an agent, follow the <Link to={AGENT_INSTALL_DOC_PATH}>current Install with an agent guide</Link> (or the <Link to="/docs/installation">current installation guide</Link>).
    </p>
    <p>Copy this prompt into your coding agent (current builds only):</p>
    <CodeBlock language="text">{AGENT_INSTALL_PROMPT}</CodeBlock>
    <p>
      The prompt points to the public, self-contained <a href={AGENT_SKILL_PATH}>vLLM SR agent skill</a>.
      See the <Link to={AGENT_INSTALL_DOC_PATH}>current Install with an agent guide</Link> for the live workflow and safety boundaries, or the <Link to="/docs/v0.4/installation/agent">v0.4 agent page</Link>.
    </p>
  </TabItem>
</Tabs>

Verify the CLI:

```bash
vllm-sr --version
```

The curl installer starts the stack automatically. After a pip or uv install,
start it with:

```bash
vllm-sr serve
```

Open [http://localhost:8700](http://localhost:8700), add a model endpoint, and
activate the generated configuration. Agents can do the same work through the
CLI and Router management API without using the Dashboard.

## Send a request

```bash
curl http://localhost:8899/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "vllm-sr/auto",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

## Next

- [Choose a deployment](deployment-options)
- [Configure models](model-configuration)
- [Configure routing](configuration)
- [Use the Router API](../api/router)
- [Troubleshoot installation](../troubleshooting/common-errors)
