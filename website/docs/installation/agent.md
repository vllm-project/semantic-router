---
title: Install with an agent
sidebar_label: Install with an agent
description: Give a coding agent one prompt to install, configure and verify vLLM Semantic Router, then use focused skills to operate, diagnose, benchmark and tune it.
---

import CodeBlock from '@theme/CodeBlock'
import {
  AGENT_INSTALL_PROMPT,
  AGENT_SKILL_PATH,
} from '@site/src/data/installation'

# Install with an agent

Paste this prompt into a coding agent with terminal access to the target
machine:

<CodeBlock language="text">{AGENT_INSTALL_PROMPT}</CodeBlock>

The prompt points to the <a href={AGENT_SKILL_PATH}>vLLM SR skill</a>, which
takes the agent from a host with Docker to a verified, routed request on a
CPU or GPU host or a Kubernetes cluster. Tell the agent which models to use,
such as a local Ollama or vLLM server or a hosted API, and any constraints;
it asks before it changes anything outside the stack. Dashboard and
Playground checks are optional. The same skill later upgrades the stack,
migrates a configuration, diagnoses failures and tunes routing.

:::note Release channel
The skill follows `main`, as these pages do. It installs the stable release
when that release reads the v0.5 configuration (`vllm-sr config schema`
reports `"config_version": "v0.5"`), and the development channel otherwise,
and says which one it installed.
:::

Once the Router runs, [connect your agent harness](agent-harness) to it.

## What the skill covers

| Task | What the agent does |
| --- | --- |
| Deploy | Installs the CLI, writes and validates a configuration, starts the stack on Docker or Kubernetes, and checks it |
| Configure | Changes models, signals, decisions, plugins, recipes or entrypoints with `config validate`, `config plan` and `config apply` |
| Verify | Previews routing, probes the routed path, reads the response headers and checks the decision model |
| Maintain | Upgrades, migrates to v0.5, rolls back configuration versions, backs up and restores, rotates secrets, and removes the stack |
| Troubleshoot | Matches a symptom to a check and a fix |
| Optimize | Chooses the decision model and its hardware, tunes recipes, and measures quality, latency and cost |

A first install runs a read-only preflight (Docker, memory, disk, ports, GPUs
and any running stack), chooses the platform and release channel, writes and
validates a configuration with one keyword route and one route the decision
model judges, starts the stack, and verifies it: status, readiness, a route
preview, a routed request with its `x-vsr-*` headers, and a route probe. It
hands off the version, the configuration path, the endpoints and what each
check returned. Every step is safe to rerun.

## Focused skills

For a narrower task, give the agent one of these. Each loads without a
repository checkout.

| Goal | Skill | Evidence it keeps |
| --- | --- | --- |
| Start a local Router or decision model | [Serve](https://vllm-sr.ai/install/agent/vllm-sr-serve/SKILL.md) | Configuration, platform, status, readiness and a routed or System One probe |
| Resolve model-backed signals | [Decision model](https://vllm-sr.ai/install/agent/vllm-sr-decision-model/SKILL.md) | Question-to-deployment map, inventory, answer and trace |
| Propose a workload policy | [Configure recipe](https://vllm-sr.ai/install/agent/vllm-sr-configure-recipe/SKILL.md) | Baseline, candidate diff, validate and plan results |
| Explain a wrong route or failed answer | [Diagnose routing](https://vllm-sr.ai/install/agent/vllm-sr-diagnose-routing/SKILL.md) | Pinned request, preview, probe, headers and the first failing boundary |
| Measure a frozen workload | [Benchmark](https://vllm-sr.ai/install/agent/vllm-sr-benchmark/SKILL.md) | Dataset and plan digests, run ID, coverage and report |
| Judge an A/B result | [Compare configurations](https://vllm-sr.ai/install/agent/vllm-sr-compare-configurations/SKILL.md) | Compatible run IDs, paired cases, uncertainty and cost basis |
| Improve a maintained recipe | [Tune recipe](https://vllm-sr.ai/install/agent/vllm-sr-tune-recipe/SKILL.md) | Diagnostic case, guard floors, candidate diff and before-and-after runs |

The [operations skill](https://vllm-sr.ai/install/agent/vllm-sr/SKILL.md) is
the one the prompt above loads. The
[skill catalog](https://github.com/vllm-project/semantic-router/blob/main/tools/agent/skills/README.md)
also lists contributor skills.

## What the agent works against

The agent uses the same contracts as the CLI and the Dashboard:

| Purpose | CLI or Router contract |
| --- | --- |
| Discover operations | `GET /api/v1?audience=agent&visibility=primary` |
| Inspect an operation | `GET /openapi.json?path=...&method=...` |
| Discover configuration | `vllm-sr config schema` or `GET /api/v1/config/schema` |
| Discover packaged recipes | `vllm-sr recipe builtin list` |
| First launch | `vllm-sr config validate`, then `vllm-sr serve --config config.yaml` |
| Check the stack | `vllm-sr status`, `GET /ready` |
| Check the decision model | `GET /api/v1/inventory/model-runtime` |
| Plan and apply a change | `vllm-sr config validate`, `vllm-sr config plan`, `vllm-sr config apply` |
| List and restore versions | `vllm-sr config versions`, `vllm-sr config rollback` |
| Test routing logic, then the data path | `vllm-sr route preview`, then `vllm-sr route probe` |
| Measure quality, latency and cost | `vllm-sr benchmark plan`, `vllm-sr benchmark run` |

The management API (port 8080 on a local stack) serves health, discovery,
configuration and OpenAPI; the inference listener (port 8899) serves the
[model APIs](protocol-compatibility). An agent discovers both rather than
inferring one from the other.

## Safety boundaries

- API keys and provider credentials stay in environment variables, never in
  prompts, YAML, command arguments or logs.
- The agent asks before it installs packages, publishes a port beyond
  loopback, stops or upgrades a stack you run, deletes volumes or state, or
  touches a service it didn't start.
- A route preview runs the signals without calling a model; a route probe is
  the end-to-end check through the selected backend.
- The running Router's discovery, schema and OpenAPI answers are the
  authority for its installed version.

For deeper configuration work, see the
[configuration contract](configuration-contract) and
[configuration workflows](configuration-workflows).
