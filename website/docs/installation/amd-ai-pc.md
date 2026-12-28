---
title: AMD AI PC
description: Run the Router with a local Ollama model on an AMD AI PC CPU, and see which AI PC paths are qualified.
---

# Deploy on an AMD AI PC

This guide runs the standard `vllm-sr serve` flow on an AMD AI PC with a small
local model on the CPU. It uses the
[`amd-ai-pc` recipe](https://github.com/vllm-project/semantic-router/blob/v0.5.0/config/recipes/amd-ai-pc/README.md)
of v0.5, which answers locally by default and uses an external model only when
a request allows it.

:::note
The `amd-ai-pc` recipe was retired with the other standalone recipes when the
[routing recipes](https://recipes.vllm-sr.ai) replaced them; this guide uses its
v0.5.0 configuration. The routing recipes' levels need models with tool calling
and a 128K-token window, which a small local model does not meet, and none of
them is qualified on an AI PC yet.
:::

## What is qualified

An AI PC has three places a model could run. Each is a separate row, and none
of them is tested yet.

| Path | Status | Notes |
| --- | --- | --- |
| CPU | Experimental, untested | The recipe and this guide exist. No AMD AI PC owner has supplied reproducible probes. Tracked by [#4932](https://github.com/vllm-project/semantic-router/issues/4932). |
| Radeon iGPU | Unqualified | No exercised runtime. Tracked by [#4933](https://github.com/vllm-project/semantic-router/issues/4933). |
| Ryzen AI NPU | Unqualified | No exercised runtime. Tracked by [#4934](https://github.com/vllm-project/semantic-router/issues/4934). |

Do not assume the data-center ROCm images and settings in
[AMD ROCm](amd-rocm) work unchanged on an AI PC, and do not read the CPU row as
covering the other two.

## Prerequisites

- Semantic Router installed and runnable with [`vllm-sr serve`](/docs/installation).
- Docker, and [Ollama](https://ollama.com/) on the same machine.
- Enough free memory for the chosen model and its context window.
- `OPENROUTER_API_KEY` only if you want the external route.

## Start the local model

Follow [Configure models with Ollama](ollama) to install Ollama, make it
reachable from Docker, and pull the model. The recipe binds `local/ai-pc` to the
tag `llama3.2:3b` through `host.docker.internal:11434`:

```bash
ollama pull llama3.2:3b
```

The recipe declares an 8192-token window for this model and refuses estimated input of 6K tokens or more, which leaves room for the reply. Set the Ollama server's
context length to at least that value, or the declared limit is higher than what
the server accepts.

## Serve the recipe

The recipe is not in the built-in catalog that a plain `vllm-sr serve` lists in
the Dashboard, so load its config file directly. Download it into an empty
directory; the stack keeps its state in a `.vllm-sr` folder beside the file:

```bash
mkdir amd-ai-pc && cd amd-ai-pc
curl --fail --location \
  --output config.yaml \
  https://raw.githubusercontent.com/vllm-project/semantic-router/v0.5.0/config/recipes/amd-ai-pc/config.yaml

vllm-sr config validate --config config.yaml
vllm-sr serve --config config.yaml --platform cpu
```

Always pass `--platform cpu`. With the default `auto`, a machine with a Radeon
iGPU can get the ROCm image, for example on gfx1151.

This config becomes the active config, so there is nothing to choose or publish
in the Dashboard. Open it at `http://localhost:8700`: **Routing → Recipes**
shows the `default` Recipe with this recipe's decisions, and `vllm-sr/auto` under
**Public models**. Clients use the model name `vllm-sr/auto`.

If this directory served another config before, the stack keeps that active
config, Dashboard edits included. Add `--replace-active-config` to serve the
downloaded file instead.

To run without the Dashboard and the observability stack, add `--minimal`:

```bash
vllm-sr serve --config config.yaml --platform cpu --minimal
```

The recipe's listener serves chat on port 8899 and binds `127.0.0.1`, so chat
stays on the machine. The Router API, used by the conformance check below, is on
port 8080.

## How requests are routed

| Request | Result |
| --- | --- |
| Contains an image | Declined with a fixed message. No model is called. |
| Estimated at 6K tokens or more, and not marked as allowing an external model, or marked local-only | Declined with a fixed message. No model is called. |
| Contains a local-only phrase, such as `keep this local`, in this or an earlier user turn | Served by the local model. |
| Contains an opt-in phrase, such as `you may use a cloud model`, and no local-only phrase in any user turn | Served by the external model. |
| Anything else | Served by the local model. |

Local-only phrases outrank opt-in phrases. The local-only check also reads the
last 20 earlier user turns, so once a conversation asks to stay local, a later
opt-in does not send it out. The opt-in check reads only the current turn. A
negated opt-in, such as `you may not use a cloud model` or `不允许使用外部模型`,
counts as a local-only phrase. The phrases are English and Chinese keywords in
the recipe's `recipe.dsl`. They are an explicit-consent convention, not
sensitive-data detection, so a request that opts in is sent out whatever it
contains.

```bash
curl -s http://localhost:8899/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"vllm-sr/auto","messages":[{"role":"user","content":"Keep this local. Summarize why the sky is blue."}]}'
```

## Limits and failure behavior

- **Image input** is refused, because the profile has no qualified local vision
  path. It is not routed to an accelerator.
- **Oversized input** is refused instead of being sent to an external model
  unless the request allows one.
- **Upstream errors** are not retried on another model. Failover is tracked
  separately in [#2294](https://github.com/vllm-project/semantic-router/issues/2294).
- **Model quality and speed** depend on the machine and the model, and are not
  characterized here.

## Qualify your machine

Routing can be checked without hardware, but a tested status needs a real AI PC.
With the stack running, evaluate the recipe's probes from a v0.5.0 checkout:

```bash
make recipe-conformance-eval \
  RECIPE_CONFORMANCE_RECIPE=amd-ai-pc \
  RECIPE_CONFORMANCE_ROUTER_URL=http://127.0.0.1:8080
```

When you report a result on [#4932](https://github.com/vllm-project/semantic-router/issues/4932),
include the OS, container runtime, CPU model, memory, Ollama version, model tag
and digest, Router image tag, and the probe report. Leave out hostnames, paths,
and secrets. See [Recipe authoring and conformance](https://github.com/vllm-project/semantic-router/blob/v0.5.0/config/recipes/CONFORMANCE.md)
for how probes are evaluated.
