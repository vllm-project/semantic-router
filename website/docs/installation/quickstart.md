---
title: "Quickstart: Router mode"
sidebar_label: "Quickstart: Router mode"
sidebar_position: 2
description: Start the Router from a routing recipe, connect your models in the Dashboard, and send your first routed request.
---

# Quickstart: Router mode

In Router mode, vLLM Semantic Router serves an OpenAI- and Anthropic-compatible
API and routes each request to one of your models. This quickstart starts it
from a routing recipe, connects your models in the Dashboard, and sends a
request.

**You need** the `vllm-sr` CLI ([Install](installation.md)) and somewhere your
models run: a hosted API key, an OpenAI- or Anthropic-compatible gateway, or a
local vLLM or Ollama server.

`vllm-sr serve` runs the stack in Docker:

| Component | Port | Role |
| --- | --- | --- |
| **Router** | 8899 | Serves the model API and routes each request |
| **Dashboard** | 8700 | Setup, models, routing and observability |
| **[Model runtime](../model-runtime/get-started/overview.md)** | internal | Runs the Router's decision model, and its embedding model when a feature needs one |

## 1. Pick a recipe

A routing recipe on [recipes.vllm-sr.ai](https://recipes.vllm-sr.ai) is a
ready-made policy for a workload, such as `software-engineering`. It names
levels of models (such as Fast, General and Strong) and a decision model that
routes between them. Each recipe has an ID and a link; the link's query picks:

| Key | What it picks | Default |
| --- | --- | --- |
| `style` | The recommended models: `open-weights`, `closed-models` or `hybrid-ai` | The recipe's own |
| `decision_model` | The decision model, by slug (`d3-flash`) or ID (`vllm-sr/d3-flash`) | The recipe's default for the hardware |
| `hardware` | Where the decision model runs, such as `mi300x`, `h100` or `cpu` | What `vllm-sr serve` detects |

The CLI resolves IDs and links offline from the recipes it ships with.

## 2. Start the Router

```bash
vllm-sr serve --recipe software-engineering
# or with a link; quote it, since & is a shell operator
vllm-sr serve --recipe 'https://recipes.vllm-sr.ai/r/software-engineering?style=open-weights&hardware=cpu'
```

The first start pulls the images, which takes a few minutes. The Router
starts on the recipe at once, with the style's recommended models as
placeholders. Until you finish setup, a request gets `503 model_not_ready`.
`vllm-sr serve` prints how many decisions need a model and the Dashboard's
address, then waits.

On a CPU, the recipes' decision model takes about 2 seconds to route each
instruction; tool turns are held without a decision. On a GPU, recipes default
to d3-flash.

## 3. Finish setup in the Dashboard

Open [http://localhost:8700](http://localhost:8700). The Dashboard listens on
`127.0.0.1`; on a remote host, run `ssh -L 8700:127.0.0.1:8700 <host>` first.

1. **Create the first administrator:** a name, an email and a password.
2. **Connections:** add each place your models come from: an OpenAI- or
   Anthropic-compatible gateway, a provider's API, or vLLM or Ollama on your
   machines. A key is stored as a secret in this instance. Each source lists
   its models and how many of the recipe's recommendations it has.
3. **Models:** each level lists the recommended models. A recommendation your
   sources have is bound to it; for one they don't have, pick a listed model
   that meets the level's needs. Every bound model gets a real test call.
4. **Try routing:** type a prompt to see the decision it gets and the
   conditions it matched. No model is called.
5. **Activate:** every decision that calls a model needs one that passed its
   test. The Router reloads with your models.
6. **Connect your agent:** the Dashboard shows the endpoint, the model names
   and a `vllm-sr connect` command for each agent harness.

The waiting `vllm-sr serve` then prints the same connect commands and exits.

## 4. Send a request

```bash
curl -s -D - http://localhost:8899/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'x-vsr-debug: true' \
  -d '{
    "model": "vllm-sr/auto",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

`vllm-sr/auto` lets the Router choose. The response headers say what it chose:
`x-vsr-selected-decision` names the route and `x-vsr-selected-model` the
model. `x-vsr-trace` lists the matched signals, for a caller that
`global.router.headers.debug` allows; on a local stack, set it to `any`. See
[Router headers](../api/headers).

## Operate the stack

```bash
vllm-sr status            # what runs, and whether setup or a restart is pending
vllm-sr logs router -f    # follow the Router's logs
vllm-sr stop              # stop the stack
```

Most changes in the Dashboard apply at once. One the running containers can't
take, such as a listener's new port, is saved, and the Dashboard says
"Restart required"; run `vllm-sr serve` to apply it. See
[Configuration Management](configuration-management).

:::tip Without a recipe
`vllm-sr serve` with no recipe and no `config.yaml` starts in setup mode: in
the Dashboard, connect a model and choose **From scratch**, which makes one
route to it. For a first local model, follow
[Configure models with Ollama](ollama). To keep the configuration as a file,
for example on Kubernetes, write a recipe's configuration with
`vllm-sr recipe export` ([Configuration Workflows](configuration-workflows)).
:::

## Next

[Connect your agent](agent-harness) to the Router, one command per harness.
