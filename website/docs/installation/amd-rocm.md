---
title: AMD ROCm
description: Connect an AMD vLLM backend and run Vela routing models on AMD GPUs.
---

# Deploy with AMD ROCm

Semantic Router can run on CPU while vLLM serves the selected model on AMD
Instinct GPUs. This guide starts one ROCm backend, verifies it directly, and
then connects it to the local Router stack. To also run the Vela routing
models on AMD, use the [Vela AMD recipe](#run-vela-routing-models-on-amd)
below.

The example uses one checkpoint behind several served-model aliases so a
routing recipe can exercise its levels. That is useful for
functional evaluation, but it does not turn one checkpoint into several models.
In production, bind each logical provider to a backend with the capabilities,
capacity, and operating cost declared by the recipe.

## Prerequisites

- a host and GPU supported by the ROCm version in the selected vLLM image;
- Docker with access to `/dev/kfd` and `/dev/dri`;
- enough GPU memory for the model, context limit, and concurrency settings;
- a persistent Hugging Face cache directory; and
- network access to download the model, unless it is already cached.

Confirm the devices are visible before starting a large download:

```bash
rocminfo | head
docker run --rm \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add=video \
  rocm/dev-ubuntu-24.04:latest rocminfo | head
```

Pin image digests and model revisions in controlled environments. The tags
below are readable examples, not an immutability guarantee.

## Start the vLLM backend

Create the network used by the local Router stack and choose a cache directory:

```bash
docker network inspect vllm-sr-network >/dev/null 2>&1 || \
  docker network create vllm-sr-network

export VLLM_HF_CACHE=/mnt/data/huggingface-cache
mkdir -p "$VLLM_HF_CACHE"
```

Start the reference backend:

```bash
docker run -d \
  --name vllm \
  --network vllm-sr-network \
  --restart unless-stopped \
  -p 8000:8000 \
  -v "$VLLM_HF_CACHE:/root/.cache/huggingface" \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add=video \
  --ipc=host \
  --shm-size=32g \
  -e VLLM_ROCM_USE_AITER=1 \
  -e VLLM_USE_AITER_UNIFIED_ATTENTION=1 \
  -e VLLM_ROCM_USE_AITER_MHA=0 \
  --entrypoint python3 \
  vllm/vllm-openai-rocm:v0.17.0 \
  -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen3.5-122B-A10B-FP8 \
    --host 0.0.0.0 \
    --port 8000 \
    --served-model-name \
      qwen/qwen3.5-rocm \
      google/gemini-2.5-flash-lite \
      google/gemini-3.1-pro \
      openai/gpt5.4 \
      anthropic/claude-opus-4.6 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --reasoning-parser qwen3 \
    --max-model-len 262144 \
    --language-model-only \
    --max-num-seqs 128 \
    --kv-cache-dtype fp8 \
    --gpu-memory-utilization 0.85
```

The host port is only for checking the backend yourself; the Router reaches it
as `vllm:8000` on `vllm-sr-network`. Keep it off 8090, which the local stack's
sr-bench service uses, or `vllm-sr serve` stops with "sr-bench port 8090 is
already in use". With `VLLM_ROCM_USE_AITER=1`, the first start compiles AITER
kernels, which can take tens of minutes on a host with few free CPU cores.

This command mounts only the model cache. Do not mount an entire home directory
into a model-serving container. The example also omits `SYS_PTRACE`, an
unconfined seccomp profile, and `--trust-remote-code`; add broader privileges or
remote model code only when a reviewed, pinned workload demonstrably requires
them.

Tune `--max-model-len`, `--max-num-seqs`, tensor parallelism, and GPU memory
utilization for the available hardware. A model that starts with smaller limits
may fail or evict useful cache when copied with these reference values.

## Verify the backend first

Wait for model loading to finish, then verify the backend independently of the
Router:

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/v1/models

curl --fail http://127.0.0.1:8000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "qwen/qwen3.5-rocm",
    "messages": [{"role": "user", "content": "Reply with: ready"}],
    "max_tokens": 256
  }'
```

Do not continue until the direct generation request succeeds. Router validation
checks routing configuration; it does not prove that a provider can generate.

## Install and configure Semantic Router

Install the CLI as the [Quickstart](installation/installation.md#install) describes. To
install only the CLI, without starting the stack:

```bash
curl -fsSL https://vllm-sr.ai/install.sh | \
  bash -s -- --channel dev --mode cli --runtime skip --no-launch
```

For a simple one-model deployment, start the stack. Use `--platform cpu` to
keep Router-side inference on the CPU. Plain `vllm-sr serve` uses automatic
platform detection; `--platform rocm` selects the GPU-capable Router image
([Run Vela routing models on AMD](#run-vela-routing-models-on-amd)):

```bash
vllm-sr serve --platform cpu
```

Then open the Dashboard at `http://localhost:8700`, connect a model with
provider vLLM, the served model name and the address `vllm:8000`, and activate
the generated config.

To evaluate a routing recipe on AMD, write its configuration with its GPU
decision model on ROCm, bind its models to your backend, and serve it:

```bash
vllm-sr recipe export software-engineering --platform rocm --output config.yaml
vllm-sr config validate --config config.yaml
vllm-sr serve --platform rocm --config config.yaml
```

The exported file names its recommendation style's models; change the models
it binds to the names your backend serves before serving it. Or start the
recipe with `vllm-sr serve --recipe software-engineering --platform rocm` and
connect your backend in the Dashboard's recipe setup. Read its
[Model Card](https://github.com/vllm-project/semantic-router/blob/main/recipes/routing/software-engineering/README.md)
for intended use, routing behavior, and limitations.

## Verify the routed path

Send a request through the Router's listener using the automatic entrypoint:

```bash
curl --fail --include http://127.0.0.1:8899/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "vllm-sr/auto",
    "messages": [{"role": "user", "content": "Explain prefix caching briefly."}],
    "max_tokens": 64
  }'
```

Check that the response is successful and inspect the routing headers for the
selected decision and provider model. Use the recipe's maintained probes for
broader routing evaluation; use representative application requests to measure
answer quality and operating behavior on the actual deployment.

## Run Vela routing models on AMD

The Router's own models (the decision model and the embedding model) run in
the [model runtime](model-runtime/get-started/overview.md). On
AMD Instinct MI300X and MI325X GPUs it runs them through PyTorch for ROCm,
which is validated. `--platform rocm` selects the AMD image, which ships the
runtime with the validated stack (PyTorch 2.12 for ROCm 7.2, FLA 0.5.2, and
`causal-conv1d` 1.7.0 built for ROCm), and passes the GPUs to the Router.
Every model checks its answers against references verified on that stack
when it loads; see
[Choose a model](../model-runtime/get-started/choose-a-model.md#hardware).

A routing recipe exported or served with `--platform rocm` places its decision
model on `rocm:0`: the recipe's GPU default. Bind its models to an existing
OpenAI-compatible backend, for example one attached to `vllm-sr-network` with
network alias `vllm` at `http://vllm:8000`, and verify a direct request to each
served name before routing. Reserve enough memory and compute for the Router
alongside the generation backend; use `VLLM_SR_AMD_ROUTER_VISIBLE_DEVICES` when
selecting a Router GPU. The deployment's device index `0` refers to its visible
GPU. The [Vela AMD recipe](https://github.com/vllm-project/semantic-router/blob/v0.5.0/config/recipes/vela-amd/README.md)
of v0.5 placed the Vela decision and embedding models on the GPU the same way.

```bash
vllm-sr recipe export software-engineering --platform rocm --output config.yaml
vllm-sr config validate --config config.yaml
vllm-sr serve --platform rocm --config config.yaml
```

The platform flag selects the image and device access. Each deployment's
`device` decides where its model runs; explicit CPU choices remain CPU
choices. The first start downloads the models; the CLI waits up to 1,800
seconds by default, and `--startup-timeout SECONDS` sets a longer bounded wait.
A timeout leaves the owned containers available for logs and readiness
inspection.

Once `/ready` succeeds, inspect the real signals and their timings:

```bash
curl --fail http://localhost:8080/ready
curl --fail 'http://localhost:8080/api/v1/routing/preview?trace=true' \
  -H 'Content-Type: application/json' \
  -d '{"model":"vllm-sr/software-engineering","text":"Debug this Python program and fix its error."}' \
  | jq '{decision_result, signal_confidences, signal_values, signal_errors, metrics, eval_trace}'
```

Preview does not execute retrieval or generation. Follow the
[RAG sources](../tutorials/plugin/context.md#rag-sources) guide to index
documents and test RAG through a real chat request using the recipe's model
name.

### Longer inputs

The decision model reads up to its own input limit on ROCm: 32,768 tokens per
decision for vela3-fast, and up to 262,144 for the larger Vela 3.0 sizes.
Short requests stay fast because nothing is padded to a fixed size. To run
the decision model on the GPU, declare `primary` there:

```yaml
global:
  model_catalog:
    deployments:
      primary:
        provider: model_runtime
        artifact: vllm-sr/vela3-lite
        device: rocm:0
```

The jailbreak, safety, PII and hallucination questions read the whole input,
in windows; the others read what fits the model's input. The limit applies to
the decision model only; it does not shorten the chat request or change the
generation model's context window. See
[Long inputs](../system-one/deploy/performance#long-inputs).

Earlier releases selected fixed ONNX Runtime graphs (`head:
onnx/model_rocm_32k.onnx`) and MIGraphX compilation caches here.
`vllm-sr config migrate` removes those settings; see
[Migrate from the native bindings](../model-runtime/deploy/migrate.md).

### Reduce allocator fragmentation for long Decision 3.0 inputs

For a standalone [d3-ultra model runtime](../model-runtime/supported-models/decision-3/d3-ultra.md)
on PyTorch 2.12 with ROCm 7.2, opt in to expandable allocator segments before
starting the model runtime:

```bash
PYTORCH_HIP_ALLOC_CONF=expandable_segments:True \
  vllm-srun serve vllm-sr/d3-ultra --device rocm:0 --port 8100
```

When running in a container, pass the variable to the container that runs
`vllm-srun`. Expandable segments let the PyTorch caching allocator grow a
segment by mapping physical GPU memory as needed. This can reduce the
amount of VRAM held in gaps between live allocations.
See the [PyTorch 2.12 ROCm notes](https://pytorch.org/blog/pytorch-2-12-release-blog/).

A single AMD Instinct MI300X running BF16 d3-ultra at 130,962 input tokens
gave these medians across three sequential requests after one warmup per
setting:

| Allocator setting | PyTorch allocated peak | PyTorch reserved peak | Device VRAM sampled peak |
| --- | ---: | ---: | ---: |
| Default | 73.89 GiB | 86.65 GiB | 88.37 GiB |
| Expandable segments | 73.88 GiB | 75.25 GiB | 77.17 GiB |

The measurement sampled the device's VRAM usage approximately every 20 ms
and recorded PyTorch allocator peaks separately. Choice labels and scores
matched for all three inputs. Size deployments using the peaks measured with
their own model precision, input lengths, and concurrency.

## Compare with the 98x paper setup

The [98x routing paper](https://arxiv.org/abs/2603.12646) benchmarks one
classifier and prompt-compression setup on an AMD Instinct MI300X. The
[Vela AMD recipe](https://github.com/vllm-project/semantic-router/blob/v0.5.0/config/recipes/vela-amd/README.md)
of v0.5, the routing recipes and the reference [`config/config.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/config.yaml)
use different settings, so the paper's latency and memory figures describe that
benchmark rather than these configurations.

| Setting | Paper benchmark | Current setting |
| --- | --- | --- |
| Router models | Three mmBERT-32K classifier sessions (270M parameters, FP16) for domain, jailbreak and PII | Vela AMD recipe: the decision model, vela3-fast, in the model runtime answers those three tasks as System One questions, and the 307M Vela embedding model serves recall |
| Execution | ONNX Runtime ROCm with CK Flash Attention for all three classifiers | PyTorch for ROCm in the model runtime; the request's model work arrives in one bundled call |
| Prompt compression | On, with a 512-token budget | Off by default and in the Vela AMD recipe. The reference config enables it with `max_tokens: 4096` |
| Weights for TextRank, position, TF-IDF and novelty | 0.20, 0.40, 0.35, 0.05 | Reference config: 0.4, 0.2, 0.3, 0.1 |
| Position depth | 0.5 | Reference config: 0.1 |
| Sentences always kept | First 3 and last 2 | Reference config: first 3 and last 2 |
| Classifiers that read compressed text | Domain, jailbreak and PII in the latency tables | Domain reads it. Jailbreak and PII read the full prompt through `skip_signals`, which matches the production setup the paper describes |

The paper's router GPU footprint of under 800 MB covers its three classifier
sessions with compression on. The Vela AMD recipe loads the decision model and the embedding model, so
size Router memory from measurements on your hardware.

To use the paper's 512-token compression profile, add this `context` plugin to
`global.plugins`, or its `compress.signals` block to the one you have there:

```yaml
global:
  plugins:
    - type: context
      configuration:
        enabled: true
        compress:
          signals:
            enabled: true
            profile: default
            max_tokens: 512
            skip_signals: [jailbreak, pii]
```

The `default` profile supplies the paper's weights, position depth and kept
sentences. Explicit weight fields and `position_depth` override the profile, so
remove them if you start from the reference config. Compression shortens only
the text used for signal evaluation. Compare routing results on representative
requests before you change the budget.

## Production checklist

- Pin the Router, vLLM image, and model revision.
- Give the container only the devices, files, and network access it needs.
- Use distinct provider endpoints when the policy depends on real capability or
  cost differences.
- Protect the backend port from untrusted networks.
- Size context, concurrency, and parallelism from measured memory use.
- Monitor backend health, queueing, GPU memory, and routed generation—not only
  Router configuration validation.
