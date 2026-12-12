---
title: Choose a Deployment
description: Choose a Docker, Kubernetes, or hardware-specific path for deploying vLLM Semantic Router.
---

# Choose a Deployment

Choose two things independently:

1. where Semantic Router runs; and
2. where the model backends run.

Chat provider models run behind reachable endpoints on the same host, in a
cluster, or at a hosted API. vLLM-SR does not provision those generation
backends. Its own decision and embedding models use managed or attached
[model-runtime deployments](../model-runtime/deploy/connect-the-router.md).
For decision serving without Chat backends, start in
[Engine mode](../model-runtime/get-started/quickstart.md).

## Choose the Router topology

| Need | Recommended path | Start here |
| --- | --- | --- |
| Evaluate locally or run on one host | Docker stack managed by the CLI | [Deploy with Docker](./docker.md) |
| Deploy a complete canonical config through GitOps | Helm | [CLI and Helm workflow](./configuration-workflows.md#helm) |
| Let Kubernetes reconcile Router resources and discovery | Kubernetes Operator | [Kubernetes Operator](./k8s/operator.md) |
| Attach routing policy to an existing gateway | Gateway integration | [Gateways](./k8s/gateways.md) |
| Let another platform own model replicas and scheduling | Inference-platform integration | [Inference Platforms](./k8s/inference-platforms.md) |

Gateway and inference-platform integrations do not replace Router policy. They
connect semantic model selection to infrastructure that owns traffic or model
lifecycle.

On Docker and Kubernetes alike, the Router serves clients itself by default.
[Gateway Modes](./gateway-modes.md) explains when to put an Envoy-based gateway in
front of it instead.

Before committing to a path, check its project-maintained status, recurring
test evidence, and external ownership boundary in the
[Deployment Support](./support-matrix.md). The responsibilities and versioning
rules every path follows are defined in
[Deployment Architecture](./deployment-architecture.md).

## Choose the model backend

| Backend situation | Start here |
| --- | --- |
| You already have a reachable model or provider endpoint | [Protocol Compatibility](./protocol-compatibility.md), then [Backend Target Compatibility](./backend-target-compatibility.md) |
| You want a small local model for evaluation | [Local model with Ollama](./ollama.md) |
| You want to serve models on AMD Instinct | [AMD ROCm](./amd-rocm.md) |
| You want to serve models or accelerate Router-side models on NVIDIA | [NVIDIA CUDA](./nvidia-cuda.md) |
| A Kubernetes platform owns model deployment and replicas | [Inference Platforms](./k8s/inference-platforms.md) |

Hardware is an overlay, not a separate Router topology. A GPU-backed model
server can connect to either a Docker or Kubernetes Router deployment. Keep the
Router on CPU unless measurements show that its decision model or embeddings
benefit from GPU acceleration.

Test a model endpoint directly before sending traffic through the Router. A
configured URL is not proof that the backend implements the selected wire
protocol or supports the recipe's context, modality, and tool requirements.

## Before production

Before exposing a deployment:

1. pin the Router, model server, model, and integration versions together;
2. validate buffered, streaming, failure, and rollback behavior through the
   actual data plane;
3. move credentials into a secret manager; and
4. review [Configuration](./configuration.md),
   [Security Hardening](./security-hardening.md),
   [Data and Storage](./storage-overview.md), and
   [Upgrade and Rollback](./upgrade-rollback.md).
