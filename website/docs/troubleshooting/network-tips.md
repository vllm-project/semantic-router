---
title: Restricted Network Environments
description: "Run the Router where network access is restricted: find which layer fails, then set mirrors or proxies for images, model downloads and providers."
sidebar_label: Restricted Networks
---

# Restricted Network Environments

Semantic Router may need network access for three different reasons:

1. the container runtime pulls Router, Dashboard and supporting images (plus Envoy for `--gateway extproc`);
2. the model runtime downloads the decision and embedding model artifacts; and
3. routed requests call your configured model providers.

Identify which layer is failing before changing mirrors or proxy settings. A
registry timeout, a Hugging Face timeout, and an unreachable provider endpoint
need different fixes.

## Diagnose the failing layer

Start the stack and inspect its status and component logs:

```bash
vllm-sr serve --config config.yaml
vllm-sr status
vllm-sr logs router
vllm-sr logs envoy  # --gateway extproc only
```

| Symptom | Likely layer |
|---------|--------------|
| Image pull or registry authentication error | Container registry |
| Router starts but waits while loading a model artifact | Hugging Face or local model path |
| The serving stack is ready, but completions return connection errors | Provider endpoint or firewall |
| Kubernetes pod remains in `ImagePullBackOff` | Cluster node registry access |

## Container images

Pre-pull the images from a network that can reach their registries, or mirror
them into a registry available to the deployment environment. For local
development, confirm that every required image exists before using a no-pull
policy:

```bash
vllm-sr serve --config config.yaml --image-pull-policy never
```

`never` does not download missing images; startup fails if an image is absent.
Use `ifnotpresent` when local images should be reused but missing ones may still
be pulled.

For images built by `make vllm-sr-dev`, explicitly select the local tag because
an editable CLI with a stable package version defaults to release images:

```bash
VLLM_SR_IMAGE=ghcr.io/vllm-project/semantic-router/vllm-sr:latest \
  vllm-sr serve --config config.yaml --image-pull-policy never
```

For AMD or NVIDIA builds, select the corresponding `vllm-sr-rocm` or
`vllm-sr-cuda` image and pass `--platform rocm` or `--platform cuda`. Use the
actual tag and registry if you customized the build; see the
[Development Guide](../community/development) for the full local workflow.

When you build the project from source, configure the package manager and
container runtime through your organization's approved proxy or mirror. Avoid
checking regional endpoints, credentials, or local proxy addresses into the
repository.

## Hugging Face downloads

The local CLI forwards `HF_ENDPOINT`, `HF_TOKEN`, `HF_HOME`, and
`HF_HUB_CACHE` to the Router container. Set only the values required by your
environment:

```bash
export HF_ENDPOINT=https://your-approved-hugging-face-mirror.example
export HF_TOKEN=your_token_if_required
vllm-sr serve --config config.yaml
```

Keep tokens in the environment or an external secret manager. The CLI masks
sensitive passthrough values in its logs.

A Kubernetes deployment sets the same endpoint through the chart value
`modelDownload.hfEndpoint`, or through the custom resource's `spec.env` for an
Operator-managed Router; see
[Kubernetes deployment](../installation/k8s/operator#model-download-without-direct-hub-access).

For an offline deployment, download the required artifacts in advance and put
them in the workspace model directory:

- a normal YAML workspace mounts `models/` at `/app/models`;
- a managed Recipe keeps mutable model state under `.vllm-sr/models/` and mounts
  it at the same container path.

Use `/app/models/...` in Router configuration, then verify that the file exists
inside the runtime and that its format matches the selected signal or
embedding implementation.

## Provider endpoints

Provider URLs must be reachable from the Router/Envoy network, not only from
the host shell. Do not use `localhost` for a backend running in another
container or on the host; inside a container, `localhost` refers to that
container itself.

Use one of these patterns:

- a service name on the same container network;
- a host address or host-gateway name reachable from the container runtime;
- a Kubernetes Service DNS name; or
- a routable private or public provider endpoint.

See [Container Connectivity](./container-connectivity) for a step-by-step
endpoint and firewall checklist.

## Kubernetes image pulls

Kubernetes nodes use their own container runtime and do not inherit image cache
or proxy settings from the machine running `kubectl`.

For restricted clusters:

- mirror required images into a registry reachable by every node;
- configure `imagePullSecrets` for authenticated registries;
- use an appropriate pull policy after images are present;
- for development clusters, preload images with the cluster tool's supported
  command; and
- inspect pod events to distinguish DNS, authentication, rate-limit, and
  missing-image errors.

```bash
kubectl describe pod <pod-name> -n <namespace>
kubectl get events -n <namespace> --sort-by=.lastTimestamp
```

## What not to do

- Do not commit API tokens, registry credentials, proxy passwords, or private
  mirror addresses.
- Do not disable TLS verification as a permanent workaround.
- Do not assume a successful host-side `curl` proves container or pod
  reachability.
- Do not replace checked-in Dockerfiles with environment-specific copies;
  carry organization-specific build configuration outside the source tree.

## Related guides

- [Container Connectivity](./container-connectivity)
- [Security Hardening](../installation/security-hardening)
- [Quickstart](/docs/installation)
