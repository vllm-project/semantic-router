---
title: Upgrade and Rollback
description: Upgrade, pin and roll back each release surface of vLLM Semantic Router in a production environment.
sidebar_position: 10
---

# Upgrade and Rollback

This runbook covers how to upgrade, pin, and roll back each release surface of
the vLLM Semantic Router in a production environment.

---

## Release Channels

| Channel | Tag pattern | Updated on | Use case |
|---------|-------------|------------|----------|
| **Versioned** | `v0.5.0` / `0.5.0` | Tagged releases only | Production release identifier; verify and pin a digest where immutability is required |
| **Nightly** | `nightly-YYYYMMDD` | Daily, from the newest `main` commit that passes full qualification | Pre-release testing |
| **Latest** | `latest` | `main` merges (the newest, when several land together) + releases | Development only |

:::tip Recommendation
Use a **versioned** release in production, then record the resolved artifact
digest. A tag is a readable release identifier; only a verified digest is an
immutable reference. Find published releases on the [GitHub Releases
page](https://github.com/vllm-project/semantic-router/releases).
:::

---

## Prerequisites

- `helm` ≥ 3.14 when using `--reset-then-reuse-values`
- `kubectl` configured for your target cluster
- `pip` ≥ 22 (for Python CLI)
- `docker` or `podman` (for direct image operations)

---

## 1. Checking Your Current Version

### Helm release

```bash
helm list -n vllm-semantic-router-system
helm history semantic-router -n vllm-semantic-router-system
```

The `CHART` column shows the chart version (e.g. `semantic-router-0.2.0`) and
`APP VERSION` shows the image tag that chart deployed.

### Running container image

```bash
# Get the image tag currently used by the Router deployment
kubectl get deployment -n vllm-semantic-router-system \
  -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.spec.template.spec.containers[0].image}{"\n"}{end}'
```

### Python CLI

```bash
vllm-sr --version
pip show vllm-sr
```

---

## 2. Upgrading

### 2a. Helm chart upgrade

Always upgrade to a specific version. Never rely on `latest` in production.

```bash
# Pull the chart metadata first (optional but useful to verify it exists)
helm show chart oci://ghcr.io/vllm-project/charts/semantic-router --version 0.5.0

# Upgrade to a specific version
# --reset-then-reuse-values (Helm ≥ 3.14) resets to the new chart's defaults
# first, then re-applies your previous overrides on top. Review the resulting
# manifests because renamed or incompatible values still require migration.
helm upgrade semantic-router \
  oci://ghcr.io/vllm-project/charts/semantic-router \
  --version 0.5.0 \
  --namespace vllm-semantic-router-system \
  --reset-then-reuse-values \
  --wait \
  --timeout 10m
```

From a source checkout, `make helm-upgrade-version CHART_VERSION=0.5.0`
uses the same versioned chart with the configured cluster context.

:::caution Review values before every chart upgrade

- `--reuse-values` skips new chart defaults, and can break when a release adds
  required values.
- `--reset-then-reuse-values` (Helm ≥ 3.14) starts from the new defaults, but
  can't migrate renamed, removed or incompatible values.
- On Helm < 3.14, supply a reviewed values file explicitly with
  `-f your-values.yaml`.

Either way, read the release notes and render or diff the proposed manifests
before applying them.
:::

:::warning The chart serves standalone mode by default
From the first release with standalone mode
([#4623](https://github.com/vllm-project/semantic-router/issues/4623)), the
chart sets `gateway.mode: standalone`: the Router serves the OpenAI-compatible
API on its own listeners and no longer serves ext_proc on port 50051.

- **Gateways that call ext_proc.** If Envoy Gateway, Agent Router, Istio,
  KServe, llm-d or another gateway calls the Router over ext_proc, add
  `--set gateway.mode=extproc` (or `gateway: {mode: extproc}` in your values
  file) to the upgrade.
- **Configuration from chart 0.4.0.** The `0.5.0` Router cannot load a live
  `version: v0.3` configuration. Save the live ConfigMap's `config.yaml`, run
  `vllm-sr config migrate` in the intended gateway mode, then supply the
  migrated document under `configOverride` with a new
  `configMap.applyValuesRevision`. The upgrade refuses the legacy schema
  version before changing Kubernetes resources.
- **The old default listeners.** An upgrade whose live config still has the
  old default listeners `grpc-50051` and `http-8080` fails to render in
  standalone mode, before anything changes.
- **Rollback.** `helm rollback` restores the previous release and its mode.
:::

Verify after upgrade:

```bash
helm status semantic-router -n vllm-semantic-router-system
kubectl rollout status deployment/semantic-router -n vllm-semantic-router-system
```

### 2b. Docker image upgrade (non-Helm deployments)

Find the latest version on the [GitHub Releases page](https://github.com/vllm-project/semantic-router/releases), then:

```bash
# Pull by version tag (substitute podman for docker if using podman)
docker pull ghcr.io/vllm-project/semantic-router/vllm-sr:v0.5.0

# Read the multi-architecture index digest, not a platform-specific manifest.
DIGEST=$(docker buildx imagetools inspect \
  ghcr.io/vllm-project/semantic-router/vllm-sr:v0.5.0 \
  --format '{{.Manifest.Digest}}')
echo "Use digest: ${DIGEST}"
```

From a source checkout, `make docker-pull-release DOCKER_TAG=v0.5.0`
pulls the full set of production release images.

For Kubernetes manifests, pin to the digest, not the tag:

```yaml
image: ghcr.io/vllm-project/semantic-router/vllm-sr@sha256:<digest>
```

Published versioned images for a full release:

| Image | Typical owner |
|-------|---------------|
| `ghcr.io/vllm-project/semantic-router/vllm-sr:v0.5.0` | Router image for `vllm-sr serve`, Helm and the Operator (CPU) |
| `ghcr.io/vllm-project/semantic-router/vllm-sr-cuda:v0.5.0` | The Router image for NVIDIA GPUs |
| `ghcr.io/vllm-project/semantic-router/vllm-sr-rocm:v0.5.0` | The Router image for AMD GPUs |
| `ghcr.io/vllm-project/semantic-router/dashboard:v0.5.0` | Dashboard backend/frontend image |
| `ghcr.io/vllm-project/semantic-router/operator:v0.5.0` | Kubernetes operator image |
| `ghcr.io/vllm-project/semantic-router/operator-bundle:v0.5.0` | Operator bundle image |

Image repositories do not necessarily publish identical release channels.

Releases up to v0.4.0 also published `extproc` and `extproc-rocm`, the
Kubernetes Router images. From the first release with standalone mode one
image family serves every launcher; for that release `vllm-sr` is also
published as `extproc` and `vllm-sr-rocm` as `extproc-rocm`, with the same
digests, so pinned manifests keep working while you move them to `vllm-sr`.
Verify the exact tag or digest in GHCR before adding a platform-specific image
to a production manifest.

### 2c. Python CLI upgrade

```bash
pip install --upgrade vllm-sr==0.5.0
vllm-sr --version    # verify
```

To upgrade to the latest stable release:

```bash
pip install --upgrade vllm-sr
```

#### Fleet Simulator is removed

The Fleet Simulator (`vllm-sr-sim`) is no longer part of Semantic Router:
releases publish neither its package nor its image, and the CLI never starts
it. Installed copies keep working as they are. If an earlier `vllm-sr serve`
started its sidecar automatically, remove that container once (substitute
`podman` if that was the runtime used):

```bash
docker container inspect vllm-sr-sim-container \
  --format '{{.Name}}\t{{.Config.Image}}\t{{.State.Status}}'
docker stop vllm-sr-sim-container
docker rm vllm-sr-sim-container
```

#### The built-in recipes are the routing recipes {#built-in-recipes}

Earlier releases bundled the five MoM V1 models (`vllm-sr/mom-v1-blend`,
`-lite`, `-flash`, `-ultra` and `-vault`) and the standalone recipes under
`config/recipes/` (accuracy, agent, amd-ai-pc, balance, feedback, knowledge,
multi-objective, privacy, standalone-greetings and vela-amd). This release
replaces both with the routing recipes: one agent-native recipe per scenario,
its models as levels that a recommendation style fills.
[recipes.vllm-sr.ai](https://recipes.vllm-sr.ai) lists them with their models,
styles and supported harnesses.

What a previous release accepted and this one refuses, each time naming the
replacement:

- a config whose model names a MoM V1 model with `catalog:`, and a request for one;
- `vllm-sr recipe builtin export mom-v1`, and `vllm-sr serve --recipe` or
  `vllm-sr recipe export` with a MoM V1 name;
- `vllm-sr recipe builtin init`, which bound a bundle's decisions to your
  models. Start a recipe with `vllm-sr serve --recipe <id>` and set up its
  models in the Dashboard, or write its config with
  `vllm-sr recipe export <id>` for configuration as code.

Choose a routing recipe by the work it serves. The old models' goals
(balanced, fast, cheap, accurate, private) don't map one to one onto them:

| Routing recipe | Model name | For |
| --- | --- | --- |
| [Software Engineering](https://recipes.vllm-sr.ai/r/software-engineering) | `vllm-sr/software-engineering` | Coding agents and developer chat: strong models plan and review, a general model implements, quick questions stay cheap. |
| [Research](https://recipes.vllm-sr.ai/r/research) | `vllm-sr/research` | Papers, experiments and ML engineering: a strong model designs experiments and judges results, a general model writes the code. |
| [Business](https://recipes.vllm-sr.ai/r/business) | `vllm-sr/business` | Finance, legal, HR and administration, cost first: closes, contracts and policies reasoned out, letters kept cheap. |
| [Hardware Engineering](https://recipes.vllm-sr.ai/r/hardware-engineering) | `vllm-sr/hardware-engineering` | Chip design and verification: plans and design reviews on a strong model, RTL edits and log triage kept cheap. |
| [IT](https://recipes.vllm-sr.ai/r/information-technology) | `vllm-sr/information-technology` | Infrastructure and service desk: rollouts and root causes on a strong model, scripts and tickets kept cheap. |
| [Operations](https://recipes.vllm-sr.ai/r/operations) | `vllm-sr/operations` | Manufacturing and supply chain: plans and spreadsheet models on a strong model, requests and reports kept cheap. |
| [Sales & Marketing](https://recipes.vllm-sr.ai/r/sales-marketing) | `vllm-sr/sales-marketing` | Proposals, campaigns, copy and customer email, cost first: drafts stay cheap, a rejected draft moves up. |
| [Solutions & Field](https://recipes.vllm-sr.ai/r/solutions) | `vllm-sr/solutions` | Solution architects and field engineers: reference designs on a strong model, customer answers and deployment steps kept cheap. |
| [Private Assistant](https://recipes.vllm-sr.ai/r/private-assistant) | `vllm-sr/private-assistant` | Personal AI and on-prem teams: everyday and private work stays on the local levels, and only hard or failed work climbs to the strong ones, local or in the cloud. |

The previous recipes stay readable at the
[v0.5.0 tag](https://github.com/vllm-project/semantic-router/tree/v0.5.0/config/recipes).
To keep serving one unchanged, pin `vllm-sr==0.5.0`. A standalone recipe's
`config.yaml` names its own models rather than a catalog virtual model; validate
it with `vllm-sr config validate` before serving it with this release.

---

## 3. Rollback

### 3a. Helm rollback (fastest path)

Helm stores the release values and manifests for each revision. A rollback
creates a new rollout; nodes may still need to pull an older image, so wait for
workload readiness before treating it as complete.

When `vllm-sr serve --target kubernetes` rotates a CLI-managed credential Secret, it
keeps the Secret while a retained Helm revision references it. Later CLI
upgrades can remove managed revisions once Helm history and live Deployments
no longer reference them. The credentials must still be valid with the provider
for a rollback to restore traffic.

The shared legacy `vllm-sr-env-secrets` Secret may remain after migration.
Before removing it manually, check live workloads and retained Helm revision
manifests for references across releases in the namespace.

Before rolling back, inspect the target revision with `helm get manifest` and
`--revision`. For each required credential Secret in the Deployment's `secretRef`
or `secretKeyRef` entries, confirm it exists in the Deployment's namespace with
`kubectl get secret` and `-o name`. Restore any missing Secret with its required
credentials before running `helm rollback`.

```bash
# View history
helm history semantic-router -n vllm-semantic-router-system

# Roll back to the previous revision
helm rollback semantic-router -n vllm-semantic-router-system --wait

# Roll back to a specific revision number (e.g. revision 3)
helm rollback semantic-router 3 -n vllm-semantic-router-system --wait

# Verify
helm status semantic-router -n vllm-semantic-router-system
kubectl rollout status deployment/semantic-router -n vllm-semantic-router-system
```

If Helm history is unavailable, install an older chart only with the values
saved and tested for that release:

```bash
helm upgrade semantic-router \
  oci://ghcr.io/vllm-project/charts/semantic-router \
  --version 0.2.0 \
  --namespace vllm-semantic-router-system \
  -f values-0.2.0.yaml \
  --wait
```

### 3b. Docker / Kubernetes manifest rollback

If you are managing Kubernetes manifests directly (without Helm), roll back the
Deployment to the previous revision using the built-in rollout history:

```bash
# View rollout history
kubectl rollout history deployment/semantic-router -n vllm-semantic-router-system

# Undo the last rollout
kubectl rollout undo deployment/semantic-router -n vllm-semantic-router-system

# Undo to a specific revision
kubectl rollout undo deployment/semantic-router \
  --to-revision=3 -n vllm-semantic-router-system

# Verify
kubectl rollout status deployment/semantic-router -n vllm-semantic-router-system
```

If using pinned image digests, update your manifest to the previous image digest
and `kubectl apply`.

### 3c. Python CLI rollback

```bash
pip install vllm-sr==0.2.0
vllm-sr --version
```

---

## 4. Version Pinning Reference

### Helm values file

Create a `values-production.yaml` that explicitly pins both image tags:

```yaml
image:
  tag: "v0.5.0"
  pullPolicy: IfNotPresent
dashboard:
  image:
    tag: "v0.5.0"
```

For immutable images, use a chart version that supports `image.digest` and
`dashboard.image.digest`. Resolve each published image's multi-architecture
index digest as shown in [the image verification
step](#2b-docker-image-upgrade-non-helm-deployments), then replace the tags
with those digests:

```yaml
image:
  digest: "sha256:<router-index-digest>"
dashboard:
  image:
    digest: "sha256:<dashboard-index-digest>"
```

Replace each placeholder with 64 lowercase hexadecimal characters. You can
also put the full `repository@sha256:<64 lowercase hex characters>` reference
directly in `image.repository` or `dashboard.image.repository`, as with the
Operator. Use only one of a repository digest, a separate digest field, or an
explicit tag for each image. The chart renders `repository@sha256:...` when a
digest is set. If the Dashboard is disabled, its image is not deployed.

Then deploy with:

```bash
helm upgrade semantic-router \
  oci://ghcr.io/vllm-project/charts/semantic-router \
  --version 0.5.0 \
  -f values-production.yaml \
  --namespace vllm-semantic-router-system
```

Use a released chart version that contains these digest values before deploying
the digest example. `helm rollback` restores the image references saved in the
target release revision; verify both Deployment images after rollback.

---

## 5. Nightly Builds

Nightly images use `nightly-YYYYMMDD`, and nightly chart versions use
`0.0.0-nightly.YYYYMMDD`:

- **Daily qualification.** Every day at 02:00 UTC, the newest `main` commit is
  qualified with the complete CPU suite and, if it passes, published under
  that day's date. A day without new commits, or whose commit fails, publishes
  no new date.
- **A published date never changes.** Another qualification on the same date
  publishes nothing, and its commit appears under a later date, so the images
  and chart you pinned stay the ones you tested.
- **Pre-release only.** Nightlies are for pre-release testing, and older
  dates may no longer be kept.

Discover an available date before pinning it:

```bash
# Requires the oras CLI. Inspect both repositories because image and chart
# retention can differ.
oras repo tags ghcr.io/vllm-project/semantic-router/vllm-sr \
  | grep -E '^nightly-[0-9]{8}$' | sort -V | tail
oras repo tags ghcr.io/vllm-project/charts/semantic-router \
  | grep -E '^0\.0\.0-nightly\.[0-9]{8}$' | sort -V | tail
```

Choose a date that exists in both lists, then verify the exact artifacts before
deploying them:

```bash
export NIGHTLY_DATE=<available-YYYYMMDD>

docker pull \
  "ghcr.io/vllm-project/semantic-router/vllm-sr:nightly-${NIGHTLY_DATE}"

helm show chart oci://ghcr.io/vllm-project/charts/semantic-router \
  --version "0.0.0-nightly.${NIGHTLY_DATE}"

helm install semantic-router \
  oci://ghcr.io/vllm-project/charts/semantic-router \
  --version "0.0.0-nightly.${NIGHTLY_DATE}" \
  --namespace vllm-semantic-router-system --create-namespace
```

Nightly builds are not automatically promoted to a versioned release. Use them
for pre-release validation, not as an unpinned production channel.

---

## 6. Troubleshooting

### Helm: `Error: chart not found`

```bash
# List available versions in the OCI registry (requires oras CLI)
oras repo tags ghcr.io/vllm-project/charts/semantic-router

# Verify a specific version exists before installing
helm show chart oci://ghcr.io/vllm-project/charts/semantic-router --version 0.5.0
```

### Helm: release is in a broken state after failed upgrade

```bash
helm rollback semantic-router -n vllm-semantic-router-system --wait
# If rollback also fails due to a bad state, force-reinstall:
helm uninstall semantic-router -n vllm-semantic-router-system
helm install semantic-router \
  oci://ghcr.io/vllm-project/charts/semantic-router \
  --version <last-known-good> \
  -f your-values.yaml \
  --namespace vllm-semantic-router-system --create-namespace
```

### Kubernetes: `ImagePullBackOff` after upgrade

The image tag may not exist yet (release still publishing) or the pull secret
is missing. Check:

```bash
kubectl describe pod -n vllm-semantic-router-system <pod-name>
# Look for "ErrImagePull" and the exact tag that failed
```

If the tag genuinely does not exist, roll back while the release completes:

```bash
helm rollback semantic-router -n vllm-semantic-router-system
```
