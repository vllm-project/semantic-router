---
sidebar_position: 3
sidebar_label: Kubernetes Operator
title: Deploy with the Kubernetes Operator
description: Install the Semantic Router Operator, connect model services, and create a first Router deployment.
---

# Deploy with the Kubernetes Operator

The Semantic Router Operator reconciles `SemanticRouter` custom resources into
Router workloads, Services, configuration, storage, and optional platform
integrations. Use it when Kubernetes should own the Router lifecycle and model
backends are already exposed as Kubernetes services, KServe
`InferenceService`s, or Llama Stack services.

The Operator does not deploy model servers. It discovers or references them and
generates the request backends (`providers.models`) the Router uses.

## What the Operator manages

- Router Deployment and Service
- canonical Router configuration generated from the custom resource
- optional persistent model storage
- probes, resources, scheduling, autoscaling, and ingress settings
- OpenShift security defaults and optional Route creation
- standalone mode, where the Router serves its own listener, or integration with an existing Gateway

For the top-level field families and links to the installed schema, see the
[SemanticRouter CRD reference](../../api/semantic-router-crd).

## Prerequisites

- a supported Kubernetes or OpenShift cluster
- `kubectl` or `oc` configured for the target cluster
- Git, GNU Make, and Go 1.25 or newer for the source-based install below
- permission to install CRDs and cluster-scoped RBAC
- at least one reachable OpenAI-compatible model service

## Install the Operator

### Kubernetes with Kustomize

```bash
git clone https://github.com/vllm-project/semantic-router.git
cd semantic-router/deploy/operator

make install
make deploy IMG=ghcr.io/vllm-project/semantic-router/operator:latest
```

Verify the controller:

```bash
kubectl get pods -n semantic-router-operator-system
kubectl logs -n semantic-router-operator-system \
  deployment/semantic-router-operator-controller-manager
```

Pin a released image tag or digest for a controlled environment rather than
using `latest`.

### OpenShift with OLM

Use the Kustomize flow above when deploying the controller directly on
OpenShift. The reconciler detects OpenShift and applies its platform-specific
workload defaults.

For an Operator Lifecycle Manager installation, first publish or select an OLM
catalog that contains the Semantic Router bundle, then create the
`CatalogSource`, `OperatorGroup`, and `Subscription` required by your cluster.
The repository's `make openshift-deploy` target creates only the namespace,
OperatorGroup, and Subscription; it assumes a `semantic-router-catalog`
CatalogSource already exists in `openshift-marketplace`. It is therefore a
maintainer convenience target, not a standalone installation command.

## Create a first Router

This example binds an existing Service named `model-server` in the same
namespace. The Operator creates the provider model and model card and uses the
first discovered model as the default.

```yaml
apiVersion: vllm.ai/v1alpha1
kind: SemanticRouter
metadata:
  name: my-router
  namespace: default
spec:
  replicas: 1
  vllmEndpoints:
    - name: local-backend
      model: local/model
      backend:
        type: service
        service:
          name: model-server
          port: 8000
  resources:
    requests:
      cpu: 500m
      memory: 1Gi
    limits:
      cpu: "2"
      memory: 4Gi
```

Apply and wait for readiness:

```bash
kubectl apply -f my-router.yaml
kubectl get semanticrouter my-router -w
kubectl get deployment,service \
  -l app.kubernetes.io/instance=my-router
```

Send a direct request with the concrete model name, or add canonical recipes
under `spec.config.recipes` to expose automatic or policy-driven behavior.

## Add routing policy

`spec.config.recipes` accepts canonical recipes; the fields of the recipe named
`default` replace the Operator's default recipe's. `spec.config.entrypoints`
and `spec.config.plugins` accept canonical `entrypoints` and `global.plugins`,
and `spec.config.models` states the facts of a discovered model by name. The
example below adds a catch-all decision over the discovered model:

```yaml
spec:
  config:
    models:
      - name: local/model
        capabilities: [chat]
    recipes:
      - name: default
        strategy: priority
        decisions:
          - name: default-route
            description: Route unmatched requests to the discovered local model.
            priority: 1
            rules:
              operator: AND
              conditions: []
            modelRefs:
              - model: local/model
```

`spec.config.routing` is removed; a resource that sets it is refused.

The remaining `spec.config` fields are Operator adapters for shared Router
settings such as the response cache, reasoning effort, API and observability. They are translated into canonical `global` and provider
sections. Consult the CRD reference rather than copying fields from a local
`config.yaml` into arbitrary CR paths.

## Backend discovery

Each `spec.vllmEndpoints[]` entry declares one logical model and one way to
resolve its backend:

| `backend.type` | Use when | Required fields |
|----------------|----------|-----------------|
| `service` | An OpenAI-compatible Kubernetes Service already exists | `service.name`, `service.port`; optional `service.namespace` |
| `kserve` | KServe owns the model deployment | `inferenceServiceName` |
| `llamastack` | Services should be selected by labels | `discoveryLabels` |

Example for a service in another namespace:

```yaml
spec:
  vllmEndpoints:
    - name: qwen-backend
      model: qwen/assistant
      reasoning:
        family: qwen3
      backend:
        type: service
        service:
          name: qwen-vllm
          namespace: model-serving
          port: 8000
```

The `model` value must match the name served by the provider. The `name` value
identifies the generated backend reference. Optional LoRA declarations become
entries under the generated routing model card.

## Deployment modes

### Standalone

With no `spec.gateway`, the Router runs standalone (`-gateway=standalone`): it
serves the OpenAI-compatible API itself on its listener `http-8801`, port
**8801**, routes each request and forwards it to the selected backend. No Envoy
runs in the Pod. The Pod's probes check `/ready` and `/health` on that
listener, and the Service exposes it as port 8801 (`http-8801`).

This mode is appropriate when the Router should be self-contained and the
cluster does not already provide a compatible gateway.

Operator releases before standalone mode ran an Envoy sidecar here and served
the same Service port 8801. After an Operator upgrade the Router serves that
port itself, and the Operator deletes the sidecar's `<name>-envoy-config`
ConfigMap once the rollout completes.

### Existing Gateway

There are two distinct ways to attach an existing Gateway.

#### Forward HTTP to the standalone Router

For a Gateway API controller that forwards HTTP, keep the Router in standalone
mode: **omit `spec.gateway.existingRef`**. The Router's inference listener is
Service port **8801** (`http-8801`). Create an `HTTPRoute` targeting that
port:

```yaml
apiVersion: gateway.networking.k8s.io/v1
kind: HTTPRoute
metadata:
  name: my-router
  namespace: default
spec:
  parentRefs:
    - name: shared-gateway
      namespace: gateway-system
  rules:
    - matches:
        - path:
            type: PathPrefix
            value: /v1
      backendRefs:
        - name: my-router
          port: 8801
      timeouts:
        request: 300s
        backendRequest: 300s
```

The referenced Gateway listener must allow routes from the Router namespace
through `allowedRoutes.namespaces`. The route and Router Service above share a
namespace; moving the backend Service to another namespace also requires a
`ReferenceGrant`. Configure the Gateway's hostname, TLS and authentication for
your deployment. The Operator does not create an `HTTPRoute`; you own this
route's lifecycle.

The traffic path is Gateway → Router Service `http-8801` → Router → selected
model backend. The `api` port (8080 by default) serves Router management
requests and must not be used as the inference route's backend.

A complete Router and route example is available in
[`vllm.ai_v1alpha1_semanticrouter_gateway.yaml`](https://github.com/vllm-project/semantic-router/blob/main/deploy/operator/config/samples/vllm.ai_v1alpha1_semanticrouter_gateway.yaml).
After adapting its existing Gateway and model Service names, apply both
resources and check route acceptance before sending a real completion. These
commands use that sample's resource names and namespace:

```bash
kubectl -n vllm-serving get httproute semantic-router-gateway -o yaml
kubectl -n vllm-serving get service semantic-router-gateway -o jsonpath='{.spec.ports}'
kubectl -n vllm-serving port-forward service/semantic-router-gateway 8801:8801
# In another terminal, verify the same request through this local data plane.
curl --fail-with-body http://localhost:8801/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local/model","messages":[{"role":"user","content":"Hello"}]}'
```

Then send the request through your Gateway URL. Its `HTTPRoute` parent status
must report `Accepted=True` and `ResolvedRefs=True`; an accepted route alone
does not prove backend inference succeeds.

#### Let the existing Gateway invoke ExtProc

Use `spec.gateway.existingRef` only when the existing Gateway will own the
inference data plane and has the gateway-specific integration configured:

```yaml
spec:
  gateway:
    existingRef:
      name: shared-gateway
      namespace: gateway-system
```

This mode verifies the Gateway exists and runs the Router in extproc mode
(`-gateway=extproc`). You must configure the Gateway's ExtProc policy to call
the Router Service's **gRPC port 50051** (or your configured
`service.grpc.port`), plus routes to the actual model backends that honor the
Router's selection. Referencing a Gateway alone does not install those policies
or routes. Follow the matching
[Kubernetes Gateway integration guide](gateways) for its processing modes and
backend selection contract. Do not point an inference `HTTPRoute` at the Router
management API; it does not implement `/v1/chat/completions`.

When that ExtProc policy sends request bodies in `STREAMED` or
`FullDuplexStreamed` mode, also set `spec.config.streamed_body.enabled: true`,
as described in [Streamed ExtProc](streamed-extproc).

### OpenShift Route

On OpenShift, the Operator can create a Route:

```yaml
spec:
  openshift:
    routes:
      enabled: true
      tls:
        termination: edge
        insecureEdgeTerminationPolicy: Redirect
```

Omit the hostname to let OpenShift allocate one, or provide a hostname covered
by your DNS and certificate configuration.

In standalone mode the Route sends clients to the Router's inference listener,
Service port 8801 (`http-8801`), and so does a `spec.ingress` path without
`servicePort`. With `spec.gateway.existingRef` the Router serves no HTTP
inference port, so send clients through that Gateway.

## Secrets

Use Kubernetes Secrets for provider, registry, and model-download credentials.
Reference them from `spec.env` rather than placing literal values in the custom
resource:

```yaml
spec:
  env:
    - name: HF_TOKEN
      valueFrom:
        secretKeyRef:
          name: model-download-credentials
          key: token
```

Apply least-privilege RBAC and restrict who can read the generated ConfigMaps,
Secrets, logs, and custom resources. See
[Security Hardening](../security-hardening).

## Model download without direct hub access

The Router downloads its models inside the Router pod at startup and reads the
endpoint from `HF_ENDPOINT`. A cluster that cannot reach the model hub directly
must point that endpoint at an approved mirror.

A chart release sets it from one value, which renders the single `HF_ENDPOINT`
entry on the Router pod. The value is empty by default: the Router then keeps
its own `https://huggingface.co` default and the chart renders no variable, so
an existing release that sets `HF_ENDPOINT` through `env` or `extraEnv` keeps
working:

```yaml
modelDownload:
  hfEndpoint: https://your-approved-hugging-face-mirror.example
```

For an existing release, edit its complete override values file (the same file
used to manage the release), keeping settings such as the image registry and
gateway. Remove any legacy `HF_ENDPOINT` entry from `env` and `extraEnv` before
adding the value above. If the original overrides are unavailable, retrieve
the current user-supplied values with `helm get values my-router -n <namespace> -o yaml`
and keep them in a private local file. Use the complete, migrated file for the
upgrade, not just a new `--set` or `--reuse-values`:

```bash
helm upgrade --install my-router deploy/helm/semantic-router \
  --namespace vllm-semantic-router-system \
  -f router-values.yaml
```

Use the release's actual namespace and render the chart with the same values
file before upgrading. Once `modelDownload.hfEndpoint` is set, do not also add
`HF_ENDPOINT` to `env` or `extraEnv`: the chart rejects the release so a pod
never carries two entries for the same name. When using `vllm-sr serve --target
kubernetes`, a nonempty value in the Helm profile takes precedence over an
automatically inherited host `HF_ENDPOINT`.

An Operator-managed Router takes the same setting through the custom resource,
where `spec.env` is the Router container environment and no chart value applies:

```yaml
spec:
  env:
    - name: HF_ENDPOINT
      value: https://your-approved-hugging-face-mirror.example
```

Without a reachable endpoint the model step fails at startup
(`ensure models are downloaded: failed to download 1 out of 1 models`) and the
release stays `not ready`.

## Verify the deployment

```bash
kubectl get semanticrouter my-router -o wide
kubectl describe semanticrouter my-router
kubectl get pods,service,pvc \
  -l app.kubernetes.io/instance=my-router
kubectl logs deployment/my-router -c semantic-router
```

Check both reconciliation and data-plane behavior:

1. the custom resource's observed generation matches its generation;
2. the expected replicas are ready;
3. every discovered backend exists and serves the configured model name; and
4. a real completion succeeds through the Service or Gateway.

## Next

- [Operate an Operator deployment](operator-operations)
- [SemanticRouter CRD reference](../../api/semantic-router-crd)
- [Configuration Workflows](../configuration-workflows)
- [Kubernetes Gateway API](gateway-api-inference-extension)
- [Storage options](../storage-overview)
