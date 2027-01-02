# Semantic Router Operator

The Operator reconciles a `SemanticRouter` custom resource into Router
configuration, workload, Service, storage, autoscaling, and optional
platform-specific resources. Use it when Kubernetes should own the Router
lifecycle rather than a local CLI or a standalone Helm release.

User-facing installation and day-two operations are documented in the
[Operator guide](../../website/docs/installation/k8s/operator.md) and
[operations guide](../../website/docs/installation/k8s/operator-operations.md).
The generated field reference is
[`website/docs/api/semantic-router-crd.md`](../../website/docs/api/semantic-router-crd.md).
This README is for contributors working on the Operator source.

## Install from this checkout

Requirements:

- a Kubernetes cluster and matching `kubectl` context;
- Go and the container toolchain required by the Makefile;
- permission to install CRDs and cluster-scoped RBAC.

```bash
cd deploy/operator

# Install or update the CRD
make install

# Build and publish the controller image, then deploy it
make docker-build docker-push \
  IMG=registry.example.com/semantic-router-operator:dev
make deploy IMG=registry.example.com/semantic-router-operator:dev
```

Inspect the controller and CRD before creating a Router:

```bash
kubectl get deployments --all-namespaces \
  -l app.kubernetes.io/name=semantic-router-operator
kubectl explain semanticrouter.spec
```

## Choose a sample

The samples are executable CRs, not drop-in production values. Review image
tags, backend names, namespaces, storage classes, credentials, resources, and
model paths before applying one.

| Sample | What it demonstrates |
| --- | --- |
| `vllm.ai_v1alpha1_semanticrouter_simple.yaml` | Small standalone CR with a KServe backend. |
| `vllm.ai_v1alpha1_semanticrouter_gateway.yaml` | Standalone Router plus a user-managed `HTTPRoute` to its listener port 8801. |
| `vllm.ai_v1alpha1_semanticrouter_llamastack.yaml` | Label-based Llama Stack service discovery. |
| `vllm.ai_v1alpha1_semanticrouter_openshift.yaml` | OpenShift-oriented workload and Route settings. |
| `vllm.ai_v1alpha1_semanticrouter_route.yaml` | OpenShift Route creation. |
| `vllm.ai_v1alpha1_semanticrouter_{redis,valkey,milvus,qdrant}_cache.yaml` | External response-cache backend configuration. |
| `vllm.ai_v1alpha1_semanticrouter_hybrid_cache.yaml` | In-memory HNSW with persistent cache storage. |
| `vllm.ai_v1alpha1_semanticrouter_embedding.yaml` | Response cache embedding view. |
| `vllm.ai_v1alpha1_semanticrouter_complexity.yaml` | Complexity signals and conditional routing. |

For example:

```bash
kubectl apply -f \
  deploy/operator/config/samples/vllm.ai_v1alpha1_semanticrouter_simple.yaml
kubectl get semanticrouters
kubectl describe semanticrouter semantic-router-simple
```

The Operator configures external Redis, Valkey, Milvus, Qdrant, KServe, Llama
Stack, and model-serving resources; it does not create those systems unless a
specific reconciler explicitly says otherwise.

## Deployment modes

### Standalone (default)

Without `spec.gateway.existingRef`, the Router runs standalone
(`-gateway=standalone`): it serves the OpenAI-compatible API itself on its
listener `http-8801`, port **8801**, with no Envoy in the Pod, and answers
`/health` and `/ready` there for the Pod's probes. The Service exposes port
8801, the port the Operator's Envoy sidecar served in earlier releases, so
clients and routes keep their target. This is the self-contained mode for a
cluster without a shared Gateway.

The Operator deletes the sidecar's `<name>-envoy-config` ConfigMap that
earlier releases created once the rollout to the standalone Pod completes.

### Existing Gateway

For ordinary Gateway HTTP forwarding, omit `spec.gateway.existingRef` and
apply the Gateway sample's `HTTPRoute`. It targets the standalone Router
Service's `http-8801` port **8801**, which the Router serves. Keep the route
in the Router Service namespace and allow that namespace on the Gateway
listener. Verify `Accepted=True`, `ResolvedRefs=True`, and a real completion
through the Gateway.

With `spec.gateway.existingRef`, the controller resolves the referenced Gateway
and runs the Router in extproc mode (`-gateway=extproc`). The Gateway must then
own the inference data plane: configure its ExtProc integration with the Router
Service's gRPC port (default **50051**) and routes to the real model Services.
The Operator does not create those policies or an `HTTPRoute`. The Router `api`
port (default **8080**) is for management requests, not an inference route
backend.

In extproc mode the Router serves ext_proc on `spec.service.grpc.targetPort`:
the controller passes it as `-port` and uses it for the `grpc` container port
and the probes. A `-port` in `spec.args` must match it; `$(VAR)` references
are read with `spec.env` as the kubelet expands them, and a `-port` the
controller cannot read (from a `valueFrom` variable or one `spec.env` does not
define, or an argument whose flag name comes from one) is trusted to be the
target port. After an argument whose flag name it cannot read, the controller
cannot see `-secure` either, so the startup and readiness probes check TCP. A
port the Router cannot serve, such as its API or metrics port, sets the
`RouterPortConflict` condition and leaves the Pod template unchanged; the
Service, Ingress and Route keep the gateway mode of the running Pods, and a
refused first spec creates none of them.

The `grpc` Service port targets the named `grpc` container port, so old and new
Pods both receive traffic while a port change rolls out. Pods from an Operator
release before this change declare `grpc` on 50051 whatever `-port` they got
through `spec.args`. While such Pods run, the Service targets the port they
serve by number, and new Pods serve that port too: the controller adds
`-port` with it after `spec.args`, which the Router reads last. A port change
waits until those Pods are replaced, with the `ExtProcPortChangeDeferred`
condition set, and then rolls out. When new Pods cannot serve that port, the
Pod template and every other change to it wait instead, reported as not
progressing, and the condition says what to undo: the Router may not read the
added `-port` (for example the whole flag comes from a ConfigMap; set the port
back, with the ConfigMap, until those Pods are replaced), or the new
`spec.args` make it the Router's API or metrics port. Switching between
standalone and extproc while such Pods run is not supported: one Service
target cannot reach both.

Arguments after one whose flag name the controller cannot read may set any
flag, so it leaves port collisions with the API or metrics port to the Router
in that case instead of refusing the spec, and such CRs get TCP startup and
readiness probes (one rollout when the Operator is upgraded).

### OpenShift Route

`spec.openshift.routes.enabled` asks the controller to create an OpenShift
`Route`. Choose `edge`, `passthrough`, or `reencrypt` termination to match the
backend TLS contract. A passthrough or re-encrypt route requires the backend
side of that contract to be configured as well.

## Backend discovery

Each `spec.vllmEndpoints` entry uses one backend type:

| Type | Resolution |
| --- | --- |
| `kserve` | Predictor Service created for an `InferenceService` in the CR namespace. |
| `llamastack` | Service selected by the configured Kubernetes labels. |
| `service` | Explicit Service name, namespace, and port. |

After changing discovery behavior, test missing, ambiguous, and cross-namespace
references as well as the successful path.

## Model deployments and the decision model

`spec.config.model_deployments`, `model_bindings` and `decision_model` become
`global.model_catalog.deployments`, `bindings` and `system.decision_model`.
The Operator decodes the first two strictly against the Router's types, so a
misspelled field fails reconciliation. The decision model must be a
`model_runtime` or `systemone` deployment.

The Operator writes no other system line and no module threshold that the
resource doesn't set. A built-in signal that no binding names follows the
decision model. An unset threshold comes from the deployment that answers the
module: calibrated values for a built-in model, 0.5 for a remote `systemone`
model.

A remote deployment's key never goes in the resource. `auth.api_key_env` names
a `spec.env` variable filled from a Secret:

```yaml
spec:
  env:
    - name: SYSTEMONE_KEY
      valueFrom:
        secretKeyRef: {name: systemone-credentials, key: api-key}
  config:
    model_deployments:
      d3-remote:
        provider: systemone
        endpoint: https://systemone.example.com/v1/systemone
        model: vllm-sr/d3-ultra
        schema: vllm-sr/5.0
        auth: {api_key_env: SYSTEMONE_KEY}
        timeout_ms: 1500
      local-vela: {provider: model_runtime, artifact: vllm-sr/vela3-fast, device: cpu}
    decision_model: {deployment: d3-remote}
    model_bindings:
      pii: local-vela
```

The Operator mounts no Secret into the Router Pod, so `auth.api_key_file` is
not available here.

## Develop and validate

```bash
cd deploy/operator

# Run the controller against the current kubeconfig
make run

# Unit/envtest checks plus generated-code prerequisites
make test

# Regenerate CRD/RBAC and deepcopy code after API changes
make manifests generate
```

From the repository root, use the canonical generated-artifact and integration
checks:

```bash
make generate-crd
(cd deploy/operator && make test)
```

After an API-field change, keep these surfaces aligned:

1. `api/v1alpha1/semanticrouter_types.go`;
2. admission validation and tests;
3. controller translation and tests;
4. CRD bases and bundle manifests;
5. affected samples;
6. the generated website CRD reference.

Do not edit generated CRDs or the generated reference as the only source of a
field change.

## Observe a reconciliation

```bash
kubectl get semanticrouters
kubectl describe semanticrouter <name>
kubectl get events --sort-by=.lastTimestamp
kubectl logs --all-containers \
  -l app.kubernetes.io/name=semantic-router-operator \
  --all-namespaces
```

Read status conditions before inspecting generated pods. They distinguish an
invalid CR, unresolved backend or Gateway, storage failure, and rollout
failure more clearly than pod readiness alone.

For a Router using a `ReadWriteOncePod` model claim, the Operator selects the
Deployment's `Recreate` strategy. The old Pod exits before the replacement can
use the claim, so a single-replica Router is unavailable during the switch.
Limit the Router to one replica with this access mode. The
`ModelStorageConflict` status condition identifies a replica count or HPA
maximum above one. Shared model claims use Kubernetes' default rolling update
strategy.

## Remove a development install

Delete test `SemanticRouter` resources before removing the controller. Remove
the CRD only when no retained custom resources are needed:

```bash
cd deploy/operator
make undeploy
make uninstall
```

PVC and external cache data have independent retention behavior; inspect them
before cleanup.
