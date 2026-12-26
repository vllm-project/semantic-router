---
title: Operate an Operator Deployment
sidebar_label: Kubernetes Operator
description: Monitor, update, scale, and troubleshoot a SemanticRouter managed by the Kubernetes Operator.
---

# Operate an Operator Deployment

This guide covers the day-two tasks for a `SemanticRouter` resource. For
installation and a first deployment, see
[Deploy with the Kubernetes Operator](operator).

## Read reconciliation status

```bash
kubectl get semanticrouter <name> -o wide
kubectl describe semanticrouter <name>
kubectl get semanticrouter <name> -o jsonpath='{.status.conditions}'
```

Use `metadata.generation`, `status.observedGeneration`, status conditions, and
ready replicas together. A running controller does not mean the latest custom
resource generation has been applied successfully.

Each condition refreshed by reconciliation records the custom-resource generation
in its own `observedGeneration`. This identifies the generation reported by that
condition; check the Deployment rollout and ready replicas separately.

Inspect the owned workload when reconciliation stalls:

```bash
kubectl get deployment,pod,service,configmap,pvc \
  -l app.kubernetes.io/instance=<name>
kubectl logs -n semantic-router-operator-system \
  deployment/semantic-router-operator-controller-manager
```

Enabled startup and readiness probes depend on the mode:

- **Standalone** uses HTTP `/ready`.
- **Plaintext `extproc`** uses gRPC health on port `50051`, which waits for an
  active serving configuration; liveness stays a TCP check.
- **`extproc` with `--secure`** in `spec.args` keeps TCP probes, because the
  supported Kubernetes probe API can't check TLS gRPC listeners. Those confirm
  connectivity only, not serving readiness.

## Update safely

1. Export the current custom resource and record the deployed image reference.
2. Review CRD and release notes for schema changes.
3. Apply the new custom resource or Operator version in a non-production
   environment.
4. Wait for the observed generation and ready replicas to converge.
5. Send real requests through every important entrypoint.
6. Roll back the custom resource or image reference if readiness or routing
   regresses.

Pin image tags or digests. Avoid changing the Operator, Router image, routing
policy, model pool, and storage backend in one rollout unless those changes are
intentionally coupled and tested together.

## Restart pods and annotate owned objects

Restart the Router pods without changing the custom resource:

```bash
kubectl rollout restart deployment/<name>
```

The Operator reconciles only the annotations it sets from the custom resource,
and keeps the ones that `kubectl`, a platform controller, or you add:

| Object | Annotations the Operator sets |
| --- | --- |
| ServiceAccount | `spec.serviceAccount.annotations` |
| Pod template | `spec.podAnnotations` and `vllm.ai/config-checksum` |
| Ingress | `spec.ingress.annotations` |

A change to one of these fields reaches the existing object, and a key you
remove from the field is removed from the object.

To tell its own keys from the others, the Operator lists the keys it set in
`vllm.ai/managed-annotations` on the ServiceAccount and the Ingress, and in
`vllm.ai/managed-pod-annotations` on the Deployment. Don't edit these two
annotations. An object created by an Operator release that kept no such list
keeps every annotation it has, so remove by hand a key that you dropped from
the custom resource before the upgrade.

## Scale and availability

Set fixed replicas through `spec.replicas`, or enable the HPA adapter:

```yaml
spec:
  autoscaling:
    enabled: true
    minReplicas: 2
    maxReplicas: 10
    targetCPUUtilizationPercentage: 70
```

Use node affinity, tolerations, topology spread or anti-affinity, and a
separately managed PodDisruptionBudget to match your availability target.
Learning or other replica-local mutable state may require additional design;
do not assume that adding replicas makes every stateful routing feature
consistent.

## Metrics and tracing

The Router exposes Prometheus metrics on the configured metrics Service port
(9190 by default):

```bash
kubectl port-forward service/<name> 9190:9190
curl -sS http://localhost:9190/metrics | head
```

Configure a `ServiceMonitor` or equivalent scraper with the labels used by your
deployment. Enable OpenTelemetry through `spec.config.observability` and send
traces to a collector reachable from the Router namespace. Keep trace sampling
and captured attributes appropriate for the sensitivity of request data.

## Common failures

### Backend discovery fails

For `service` backends, verify the Service name, namespace, port, endpoints, and
network policy. For KServe, verify that the `InferenceService` is ready and its
predictor Service exists. For Llama Stack, inspect the labels on candidate
Services.

```bash
kubectl get service,endpoints -n <backend-namespace>
kubectl describe inferenceservice <name> -n <backend-namespace>
```

When a declared KServe or Llama Stack discovery dependency is unavailable, the
Operator reports a `Degraded` condition and keeps the last successfully
published Router configuration. It retries discovery with controller backoff;
once the dependency is available, the configuration is regenerated.

Inspect the dependency name and discovery condition with:

```bash
kubectl get semanticrouter <name> -n <router-namespace> \
  -o jsonpath='{.status.conditions}'
```

### Gateway mode has no route

The Operator doesn't create an `HTTPRoute`. The route you need depends on
the mode:

- **Ordinary Gateway HTTP forwarding.** Omit `spec.gateway.existingRef`, and
  route `/v1` directly to the standalone Router Service's `http-8801` port
  **8801**; no Envoy sidecar is created. Check that the Gateway allows routes
  from the Router namespace, and that the route reports `Accepted=True` and
  `ResolvedRefs=True`.
- **ExtProc.** If `spec.gateway.existingRef` is set, the Router serves ExtProc
  instead. Check that your Gateway-specific ExtProc policy targets the Router
  Service's gRPC port (default **50051**), and that its model routes target
  the real backend Services.

The Router `api` port (default **8080**) is a management endpoint, and can't
serve inference completions. See the two
[existing Gateway deployment paths](operator#existing-gateway).

```bash
kubectl get gateway -A
kubectl get httproute -A
```

### Pod is in `ImagePullBackOff`

Inspect pod events, confirm that the image exists, and provide an
`imagePullSecret` when the registry requires authentication.

```bash
kubectl describe pod <pod-name>
```

See [Restricted Network Environments](../../troubleshooting/network-tips) for
registry-mirror and cluster-egress guidance.

### PVC remains pending

Check that the requested StorageClass and access mode exist in the cluster and
that the provisioner can satisfy the requested size:

```bash
kubectl get storageclass
kubectl describe pvc <pvc-name>
```

Changing storage settings can affect existing data. Back up durable state and
follow the storage provider's migration procedure before replacing a claim.

### Model artifact download fails

Reference the download token from a Secret, check egress and certificate
configuration, and inspect Router logs. Do not put the token directly in
`spec.env` or a ConfigMap.

## Deletion and data

Before deleting a `SemanticRouter`, identify which state is ephemeral, which is
stored in a PVC, and which is held by external Redis, Valkey, Milvus, Qdrant, or
Postgres services. Deleting the custom resource removes managed Kubernetes
objects according to their ownership and retention policy; it does not
necessarily remove external data stores.

Back up durable data first, and inspect PVC reclaim policies before deleting
claims or namespaces.

## References

- [Deploy with the Kubernetes Operator](operator)
- [SemanticRouter CRD reference](../../api/semantic-router-crd)
- [API and Observability](../../tutorials/global/api-and-observability)
- [Upgrade and Rollback](../upgrade-rollback)
