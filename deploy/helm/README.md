# Helm deployment

The chart in [`semantic-router/`](semantic-router/) deploys the Router and its
optional Dashboard, ingress, autoscaling, persistence, and observability
dependencies. Use this README when developing the chart. For an end-user
comparison of deployment methods, see
[Deployment options](../../website/docs/installation/deployment-options.md).

## Choose an install path

The CLI is the shortest path when you already have a canonical Router config:

```bash
vllm-sr serve --target k8s --profile dev --config config/config.yaml
vllm-sr status --target k8s
```

Use Helm directly when a GitOps or platform workflow owns releases and values:

```bash
helm upgrade --install semantic-router ./deploy/helm/semantic-router \
  --namespace vllm-semantic-router-system \
  --create-namespace
```

Every image the chart deploys defaults to the chart's `appVersion`. A checkout
of `main` deploys the development images (`latest`), the same images as the
published `0.0.0-latest` chart; a release tag's chart deploys that release's
images. In production, install a published release chart with `--version`, as
the [upgrade runbook](../../website/docs/installation/upgrade-rollback.md)
shows, and pin a digest where you need immutability.

The CLI translates canonical Router YAML into chart values and invokes Helm.
Helm users can instead set `configOverride` to a complete canonical Router
document. Do not maintain a second, hand-converted configuration.

```yaml
configOverride:
  version: v0.5
  listeners:
    - name: http-8899
      address: 0.0.0.0
      port: 8899
  providers:
    defaults:
      model: my-model
    models:
      - name: my-model
        backend_refs:
          - name: primary
            endpoint: my-vllm.default.svc.cluster.local:8000
            provider: vllm
  recipes:
    - name: default
```

Replace the model and endpoint and add the signals, decisions, algorithms, and
plugins required by your route. Validate the canonical document before a
release rather than using Helm templating to invent a second schema.

## Values and profiles

- [`semantic-router/values.yaml`](semantic-router/values.yaml) contains defaults.
- [`semantic-router/values-dev.yaml`](semantic-router/values-dev.yaml) is a
  smaller local-development profile.
- [`semantic-router/values-prod.yaml`](semantic-router/values-prod.yaml) enables
  the production-oriented replica, autoscaling, storage, and security defaults
  defined by this repository. Review them against your cluster requirements.
- [`semantic-router/values.schema.json`](semantic-router/values.schema.json)
  rejects invalid public value types before rendering.
- [`semantic-router/README.md`](semantic-router/README.md) is the generated value
  reference.

Create a separate values file for environment-specific endpoints, images,
resources, Secret references, storage classes, and ingress. Avoid editing
`values.yaml` for one cluster.

`global.namespace` selects the Router and Dashboard namespace. Bundled
observability Services default to the Helm release namespace. The chart uses
the DNS name `<service>.<namespace>` for callers in another namespace and the
short Service name for callers in the same namespace. The Prometheus datasource
ConfigMap is placed in Grafana's namespace.

Upgrades preserve the live Router configuration. If an existing split-namespace
release still has a short Jaeger exporter address, update that endpoint in the
live config or set a new `configMap.applyValuesRevision` to reapply Helm values.

## Model storage

When the chart creates a model PVC on install or upgrade, an empty
`persistence.storageClassName` lets Kubernetes select the cluster's default
StorageClass. Set it to a class name to choose one explicitly, or `"-"` to
request storage without a class. Set `persistence.existingClaim` to mount a
separately managed PVC instead.

The chart marks these new cluster-default PVCs with the
`semantic-router.vllm.ai/storage-class-source: cluster-default` annotation.
With the setting still empty, later upgrades omit `storageClassName` even after
Kubernetes assigns a class, so a rollback does not try to clear that immutable
field. Changing this setting does not migrate an existing volume.

On the first upgrade of a legacy Helm release, the chart uses the PVC's
managed fields to distinguish a class Helm supplied from one Kubernetes
assigned on creation. An explicit class stays explicit, even if it matches the
cluster default. Helm needs permission to get the PVC.

If that history is ambiguous (for example, field ownership is missing or a
later revision could have pinned the assigned class), the upgrade stops rather
than writing a manifest that cannot be rolled back. Check the model PVC in
`helm get manifest RELEASE -n NAMESPACE`. If its spec omitted `storageClassName`,
use these values for the upgrade:

```yaml
persistence:
  storageClassName: ""
  annotations:
    semantic-router.vllm.ai/storage-class-source: cluster-default
```

After that upgrade the PVC carries the annotation, so the annotation override
is no longer needed. If the manifest contains the field, set
`persistence.storageClassName` to its value, using `"-"` for an explicit empty
string. Use the same rule for an offline render, which cannot look up the PVC.

## Grafana Live behind an external proxy

If a proxy forwards an internal `Host` while the browser sends the public
Dashboard `Origin`, Grafana Live can reject `/embedded/grafana/api/live/ws`
even when panels load. Configure the trusted **Dashboard origin**, not the
internal Grafana service URL, in your release values:

```yaml
dashboard:
  enabled: true
dependencies:
  observability:
    grafana:
      enabled: true
grafana:
  grafana.ini:
    live:
      allowed_origins: "https://dashboard.example.com,https://dashboard.example.net:8443"
```

This uses the Grafana subchart's native configuration; `grafana.ini` is one
literal YAML key. Origins include the scheme, hostname, and optional port,
but no path or trailing slash. Match the browser's actual address, including
`http://127.0.0.1:8700` when needed for a local port-forward. An empty value
preserves Grafana's default origin checks. Do not set `*` to bypass validation.
This setting does not replace authentication or configure WebSocket forwarding
in your ingress/proxy.

Render with Grafana enabled and check the ConfigMap's `grafana.ini` before
upgrading. After rollout, verify that the configured origin can establish a
Live WebSocket and that an unrelated origin is rejected.

## Credentials

The CLI places `HF_TOKEN`, `OPENAI_API_KEY`, and `ANTHROPIC_API_KEY` in the
`vllm-sr-env-secrets` Secret instead of plain-text Helm values. With direct
Helm, create a Secret and reference it:

```bash
kubectl create secret generic vllm-sr-env-secrets \
  --namespace vllm-semantic-router-system \
  --from-literal=HF_TOKEN="$HF_TOKEN"
```

```yaml
envFromSecrets:
  - vllm-sr-env-secrets
```

Use an external secret controller in shared or production clusters. Do not
commit credentials to a values file.

## Operate a release

Repository Make targets provide stable wrappers around common Helm commands:

```bash
make helm-install-or-upgrade
make helm-status
make helm-logs
make helm-port-forward-api
make helm-rollback
make helm-uninstall
```

Run `make help` for supported variables such as release, namespace, context,
and values-file overrides. The chart's `NOTES.txt` prints endpoints for the
rendered release.

Leave `dashboard.persistence.existingClaim` unset to keep the chart-managed
Dashboard PVC during an upgrade. The chart rejects an upgrade that sets this
value to the PVC the same release manages. To switch to an independently
managed PVC, migrate the Dashboard data before changing the setting.

### Upgrade a Router using a single-node model PVC

A model PVC that one node mounts at a time (`ReadWriteOnce` or `ReadWriteOncePod`)
can deadlock a rolling update: Kubernetes starts the new Router Pod before it
stops the old one, the new Pod can only run where the claim is attached, and if
that node has no room for a second Router the rollout never progresses (a
waiting `helm upgrade` then times out). So a `ReadWriteOncePod` claim, including
a data PVC with `data.persistence.accessMode: ReadWriteOncePod`, and a
chart-created model PVC (`ReadWriteOnce` by default) on a single replica (one
replica with autoscaling off, or an autoscaler capped at `maxReplicas: 1`), use
the `Recreate` Deployment strategy. The Router is
unavailable from the time the old Pod exits until the replacement is ready. With
a `ReadWriteOncePod` claim, keep the Router at one replica and cap any
autoscaler at one. Several replicas on a `ReadWriteOnce` claim already share its
node, so they keep the rolling update instead of all stopping at once; give that
node room for one more Router, or set `strategy`. `ReadWriteMany` and other
access modes use Kubernetes' default rolling update, including an existing claim
that allows both `ReadWriteOnce` and `ReadWriteMany`.

Set `strategy` to choose the Deployment strategy yourself; it is rendered as
given and wins over the detection here. A `Recreate` strategy set without
`rollingUpdate` also clears the rolling parameters the API server defaulted on
an existing Deployment.

For an existing `ReadWriteOncePod` claim, set `persistence.accessMode` to
`ReadWriteOncePod` to select `Recreate` without reading the PVC. An upgrade
that only sets `persistence.existingClaim` keeps the default rolling update
and works with a Helm identity that cannot read the claim; set
`strategy.type: Recreate` if that claim is `ReadWriteOnce`.

Set `persistence.accessMode: auto` to opt in to detection. Cluster-backed
renders then read the PVC in the Router's namespace and require permission to
get it; a claim found `ReadWriteOnce` or `ReadWriteOncePod` selects `Recreate`.
For offline rendering, set the actual access mode. A chart-created model
PVC defaults to `ReadWriteOnce`, including when the mode is set to `auto`.

## Validate chart changes

```bash
make helm-lint
make helm-template
make helm-ci-validate HELM_REPO_UPDATE=false
make helm-safety-validate HELM_REPO_UPDATE=false
```

`helm-ci-validate` resolves dependencies and renders the maintained profiles.
`helm-safety-validate` checks value-schema and local-state safety guards, such
as unsupported shared use of replica-local learning state.

### Dependency charts

`Chart.lock` pins the dependency charts. `helm-ci-setup` (which
`helm-ci-validate` and `helm-package` run first) and the chart publication
download exactly those versions into `semantic-router/charts/` with
`fetch-dependencies.sh`. It makes up to four attempts with exponential backoff,
so a brief chart repository or GitHub release outage doesn't fail a run. CI
caches the archives under the hash of `Chart.lock`; a cache hit downloads
nothing. The archives are not committed (`charts/*.tgz` is ignored). To change
a dependency, edit `Chart.yaml`, then refresh the lock and commit it:

```bash
helm repo add bitnami https://charts.bitnami.com/bitnami
helm repo add milvus https://milvus-io.github.io/milvus-helm/
helm repo add jaegertracing https://jaegertracing.github.io/helm-charts
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo add grafana https://grafana.github.io/helm-charts
helm dependency update deploy/helm/semantic-router
```

The Grafana Live render tests require `helm`, `kubectl` (including Kustomize),
and PyYAML. They run in `helm-ci-validate` and `validate-chart.sh`, without
accessing a cluster, as do the data-directory tests, which also render the
Helm values the [storage guide](../../website/docs/installation/storage-overview.md)
shows. After resolving chart dependencies, run them directly:

```bash
.venv-agent/bin/python -m unittest discover -s deploy/helm -p test_grafana_live.py -v
.venv-agent/bin/python -m unittest discover -s deploy/helm -p test_data_volume.py -v
.venv-agent/bin/python -m unittest discover -s deploy/helm -p test_model_storage.py -v
```

The model-storage tests run Helm against a loopback Kubernetes API. The
rollback regression installs the legacy model PVC template, upgrades it, and
rolls back to the stored manifest. The fixture models storage admission and
immutability; it does not provision or bind real volumes.

When a chart value changes, update `values.yaml`, `values.schema.json`, the
affected templates, and the generated
[`semantic-router/README.md`](semantic-router/README.md) together.

## Common failures

- **Image pull errors:** confirm the tag, registry credentials, and any
  `global.imageRegistry` override.
- **Model download errors:** check the token Secret, network policy, writable
  cache volume, and Router logs.
- **Pending pods:** inspect events and verify node resources, PVC binding, and
  scheduling constraints.
- **No service endpoints:** compare pod labels with the rendered Service
  selectors using `make helm-template`.

Configuration ownership, upgrades, and security controls are covered in the
[configuration workflow](../../website/docs/installation/configuration-workflows.md),
[upgrade and rollback](../../website/docs/installation/upgrade-rollback.md),
and [security hardening](../../website/docs/installation/security-hardening.md)
guides.
