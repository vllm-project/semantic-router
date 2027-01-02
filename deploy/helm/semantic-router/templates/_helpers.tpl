{{/*
Expand the name of the chart.
*/}}
{{- define "semantic-router.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Create a default fully qualified app name.
*/}}
{{- define "semantic-router.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{/*
The name of a Service the chart adds beside the primary one: the fullname, a
dash and the suffix, within the 63 characters Kubernetes allows a Service name.
A name that fits is used as it is, so it stays the same on upgrade. A longer
one keeps its suffix and shortens the fullname, adding 8 characters of the
full name's sha256 so that it cannot take the name of another Service.
Call it with (dict "root" . "suffix" "metrics").
*/}}
{{- define "semantic-router.serviceName" -}}
{{- $suffix := printf "-%s" .suffix -}}
{{- $name := printf "%s%s" (include "semantic-router.fullname" .root) $suffix -}}
{{- if le (len $name) 63 -}}
{{- $name -}}
{{- else -}}
{{- $hash := sha256sum $name | trunc 8 -}}
{{- $base := include "semantic-router.fullname" .root | trunc (sub 63 (add (len $suffix) 9) | int) | trimSuffix "-" -}}
{{- printf "%s-%s%s" $base $hash $suffix -}}
{{- end -}}
{{- end }}

{{/*
Create a release-unique name for the cluster-scoped RBAC objects.

ClusterRoles and ClusterRoleBindings live outside any namespace, so a name
that ignores the install would make every release claim the same objects and
Helm would reject all but the first one. Two different release names can
share a Helm namespace, and two releases that share fullnameOverride target
different namespaces while rendering the same fullname, so the name carries
the fullname, the release name and the release namespace: Helm keeps release
names unique inside a namespace, so that triple addresses one install. Both
a fullnameOverride and a release name are DNS subdomains, so either of them
may carry a dot; the hash below covers a length-prefixed encoding of the
three parts, which tells "a.b" + "c" from "a" + "b.c" instead of hashing a
joined string that both pairs spell the same way.

The verbatim form joins the three parts with dots and is used when it fits in
63 characters and no part contains a dot itself. Namespaces never carry one,
so the verbatim form always keeps its separators and its parts can be read
back unambiguously; short installs keep readable names that stay the same on
upgrade. Anything else takes the shortened form, which replaces dots inside
the parts, truncates each one and appends 8 characters of the sha256 of the
length-prefixed triple. That form never contains a dot, so it can never land
on a verbatim name, and the hash keeps installs distinct inside it.
*/}}
{{- define "semantic-router.clusterRBACName" -}}
{{- $fullname := include "semantic-router.fullname" . -}}
{{- $release := .Release.Name -}}
{{- $namespace := .Release.Namespace -}}
{{- $display := printf "%s.%s.%s" $fullname $release $namespace -}}
{{- $key := printf "%d:%s.%d:%s.%d:%s" (len $fullname) $fullname (len $release) $release (len $namespace) $namespace -}}
{{- $plain := and (not (contains "." $fullname)) (not (contains "." $release)) -}}
{{- if and $plain (le (len $display) 63) -}}
{{- $display -}}
{{- else -}}
{{- $hash := sha256sum $key | trunc 8 -}}
{{- $base := $fullname | replace "." "-" | trunc 22 | trimSuffix "-" -}}
{{- $releasePart := $release | replace "." "-" | trunc 14 | trimSuffix "-" -}}
{{- $namespacePart := $namespace | replace "." "-" | trunc 8 | trimSuffix "-" -}}
{{- printf "%s-%s-%s-%s" $base $releasePart $namespacePart $hash -}}
{{- end -}}
{{- end }}

{{/*
Create chart name and version as used by the chart label.
*/}}
{{- define "semantic-router.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Common labels
*/}}
{{- define "semantic-router.labels" -}}
helm.sh/chart: {{ include "semantic-router.chart" . }}
{{ include "semantic-router.selectorLabels" . }}
{{- if .Chart.AppVersion }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{/*
Selector labels
*/}}
{{- define "semantic-router.selectorLabels" -}}
app.kubernetes.io/name: {{ include "semantic-router.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app: semantic-router
{{- end }}

{{/*
Create the name of the service account to use
*/}}
{{- define "semantic-router.serviceAccountName" -}}
{{- if .Values.serviceAccount.create }}
{{- default (include "semantic-router.fullname" .) .Values.serviceAccount.name }}
{{- else }}
{{- default "default" .Values.serviceAccount.name }}
{{- end }}
{{- end }}

{{/*
Get the namespace
*/}}
{{- define "semantic-router.namespace" -}}
{{- if .Values.global.namespace }}
{{- .Values.global.namespace }}
{{- else }}
{{- .Release.Namespace }}
{{- end }}
{{- end }}

{{/*
Get the router ConfigMap name
*/}}
{{- define "semantic-router.configMapName" -}}
{{- printf "%s-config" (include "semantic-router.fullname" .) }}
{{- end }}

{{/*
The Secret that keeps the keys a ConfigMap save moves out of config.yaml.
*/}}
{{- define "semantic-router.keySecretName" -}}
{{- printf "%s-provider-keys" (include "semantic-router.fullname" .) }}
{{- end }}

{{/*
After installation, management APIs may update config.yaml in the live
ConfigMap. Helm values are the install seed. A changed revision explicitly
reapplies them once; --reuse-values with the same revision preserves later
runtime edits.
*/}}
{{- define "semantic-router.liveConfig" -}}
{{- $policy := .Values.configMap | default (dict) -}}
{{- if .Release.IsUpgrade -}}
{{- $current := lookup "v1" "ConfigMap" (include "semantic-router.namespace" .) (include "semantic-router.configMapName" .) -}}
{{- if $current -}}
{{- $metadata := (get $current "metadata") | default (dict) -}}
{{- $annotations := (get $metadata "annotations") | default (dict) -}}
{{- $appliedRevision := (get $annotations "semantic-router.vllm.ai/chart-config-revision") | default "" -}}
{{- $requestedRevision := (get $policy "applyValuesRevision") | default "" -}}
{{- if eq $requestedRevision $appliedRevision -}}
{{- $data := (get $current "data") | default (dict) -}}
{{- get $data "config.yaml" | default "" -}}
{{- end -}}
{{- end -}}
{{- end }}
{{- end }}

{{/*
The decision model the chart last wrote into the live config, from the live
ConfigMap's annotation; empty on install.
*/}}
{{- define "semantic-router.appliedDecisionModel" -}}
{{- if .Release.IsUpgrade -}}
{{- $current := lookup "v1" "ConfigMap" (include "semantic-router.namespace" .) (include "semantic-router.configMapName" .) -}}
{{- if $current -}}
{{- $metadata := (get $current "metadata") | default (dict) -}}
{{- $annotations := (get $metadata "annotations") | default (dict) -}}
{{- get $annotations "semantic-router.vllm.ai/decision-model" | default "" -}}
{{- end -}}
{{- end -}}
{{- end }}

{{/*
Get the dashboard service account name
*/}}
{{- define "semantic-router.dashboardServiceAccountName" -}}
{{- if .Values.serviceAccount.create }}
{{- printf "%s-dashboard" (include "semantic-router.fullname" .) }}
{{- else }}
{{- default "default" .Values.serviceAccount.name }}
{{- end }}
{{- end }}

{{/*
Get the PVC name
*/}}
{{- define "semantic-router.pvcName" -}}
{{- if .Values.persistence.existingClaim }}
{{- .Values.persistence.existingClaim }}
{{- else }}
{{- printf "%s-models" (include "semantic-router.fullname" .) }}
{{- end }}
{{- end }}

{{/*
On create, Kubernetes records Helm's submitted fields before admitting the
default StorageClass. A later revision can explicitly render that same class
without sending a patch, so field ownership alone cannot identify its manifest.
*/}}
{{- define "semantic-router.legacyModelClassSource" -}}
{{- $claim := .claim -}}
{{- $owner := $claim.metadata.annotations | default (dict) -}}
{{- $ours := and (eq (get $owner "meta.helm.sh/release-name") .release.Name) (eq (get $owner "meta.helm.sh/release-namespace") .release.Namespace) -}}
{{- if not (hasKey $claim.spec "storageClassName") -}}
{{- ternary "cluster-default" "unspecified" $ours -}}
{{- else if eq $claim.spec.storageClassName "" -}}
explicit
{{- else -}}
{{- $ownsSpec := false -}}
{{- $ownsClass := false -}}
{{- range $claim.metadata.managedFields -}}
{{- if and (eq .manager "helm") (eq .fieldsType "FieldsV1") (not .subresource) -}}
{{- $spec := get (.fieldsV1 | default (dict)) "f:spec" | default (dict) -}}
{{- $ownsSpec = or $ownsSpec (hasKey $spec "f:accessModes") -}}
{{- $ownsClass = or $ownsClass (hasKey $spec "f:storageClassName") -}}
{{- end -}}
{{- end -}}
{{- if and $ours $ownsClass -}}
explicit
{{- else if and $ours $ownsSpec (eq (int .release.Revision) 2) -}}
cluster-default
{{- else -}}
{{- fail (printf "Cannot determine the previous storageClassName for model PVC %s/%s. Check its spec in 'helm get manifest %s -n %s'. If omitted, set semantic-router.vllm.ai/storage-class-source: cluster-default in persistence.annotations; otherwise set persistence.storageClassName to the recorded class ('-' for an empty class)." $claim.metadata.namespace $claim.metadata.name .release.Name .release.Namespace) -}}
{{- end -}}
{{- end -}}
{{- end -}}

{{/*
Get the Router data directory PVC name
*/}}
{{- define "semantic-router.dataPvcName" -}}
{{- if .Values.data.persistence.existingClaim }}
{{- .Values.data.persistence.existingClaim }}
{{- else }}
{{- printf "%s-data" (include "semantic-router.fullname" .) }}
{{- end }}
{{- end }}

{{/*
"true" when extraVolumeMounts supplies the Router's model directory, which then
replaces the chart's model volume.
*/}}
{{- define "semantic-router.customModelsMount" -}}
{{- $custom := false -}}
{{- range .Values.extraVolumeMounts -}}
{{- if eq (trimSuffix "/" (.mountPath | default "")) "/app/models" -}}
{{- $custom = true -}}
{{- end -}}
{{- end -}}
{{- $custom -}}
{{- end }}

{{/*
"true" when extraVolumeMounts supplies the Router's data directory, which then
replaces the chart's data volume.
*/}}
{{- define "semantic-router.customDataMount" -}}
{{- $custom := false -}}
{{- range .Values.extraVolumeMounts -}}
{{- if eq (trimSuffix "/" (.mountPath | default "")) "/var/lib/vsr" -}}
{{- $custom = true -}}
{{- end -}}
{{- end -}}
{{- $custom -}}
{{- end }}

{{/*
"true" when the Router's ext_proc listener serves TLS, which kubelet's native
gRPC probe cannot reach: that probe speaks plaintext. Mirrors the Operator's
routerUsesGRPCTLS, so a chart release and an Operator release probe the same
listener the same way. The Router's own boolean flag syntax and last-value-wins
behavior apply, and an argument list ends at a bare "--".
*/}}
{{- define "semantic-router.extprocGRPCTLS" -}}
{{- $secure := false -}}
{{- range .Values.args -}}
{{- $arg := toString . -}}
{{- if eq $arg "--" -}}
{{- break -}}
{{- end -}}
{{- $name := $arg -}}
{{- $value := "" -}}
{{- $hasValue := false -}}
{{- if contains "=" $arg -}}
{{- $parts := splitList "=" $arg -}}
{{- $name = index $parts 0 -}}
{{- $value = index $parts 1 -}}
{{- $hasValue = true -}}
{{- end -}}
{{- if or (eq $name "--secure") (eq $name "-secure") -}}
{{- $secure = true -}}
{{- if $hasValue -}}
{{- $secure = has $value (list "1" "t" "T" "TRUE" "True" "true") -}}
{{- end -}}
{{- end -}}
{{- end -}}
{{- $secure -}}
{{- end }}

{{/*
The install note for a vector store that keeps its uploaded files in the
chart's data directory while that is an emptyDir, which a new Pod starts empty.
*/}}
{{- define "semantic-router.dataVolumeNote" -}}
{{- $effective := include "semantic-router.effectiveConfig" . | fromYaml -}}
{{- $vectorStore := dig "global" "stores" "vector_store" (dict) $effective -}}
{{- $fileDir := (get $vectorStore "file_storage_dir") | default "/var/lib/vsr/data" -}}
{{- $onDataVolume := or (eq $fileDir "/var/lib/vsr") (hasPrefix "/var/lib/vsr/" $fileDir) -}}
{{- if and (get $vectorStore "enabled") $onDataVolume (not .Values.data.persistence.enabled) (ne (include "semantic-router.customDataMount" .) "true") -}}
NOTE: The vector store keeps uploaded files in the Router's data directory,
/var/lib/vsr, an emptyDir that a new Pod starts empty. To keep them across
Pod replacement, upgrade with --set data.persistence.enabled=true.
{{- end -}}
{{- end }}

{{/*
Get the dashboard local-state PVC name
*/}}
{{- define "semantic-router.dashboardPvcName" -}}
{{- if .Values.dashboard.persistence.existingClaim }}
{{- .Values.dashboard.persistence.existingClaim }}
{{- else }}
{{- include "semantic-router.dashboardManagedPvcName" . }}
{{- end }}
{{- end }}

{{- define "semantic-router.dashboardManagedPvcName" -}}
{{- printf "%s-dashboard-data" (include "semantic-router.fullname" .) -}}
{{- end }}

{{/*
Resolve semantic cache Redis host for dependency-based deployments.
*/}}
{{- define "semantic-router.semanticCache.redisHost" -}}
{{- if .Values.dependencies.semanticCache.redis.host -}}
{{- .Values.dependencies.semanticCache.redis.host -}}
{{- else -}}
{{- printf "%s-semantic-cache-redis-master" .Release.Name -}}
{{- end -}}
{{- end }}

{{/*
Resolve semantic cache Milvus host for dependency-based deployments.
*/}}
{{- define "semantic-router.semanticCache.milvusHost" -}}
{{- if .Values.dependencies.semanticCache.milvus.host -}}
{{- .Values.dependencies.semanticCache.milvus.host -}}
{{- else -}}
{{- printf "%s-semantic-cache-milvus" .Release.Name -}}
{{- end -}}
{{- end }}

{{/*
Resolve the response_cache plugin fields an effective plugin list produces,
layering enabled and mode over the fields passed in.
*/}}
{{- define "semantic-router.responseCachePluginFields" -}}
{{- $enabled := .enabled -}}
{{- $mode := .mode -}}
{{- range $plugin := (.plugins | default (list)) -}}
{{-   $type := ((get $plugin "type") | default "" | toString | lower) -}}
{{-   if has $type (list "response_cache" "response-cache" "semantic-cache" "semantic_cache") -}}
{{-     $configuration := (get $plugin "configuration") | default (dict) -}}
{{-     if kindIs "map" $configuration -}}
{{-       if hasKey $configuration "enabled" -}}
{{-         $enabled = get $configuration "enabled" -}}
{{-       end -}}
{{-       if hasKey $configuration "mode" -}}
{{-         $mode = get $configuration "mode" -}}
{{-       end -}}
{{-     end -}}
{{-   end -}}
{{- end -}}
{{- toJson (dict "enabled" $enabled "mode" ($mode | default "")) -}}
{{- end -}}

{{/*
Report whether the Router's response cache is used and whether any reachable
response_cache plugin needs an embedding provider (mode is not exact).
*/}}
{{- define "semantic-router.responseCacheDemand" -}}
{{- $config := .config | default (dict) -}}
{{- $global := (get $config "global") | default (dict) -}}
{{- $globalFields := include "semantic-router.responseCachePluginFields" (dict "plugins" ((get $global "plugins") | default (list)) "enabled" false "mode" "") | fromJson -}}
{{- $store := false -}}
{{- $semantic := false -}}
{{- if get $globalFields "enabled" -}}
{{-   $store = true -}}
{{-   if ne (get $globalFields "mode") "exact" -}}
{{-     $semantic = true -}}
{{-   end -}}
{{- end -}}
{{- $recipes := (get $config "recipes") | default (list) -}}
{{- $entrypoints := (get $config "entrypoints") | default (list) -}}
{{- $reachable := dict -}}
{{- $defaultRecipe := "" -}}
{{- if eq (len $recipes) 1 -}}
{{-   $defaultRecipe = ((get (first $recipes) "name") | default "") | toString -}}
{{- else if gt (len $recipes) 1 -}}
{{-   range $entrypoint := $entrypoints -}}
{{-     if and (get $entrypoint "default") (eq $defaultRecipe "") -}}
{{-       $defaultRecipe = ((get $entrypoint "recipe") | default "") | toString -}}
{{-     end -}}
{{-   end -}}
{{- end -}}
{{- if $defaultRecipe -}}
{{-   $_ := set $reachable $defaultRecipe true -}}
{{- else if gt (len $recipes) 1 -}}
{{-   range $recipe := $recipes -}}
{{-     $_ := set $reachable (((get $recipe "name") | default "") | toString) true -}}
{{-   end -}}
{{- end -}}
{{- range $entrypoint := $entrypoints -}}
{{-   $api := ((get $entrypoint "api") | default "chat") | toString -}}
{{-   $names := (get $entrypoint "model_names") | default (list) -}}
{{-   if and (eq $api "chat") (gt (len $names) 0) -}}
{{-     $name := ((get $entrypoint "recipe") | default "") | toString -}}
{{-     if $name -}}
{{-       $_ := set $reachable $name true -}}
{{-     end -}}
{{-   end -}}
{{- end -}}
{{- range $recipe := $recipes -}}
{{-   $name := ((get $recipe "name") | default "") | toString -}}
{{-   if hasKey $reachable $name -}}
{{-     $recipeFields := include "semantic-router.responseCachePluginFields" (dict "plugins" ((get $recipe "plugins") | default (list)) "enabled" (get $globalFields "enabled") "mode" (get $globalFields "mode")) | fromJson -}}
{{-     if get $recipeFields "enabled" -}}
{{-       $store = true -}}
{{-       if ne (get $recipeFields "mode") "exact" -}}
{{-         $semantic = true -}}
{{-       end -}}
{{-     end -}}
{{-     range $decision := ((get $recipe "decisions") | default (list)) -}}
{{-       $algorithm := (get $decision "algorithm") | default (dict) -}}
{{-       $escalate := (get $algorithm "escalate") | default (dict) -}}
{{-       $native := and (eq (((get $algorithm "type") | default "") | toString) "escalate") (gt (len ((get $escalate "stages") | default (list))) 0) -}}
{{-       $baseEnabled := get $recipeFields "enabled" -}}
{{-       $baseMode := get $recipeFields "mode" -}}
{{-       if $native -}}
{{-         $baseEnabled = false -}}
{{-         $baseMode = "" -}}
{{-       end -}}
{{-       $decisionFields := include "semantic-router.responseCachePluginFields" (dict "plugins" ((get $decision "plugins") | default (list)) "enabled" $baseEnabled "mode" $baseMode) | fromJson -}}
{{-       if get $decisionFields "enabled" -}}
{{-         $store = true -}}
{{-         if ne (get $decisionFields "mode") "exact" -}}
{{-           $semantic = true -}}
{{-         end -}}
{{-       end -}}
{{-     end -}}
{{-   end -}}
{{- end -}}
{{- toJson (dict "store" $store "semantic" $semantic) -}}
{{- end }}

{{/*
Resolve Response API Milvus address for dependency-based deployments.
*/}}
{{- define "semantic-router.responseApi.milvusAddress" -}}
{{- $host := .Values.dependencies.responseApi.milvus.host | default (printf "%s-semantic-cache-milvus" .Release.Name) -}}
{{- printf "%s:%d" $host (int .Values.dependencies.responseApi.milvus.port) -}}
{{- end }}

{{/*
Resolve an alert threshold. A threshold set to 0 is kept: Sprig's `default`
treats 0 as empty and would replace it with the chart default.
*/}}
{{- define "semantic-router.alertThreshold" -}}
{{- $value := get .thresholds .key -}}
{{- if or (not (hasKey .thresholds .key)) (kindIs "invalid" $value) -}}
{{- .default -}}
{{- else -}}
{{- $value -}}
{{- end -}}
{{- end }}

{{/*
The Dashboard and Grafana can query the same Prometheus Service from different namespaces.
*/}}
{{- define "semantic-router.prometheus.url" -}}
{{- $chart := .root.Subcharts.prometheus -}}
{{- $host := include "prometheus.server.fullname" $chart -}}
{{- $namespace := include "prometheus.namespace" $chart -}}
{{- if ne $namespace .clientNamespace -}}
{{- $host = printf "%s.%s" $host $namespace -}}
{{- end -}}
{{- $port := dig "server" "service" "servicePort" 80 (.root.Values.prometheus | default (dict)) -}}
{{- printf "http://%s:%d" $host (int $port) -}}
{{- end }}

{{/*
Resolve the bundled Grafana URL from the Service port the grafana subchart
renders (grafana.service.port).
*/}}
{{- define "semantic-router.grafana.url" -}}
{{- $host := include "grafana.fullname" .Subcharts.grafana -}}
{{- $namespace := include "grafana.namespace" .Subcharts.grafana -}}
{{- if ne $namespace (include "semantic-router.namespace" .) -}}
{{- $host = printf "%s.%s" $host $namespace -}}
{{- end -}}
{{- $port := dig "service" "port" 80 (.Values.grafana | default (dict)) -}}
{{- printf "http://%s:%d" $host (int $port) -}}
{{- end }}

{{/* The Jaeger Service has no metadata.namespace; Helm uses the release namespace. */}}
{{- define "semantic-router.jaeger.host" -}}
{{- include "jaeger.fullname" .Subcharts.jaeger -}}
{{- if ne .Release.Namespace (include "semantic-router.namespace" .) }}.{{ .Release.Namespace }}{{ end -}}
{{- end }}

{{/*
Resolve Jaeger OTLP endpoint for dependency-based deployments.
*/}}
{{- define "semantic-router.jaeger.otlpEndpoint" -}}
{{- $serviceName := .Values.dependencies.observability.jaeger.serviceName | default (include "semantic-router.jaeger.host" .) -}}
{{- printf "%s:%d" $serviceName (int .Values.dependencies.observability.jaeger.otlpGrpcPort) -}}
{{- end }}

{{/*
The gateway mode: standalone (the Router serves config.listeners) or extproc
(the Router serves Envoy's ext_proc gRPC for a gateway in front of it).
*/}}
{{- define "semantic-router.gatewayMode" -}}
{{- $mode := dig "mode" "standalone" (.Values.gateway | default (dict)) -}}
{{- if not (has $mode (list "standalone" "extproc")) -}}
{{- fail (printf "gateway.mode must be standalone or extproc, not %q" $mode) -}}
{{- end -}}
{{- $mode -}}
{{- end }}

{{/*
The standalone listeners, derived once from the effective config. The
container ports, the Service, the probes, the Ingress default and the
Dashboard's target all read this list. A port the Router itself or an earlier
listener already takes fails the render, since every listener binds all of the
pod's addresses. So does the ext_proc port: a gateway that still calls it must
not reach an HTTP listener there.
*/}}
{{- define "semantic-router.listeners" -}}
{{- $config := include "semantic-router.effectiveConfig" . | fromYaml -}}
{{- $taken := dict -}}
{{- $_ := set $taken (toString (int .Values.service.api.targetPort)) "the Router API (service.api.targetPort)" -}}
{{- $_ := set $taken (toString (int .Values.service.metrics.targetPort)) "the Router metrics (service.metrics.targetPort)" -}}
{{- $_ := set $taken (toString (int .Values.service.grpc.targetPort)) "the ext_proc port (service.grpc.targetPort)" -}}
{{- $listeners := list -}}
{{- range $index, $listener := (get $config "listeners") | default (list) -}}
{{-   $name := toString ((get $listener "name") | default (printf "listeners[%d]" $index)) -}}
{{-   $port := int ((get $listener "port") | default 0) -}}
{{-   if or (lt $port 1) (gt $port 65535) -}}
{{-     fail (printf "listener %s needs a port between 1 and 65535" $name) -}}
{{-   end -}}
{{-   $key := toString $port -}}
{{-   if hasKey $taken $key -}}
{{-     fail (printf "listener %s uses port %d, which %s already takes; give the listener another port, or set gateway.mode=extproc to keep an Envoy-based gateway in front of the Router" $name $port (get $taken $key)) -}}
{{-   end -}}
{{-   $_ := set $taken $key (printf "listener %s" $name) -}}
{{-   $tls := not (empty ((get $listener "tls") | default (dict))) -}}
{{-   $scheme := ternary "https" "http" $tls -}}
{{-   $listeners = append $listeners (dict "name" $name "port" $port "portName" (printf "%s-%d" $scheme $port) "scheme" $scheme "tls" $tls) -}}
{{- end -}}
{{- if eq (len $listeners) 0 -}}
{{- fail "gateway.mode=standalone serves config.listeners, and the config has none; add one (for example http-8899 on port 8899) or set gateway.mode=extproc" -}}
{{- end -}}
{{- toYaml (dict "items" $listeners) -}}
{{- end }}

{{/*
The listener that probes and the Dashboard use: the first one without TLS, or
the first listener when all of them serve TLS.
*/}}
{{- define "semantic-router.primaryListener" -}}
{{- $listeners := (include "semantic-router.listeners" . | fromYaml).items -}}
{{- $primary := dict -}}
{{- range $listeners -}}
{{-   if and (empty $primary) (not .tls) -}}
{{-     $primary = . -}}
{{-   end -}}
{{- end -}}
{{- if empty $primary -}}
{{-   $primary = first $listeners -}}
{{- end -}}
{{- toYaml $primary -}}
{{- end }}

{{- define "semantic-router.configVersion" -}}
v0.5
{{- end -}}

{{/*
The Router config supplied by Helm values, before a preserved live ConfigMap
replaces it on upgrade. Resolve configOverride atomically instead of letting
Helm recursively coalesce it with the chart defaults.
*/}}
{{- define "semantic-router.desiredConfig" -}}
{{- $config := deepCopy .Values.config -}}
{{- if and (hasKey .Values "configOverride") (ne .Values.configOverride nil) -}}
{{-   if not (kindIs "map" .Values.configOverride) -}}
{{-     fail "configOverride must be a non-empty mapping" -}}
{{-   end -}}
{{-   if eq (len .Values.configOverride) 0 -}}
{{-     fail "configOverride must be a non-empty mapping" -}}
{{-   end -}}
{{-   $config = deepCopy .Values.configOverride -}}
{{- end -}}
{{- toYaml $config -}}
{{- end }}

{{/*
Resolve the Router config once so every template consumer observes the same
atomic deployment-tooling override instead of Helm's recursive map coalescing.
*/}}
{{- define "semantic-router.effectiveConfig" -}}
{{- $config := include "semantic-router.desiredConfig" . | fromYaml -}}
{{- $liveConfig := include "semantic-router.liveConfig" . -}}
{{- $preserveLiveConfig := ne (trim $liveConfig) "" -}}
{{- if $preserveLiveConfig -}}
{{-   $parsed := fromYaml $liveConfig -}}
{{-   if hasKey $parsed "Error" -}}
{{-     fail "the live Router ConfigMap contains invalid YAML; correct it or change configMap.applyValuesRevision to replace it explicitly" -}}
{{-   end -}}
{{-   $config = $parsed -}}
{{- end -}}
{{- $version := get $config "version" | default "" | toString -}}
{{- $expectedVersion := include "semantic-router.configVersion" . -}}
{{- if and .Release.IsUpgrade (or $preserveLiveConfig $version) (ne $version $expectedVersion) -}}
{{-   fail (printf "cannot upgrade the Router with unsupported config version %q (expected %s). Run `vllm-sr config migrate` and supply the migrated configuration as configOverride with a new configMap.applyValuesRevision" (default "<missing>" $version) $expectedVersion) -}}
{{- end -}}
{{- toYaml $config -}}
{{- end }}

{{/*
Registry prefix from global.imageRegistry, applied to every image the chart runs.
*/}}
{{- define "semantic-router.imagePrefix" -}}
{{- $registry := trimSuffix "/" (default "" .Values.global.imageRegistry) -}}
{{- if $registry }}{{ printf "%s/" $registry }}{{ end -}}
{{- end }}

{{/*
Fail when args set a Router port flag that disagrees with the chart value it
is derived from. The Router accepts both -flag=N and -flag N. Values that
match the optional "off" pattern turn the listener off and are allowed.
*/}}
{{- define "semantic-router.requirePortArg" -}}
{{- $args := .args -}}
{{- range $i, $raw := $args -}}
{{- $arg := toString $raw -}}
{{- if regexMatch (printf "^--?%s(=|$)" $.flag) $arg -}}
{{- $value := "" -}}
{{- $shown := $arg -}}
{{- if contains "=" $arg -}}
{{- $value = regexReplaceAll (printf "^--?%s=" $.flag) $arg "" -}}
{{- else if lt (add1 $i) (len $args) -}}
{{- $value = toString (index $args (add1 $i)) -}}
{{- $shown = printf "%s %s" $arg $value -}}
{{- else -}}
{{- fail (printf "args set %s without a value: remove it from args and set %s, %s" $arg $.value $.derives) -}}
{{- end -}}
{{- $off := and $.off (regexMatch $.off $value) -}}
{{- if and (ne $value $.want) (not $off) -}}
{{- fail (printf "args set %s, but %s must match %s (%s): remove it from args and set %s, %s" $shown $.what $.value $.want $.value $.derives) -}}
{{- end -}}
{{- end -}}
{{- end -}}
{{- end -}}
