{{/* Use the Dashboard's existing managed credential contract. */}}
{{- define "semantic-router.dashboardManagementEnabled" -}}
{{- and .Values.dashboard.enabled (dig "enabled" true (.Values.dashboard.managementApi | default (dict))) -}}
{{- end -}}

{{- define "semantic-router.dashboardManagementManagedSecretName" -}}
{{- printf "%s-dashboard-management" (include "semantic-router.fullname" .) -}}
{{- end -}}

{{- define "semantic-router.dashboardManagementSecretName" -}}
{{- dig "existingSecret" "" (.Values.dashboard.managementApi | default (dict)) | default (include "semantic-router.dashboardManagementManagedSecretName" .) -}}
{{- end -}}

{{- define "semantic-router.dashboardManagementSecretKey" -}}
{{- dig "existingSecretKey" "token" (.Values.dashboard.managementApi | default (dict)) -}}
{{- end -}}

{{- define "semantic-router.dashboardManagementEnv" -}}
- name: VLLM_SR_DASHBOARD_RECIPE_TOKEN
  valueFrom:
    secretKeyRef:
      name: {{ include "semantic-router.dashboardManagementSecretName" . | quote }}
      key: {{ include "semantic-router.dashboardManagementSecretKey" . | quote }}
{{- end -}}

{{/* Apply after selecting the runtime config, including any preserved live edits. */}}
{{- define "semantic-router.dashboardManagementConfig" -}}
{{- $root := .root -}}
{{- $config := .config -}}
{{- $global := (get $config "global") | default (dict) -}}
{{- $services := (get $global "services") | default (dict) -}}
{{- $management := (get $services "management_api") | default (dict) -}}
{{- $auth := (get $management "auth") | default (dict) -}}
{{- $targetPort := int $root.Values.service.api.targetPort -}}
{{- if and (get $management "port") (ne (int (get $management "port")) $targetPort) -}}
{{- fail "global.services.management_api.port must match service.api.targetPort when dashboard.managementApi.enabled is true" -}}
{{- end -}}
{{- if ne ($root.Values.service.api.protocol | default "TCP") "TCP" -}}
{{- fail "service.api.protocol must be TCP when dashboard.managementApi.enabled is true" -}}
{{- end -}}
{{- $bind := get $management "bind_address" | default "" -}}
{{- if or (not $bind) (eq $bind "localhost") (eq $bind "::1") (hasPrefix "127." $bind) -}}
{{- $_ := set $management "bind_address" "0.0.0.0" -}}
{{- end -}}

{{- $tokenEnv := "VLLM_SR_DASHBOARD_RECIPE_TOKEN" -}}
{{- range list $root.Values.env $root.Values.extraEnv $root.Values.dashboard.extraEnv -}}
{{- range . -}}
{{- if eq (get . "name") $tokenEnv -}}
{{- fail (printf "%s is managed by the chart; set dashboard.managementApi.existingSecret or disable dashboard.managementApi.enabled before configuring it directly" $tokenEnv) -}}
{{- end -}}
{{- end -}}
{{- end -}}
{{- $role := "dashboard_control_plane" -}}
{{- $tokens := list -}}
{{- range (get $auth "tokens" | default (list)) -}}
{{- if ne (trim (get . "env" | default "")) $tokenEnv -}}
{{- $tokens = append $tokens . -}}
{{- end -}}
{{- end -}}
{{- $roles := (get $auth "roles") | default (dict) -}}
{{- if not $roles -}}
{{- /* Materialize the Router's implicit roles before adding the Dashboard role. */ -}}
{{- $_ := set $roles "viewer" (list "health.read" "ready.read" "docs.read" "metrics.read" "audit.read" "classify.invoke" "config.read" "replay.read" "data.read" "cache.read" "compression.read") -}}
{{- $_ := set $roles "operator" (list "health.read" "ready.read" "docs.read" "metrics.read" "audit.read" "classify.invoke" "config.read" "config.write" "learning.ingest" "replay.read" "replay.detail" "data.read" "data.write" "cache.read" "cache.invalidate" "compression.read" "compression.preview") -}}
{{- $_ := set $roles "admin" (list "*") -}}
{{- end -}}
{{- /* Same permissions as the CLI-managed Dashboard. */ -}}
{{- $_ := set $roles $role (list "cache.invalidate" "cache.manage" "cache.read" "classify.invoke" "compression.manage" "compression.preview" "compression.read" "config.read" "config.write" "learning.ingest" "ready.read" "replay.detail" "replay.read") -}}
{{- $_ := set $auth "mode" "bearer" -}}
{{- $_ := set $auth "tokens" (append $tokens (dict "env" $tokenEnv "role" $role)) -}}
{{- $_ := set $auth "roles" $roles -}}
{{- $_ := set $management "port" $targetPort -}}
{{- $_ := set $management "remote_exposure" true -}}
{{- $_ := set $management "auth" $auth -}}
{{- $_ := set $services "management_api" $management -}}
{{- $_ := set $global "services" $services -}}
{{- $_ := set $config "global" $global -}}
{{- toYaml $config -}}
{{- end -}}
