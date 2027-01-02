//go:build !windows

package apiserver

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerruntime"
)

const validateTestActiveYAML = `version: v0.5
providers:
  defaults:
    model: m1
  models:
    - name: m1
      backend_refs:
        - endpoint: 127.0.0.1:8000
          api_key: active-plaintext-secret
          weight: 1
    - name: m2
      backend_refs:
        - endpoint: 127.0.0.1:8001
          auth:
            api_key_env: VALIDATE_ACTIVE_ENV_SECRET
          weight: 1
    - name: m4
      backend_refs:
        - endpoint: 127.0.0.1:8003
recipes:
  - name: default
    description: initial description
`

func TestHandleConfigValidateCompareToActiveAndRedaction(t *testing.T) {
	t.Setenv("VALIDATE_ACTIVE_ENV_SECRET", "env-active-secret-value")
	t.Setenv("VALIDATE_CANDIDATE_ENV_SECRET", "env-candidate-secret-value")

	dir := t.TempDir()
	configPath := filepath.Join(dir, "config.yaml")
	if err := os.WriteFile(configPath, []byte(validateTestActiveYAML), 0o600); err != nil {
		t.Fatalf("write active config: %v", err)
	}

	candidateYAML := `version: v0.5
providers:
  defaults:
    model: m1
  models:
    - name: m1
      backend_refs:
        - endpoint: 127.0.0.1:8000
          api_key: candidate-plaintext-secret
          weight: 2
    - name: m2
      backend_refs:
        - endpoint: 127.0.0.1:8001
          auth:
            api_key_env: VALIDATE_CANDIDATE_ENV_SECRET
          weight: 1
    - name: m3
      backend_refs:
        - endpoint: 127.0.0.1:8002
recipes:
  - name: default
    description: updated description
`
	body, err := json.Marshal(RouterConfigValidateRequest{
		YAML:            candidateYAML,
		CompareToActive: true,
	})
	if err != nil {
		t.Fatalf("marshal request: %v", err)
	}

	req := httptest.NewRequest(http.MethodPost, apiConfigValidatePath, bytes.NewReader(body))
	// Even an admin principal with secret_view must never receive plaintext secrets or expanded env values.
	req = req.WithContext(context.WithValue(
		req.Context(),
		managementPrincipalContextKey,
		managementPrincipal{Role: "admin", AuthEnabled: true},
	))
	rec := httptest.NewRecorder()

	server := &ClassificationAPIServer{configPath: configPath}
	server.handleConfigValidate(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", rec.Code, rec.Body.String())
	}
	rawBody := rec.Body.String()
	for _, secret := range []string{
		"active-plaintext-secret",
		"candidate-plaintext-secret",
		"env-active-secret-value",
		"env-candidate-secret-value",
	} {
		if strings.Contains(rawBody, secret) {
			t.Fatalf("validate response leaked secret %q in body: %s", secret, rawBody)
		}
	}

	var resp RouterConfigValidateResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("unmarshal response: %v", err)
	}
	if !resp.Valid || resp.ContractVersion != config.ValidationContractVersionV1 {
		t.Fatalf("unexpected valid/contract_version: valid=%v version=%q", resp.Valid, resp.ContractVersion)
	}
	if len(resp.Errors) != 0 {
		t.Fatalf("expected empty errors slice, got %+v", resp.Errors)
	}
	if resp.Diff == nil {
		t.Fatal("expected non-nil diff when compare_to_active=true")
	}
	if resp.Diff.Truncated {
		t.Fatal("did not expect truncated diff")
	}

	changed := map[string]ConfigDiffEntryAlias{}
	for _, entry := range resp.Diff.Changed {
		changed[entry.Path] = ConfigDiffEntryAlias{Old: entry.Old, New: entry.New}
	}
	weightChange, ok := changed[`providers.models[name="m1"].backend_refs[0].weight`]
	if !ok {
		t.Fatalf("missing weight diff in %+v", resp.Diff.Changed)
	}
	if weightChange.Old != float64(1) || weightChange.New != float64(2) {
		t.Fatalf("weight diff = %+v, want 1 -> 2", weightChange)
	}
	envKeyChange, ok := changed[`providers.models[name="m2"].backend_refs[0].auth.api_key_env`]
	if !ok || envKeyChange.Old != "VALIDATE_ACTIVE_ENV_SECRET" || envKeyChange.New != "VALIDATE_CANDIDATE_ENV_SECRET" {
		t.Fatalf("api_key_env diff = %+v", envKeyChange)
	}
	apiKeyChange, ok := changed[`providers.models[name="m1"].backend_refs[0].api_key`]
	if !ok || apiKeyChange.Old != config.RedactedValue || apiKeyChange.New != config.RedactedValue {
		t.Fatalf("rotated plaintext api_key diff = %+v (ok=%v), want old/new=%q", apiKeyChange, ok, config.RedactedValue)
	}
	if strings.Contains(rec.Body.String(), "active-plaintext-secret") || strings.Contains(rec.Body.String(), "candidate-plaintext-secret") {
		t.Fatalf("plaintext secret leaked in validate diff response: %s", rec.Body.String())
	}
	if len(resp.Diff.Added) != 1 || resp.Diff.Added[0].Path != `providers.models[name="m3"]` {
		t.Fatalf("added = %+v, want providers.models[name=\"m3\"]", resp.Diff.Added)
	}
	if len(resp.Diff.Removed) != 1 || resp.Diff.Removed[0].Path != `providers.models[name="m4"]` {
		t.Fatalf("removed = %+v, want providers.models[name=\"m4\"]", resp.Diff.Removed)
	}
}

type ConfigDiffEntryAlias struct {
	Old any `json:"old"`
	New any `json:"new"`
}

func TestHandleConfigValidateCompareToActiveOmittedWhenNotRequested(t *testing.T) {
	body := `{"yaml":"version: v0.5\nproviders:\n  defaults:\n    model: m1\n  models:\n    - name: m1\n      backend_refs:\n        - endpoint: 127.0.0.1:8000\nrecipes:\n  - name: default\n"}`
	req := httptest.NewRequest(http.MethodPost, apiConfigValidatePath, strings.NewReader(body))
	rec := httptest.NewRecorder()

	(&ClassificationAPIServer{}).handleConfigValidate(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", rec.Code, rec.Body.String())
	}
	var payload map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &payload); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if payload["contract_version"] != config.ValidationContractVersionV1 {
		t.Fatalf("contract_version = %v, want %q", payload["contract_version"], config.ValidationContractVersionV1)
	}
	if _, hasDiff := payload["diff"]; hasDiff {
		t.Fatalf("expected diff to be omitted when compare_to_active is false, got %v", payload["diff"])
	}
}

func TestHandleConfigValidateCompareToActiveWithoutActiveConfigReturnsConflict(t *testing.T) {
	body := `{"yaml":"version: v0.5\nproviders:\n  defaults:\n    model: m1\n  models:\n    - name: m1\n      backend_refs:\n        - endpoint: 127.0.0.1:8000\nrecipes:\n  - name: default\n","compare_to_active":true}`
	req := httptest.NewRequest(http.MethodPost, apiConfigValidatePath, strings.NewReader(body))
	rec := httptest.NewRecorder()

	(&ClassificationAPIServer{}).handleConfigValidate(rec, req)

	if rec.Code != http.StatusConflict {
		t.Fatalf("status = %d, want 409, body = %s", rec.Code, rec.Body.String())
	}
	if code := parseErrorResponse(t, rec.Body.Bytes()); code != "ACTIVE_CONFIG_UNAVAILABLE" {
		t.Fatalf("error code = %q, want ACTIVE_CONFIG_UNAVAILABLE", code)
	}
}

func TestHandleConfigValidateInvalidCandidateStillReturnsDiagnosticsAndDiff(t *testing.T) {
	dir := t.TempDir()
	configPath := filepath.Join(dir, "config.yaml")
	if err := os.WriteFile(configPath, []byte(validateTestActiveYAML), 0o600); err != nil {
		t.Fatalf("write active config: %v", err)
	}

	invalidCandidate := `version: v0.5
providers:
  defaults:
    model: m1
  models:
    - name: m1
      descriptin: typo
      backend_refs:
        - endpoint: 127.0.0.1:8000
          api_key: candidate-secret-should-not-leak
          weight: 3
recipes:
  - name: default
    description: changed description
`
	body, err := json.Marshal(RouterConfigValidateRequest{
		YAML:            invalidCandidate,
		CompareToActive: true,
	})
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	req := httptest.NewRequest(http.MethodPost, apiConfigValidatePath, bytes.NewReader(body))
	rec := httptest.NewRecorder()

	(&ClassificationAPIServer{configPath: configPath}).handleConfigValidate(rec, req)

	if rec.Code != http.StatusUnprocessableEntity {
		t.Fatalf("status = %d, want 422, body = %s", rec.Code, rec.Body.String())
	}
	if strings.Contains(rec.Body.String(), "candidate-secret-should-not-leak") {
		t.Fatalf("422 response leaked secret: %s", rec.Body.String())
	}
	if code := parseErrorResponse(t, rec.Body.Bytes()); code != "CONFIG_VALIDATION_ERROR" {
		t.Fatalf("legacy error.code = %q, want CONFIG_VALIDATION_ERROR", code)
	}

	var resp RouterConfigValidateResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if resp.Valid || resp.ContractVersion != config.ValidationContractVersionV1 {
		t.Fatalf("unexpected header fields: valid=%v version=%q", resp.Valid, resp.ContractVersion)
	}
	if len(resp.Errors) == 0 || resp.Errors[0].Code != config.DiagnosticCodeUnknownField {
		t.Fatalf("errors = %+v, want CONFIG_UNKNOWN_FIELD", resp.Errors)
	}
	if resp.Diff == nil || len(resp.Diff.Changed) == 0 {
		t.Fatalf("expected non-empty redacted diff alongside 422 diagnostics, got %+v", resp.Diff)
	}
}

func TestHandleConfigValidateIsStrictlySideEffectFree(t *testing.T) {
	dir := t.TempDir()
	configPath := filepath.Join(dir, "config.yaml")
	backupDir := filepath.Join(dir, "backups")
	if err := os.MkdirAll(backupDir, 0o755); err != nil {
		t.Fatalf("mkdir backups: %v", err)
	}
	if err := os.WriteFile(configPath, []byte(validateTestActiveYAML), 0o600); err != nil {
		t.Fatalf("write active config: %v", err)
	}
	beforeInfo, err := os.Stat(configPath)
	if err != nil {
		t.Fatalf("stat config: %v", err)
	}

	activeCfg, err := config.ParseYAMLBytes([]byte(validateTestActiveYAML))
	if err != nil {
		t.Fatalf("parse active config: %v", err)
	}
	registry := routerruntime.NewRegistry(activeCfg)
	server := &ClassificationAPIServer{
		config:          activeCfg,
		configPath:      configPath,
		runtimeRegistry: registry,
	}

	requests := []struct {
		name       string
		body       string
		wantStatus int
	}{
		{
			name:       "valid with compare_to_active",
			body:       `{"yaml":"version: v0.5\nproviders:\n  defaults:\n    model: m2\n  models:\n    - name: m2\n      backend_refs:\n        - endpoint: 127.0.0.1:9000\nrecipes:\n  - name: default\n","compare_to_active":true}`,
			wantStatus: http.StatusOK,
		},
		{
			name:       "invalid unknown field with compare_to_active",
			body:       `{"yaml":"version: v0.5\nproviders:\n  defaults:\n    model: m1\n  models:\n    - name: m1\n      descriptin: typo\n      backend_refs:\n        - endpoint: 127.0.0.1:8000\nrecipes:\n  - name: default\n","compare_to_active":true}`,
			wantStatus: http.StatusUnprocessableEntity,
		},
		{
			name:       "malformed yaml syntax",
			body:       `{"yaml":"version: [broken","compare_to_active":true}`,
			wantStatus: http.StatusBadRequest,
		},
	}

	for _, tc := range requests {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodPost, apiConfigValidatePath, strings.NewReader(tc.body))
			rec := httptest.NewRecorder()
			server.handleConfigValidate(rec, req)
			if rec.Code != tc.wantStatus {
				t.Fatalf("status = %d, want %d, body = %s", rec.Code, tc.wantStatus, rec.Body.String())
			}
		})
	}

	afterBytes, err := os.ReadFile(configPath)
	if err != nil {
		t.Fatalf("read config after validate: %v", err)
	}
	if string(afterBytes) != validateTestActiveYAML {
		t.Fatal("validate mutated persisted source config file")
	}
	afterInfo, err := os.Stat(configPath)
	if err != nil {
		t.Fatalf("stat config after validate: %v", err)
	}
	if !afterInfo.ModTime().Equal(beforeInfo.ModTime()) {
		t.Fatalf("config file modtime changed: before=%v after=%v", beforeInfo.ModTime(), afterInfo.ModTime())
	}
	entries, err := os.ReadDir(backupDir)
	if err != nil {
		t.Fatalf("readdir backups: %v", err)
	}
	if len(entries) != 0 {
		t.Fatalf("validate wrote backup files: %d", len(entries))
	}
	if server.config != activeCfg {
		t.Fatal("validate mutated server.config pointer")
	}
	if server.runtimeRegistry.CurrentConfig() != activeCfg {
		t.Fatal("validate mutated runtime registry active config")
	}
}

func TestConfigMutationStillRejectsCompareToActiveField(t *testing.T) {
	dir := t.TempDir()
	configPath := filepath.Join(dir, "config.yaml")
	if err := os.WriteFile(configPath, []byte(validateTestActiveYAML), 0o600); err != nil {
		t.Fatalf("write config: %v", err)
	}
	server := &ClassificationAPIServer{configPath: configPath}
	body := `{"yaml":"version: v0.5\n","compare_to_active":true}`
	for _, method := range []string{http.MethodPatch, http.MethodPut} {
		t.Run(method, func(t *testing.T) {
			req := httptest.NewRequest(method, apiConfigPath, strings.NewReader(body))
			req.Header.Set("If-Match", configDocumentETag([]byte(validateTestActiveYAML)))
			rec := httptest.NewRecorder()
			server.setupRoutes().ServeHTTP(rec, req)
			if rec.Code != http.StatusBadRequest {
				t.Fatalf("%s /api/v1/config with compare_to_active returned %d, want 400: %s", method, rec.Code, rec.Body.String())
			}
		})
	}
}

func TestOpenAPIConfigValidateExposesDiagnosticsAndDiffContract(t *testing.T) {
	server := &ClassificationAPIServer{}
	op := server.generateOpenAPISpec().Paths[apiConfigValidatePath].Post
	if op == nil || op.RequestBody == nil {
		t.Fatal("missing POST /api/v1/config/validate OpenAPI operation or requestBody")
	}
	reqSchema := op.RequestBody.Content[string(requestBodyJSON)].Schema
	if reqSchema == nil || reqSchema.Properties["compare_to_active"].Type != "boolean" {
		t.Fatalf("expected compare_to_active boolean in validate request schema, got %+v", reqSchema)
	}
	if reqSchema.AdditionalProperties != false {
		t.Fatalf("expected strict additionalProperties=false on validate request schema, got %+v", reqSchema)
	}
	if _, hasConflict := op.Responses["409"]; !hasConflict {
		t.Fatalf("expected 409 response documented on POST /api/v1/config/validate, got %v", op.Responses)
	}
}
