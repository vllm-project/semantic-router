//go:build !windows

package apiserver

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// The documentation writes measured_at without quotes. The Router reads such a
// date as text, and a plain on as true. The config API keeps both meanings.
const plainDatesConfig = `version: v0.5
providers:
  models:
    - name: private-chat
      backend_refs:
        - name: primary
          provider: azure-openai
          endpoint: https://example.openai.azure.com
          api_version: 2024-10-21
evaluation:
  records:
    - model: private-chat
      benchmark: livecodebench/livecodebench@6.0.0
      metrics: {pass_at_1: 0.61}
      measured_at: 2026-09-09
recipes:
  - name: default
`

// callConfigAPI sends one request to a config API whose file holds document,
// and returns the reply and the path of that file.
func callConfigAPI(t *testing.T, document, method, route string, body map[string]any) (*httptest.ResponseRecorder, string) {
	t.Helper()
	t.Setenv(recipeStoreDirEnv, t.TempDir())
	path := filepath.Join(t.TempDir(), "config.yaml")
	if err := os.WriteFile(path, []byte(document), 0o600); err != nil {
		t.Fatal(err)
	}
	encoded, err := json.Marshal(body)
	if err != nil {
		t.Fatal(err)
	}
	request := httptest.NewRequest(method, route, strings.NewReader(string(encoded)))
	request.Header.Set("Content-Type", "application/json")
	setConfigPrecondition(t, request, path)
	response := httptest.NewRecorder()
	(&ClassificationAPIServer{configPath: path}).setupRoutes().ServeHTTP(response, request)
	if response.Code != http.StatusOK && response.Code != http.StatusCreated {
		t.Fatalf("status %d: %s", response.Code, response.Body)
	}
	return response, path
}

func TestConfigAPIWritesPlainDatesAsText(t *testing.T) {
	const patch = "global:\n  router:\n    list_backend_models: true\n"
	for _, test := range []struct {
		method, route string
		body          map[string]any
	}{
		{http.MethodPatch, "/api/v1/config", map[string]any{"yaml": patch}},
		{http.MethodPut, "/api/v1/config", map[string]any{"yaml": plainDatesConfig}},
		{http.MethodPut, "/api/v1/config/recipes/second", map[string]any{"profile": map[string]any{"decisions": []any{}}}},
	} {
		t.Run(test.method+" "+test.route, func(t *testing.T) {
			_, path := callConfigAPI(t, plainDatesConfig, test.method, test.route, test.body)
			written, err := config.Parse(path)
			if err != nil {
				t.Fatalf("the Router refuses the written file: %v", err)
			}
			saved := config.CanonicalConfigFromRouterConfig(written)
			if got := saved.Evaluation.Records[0].MeasuredAt; got != "2026-09-09" {
				t.Errorf("measured_at is %q", got)
			}
			if got := saved.Providers.Models[0].BackendRefs[0].APIVersion; got != "2024-10-21" {
				t.Errorf("api_version is %q", got)
			}
		})
	}
}

func TestConfigAPIValidatesAndPlansPlainDates(t *testing.T) {
	for route, body := range map[string]map[string]any{
		"/api/v1/config/validate": {"yaml": plainDatesConfig},
		"/api/v1/config/plan":     {"yaml": "global: {router: {list_backend_models: true}}", "mode": "merge"},
	} {
		t.Run(route, func(t *testing.T) {
			callConfigAPI(t, plainDatesConfig, http.MethodPost, route, body)
		})
	}
}

func TestConfigGetReturnsPlainDatesAsText(t *testing.T) {
	response, _ := callConfigAPI(t, plainDatesConfig, http.MethodGet, "/api/v1/config", nil)
	for _, want := range []string{`"measured_at":"2026-09-09"`, `"api_version":"2024-10-21"`} {
		if !strings.Contains(response.Body.String(), want) {
			t.Errorf("the reply has no %s: %s", want, response.Body)
		}
	}
}

func TestConfigPatchKeepsAPlainOn(t *testing.T) {
	const document = "version: v0.5\nglobal: {router: {clear_route_cache: on}}\nrecipes: [{name: default}]\n"
	_, path := callConfigAPI(t, document, http.MethodPatch, "/api/v1/config",
		map[string]any{"yaml": "global: {router: {list_backend_models: true}}"})
	written, err := config.Parse(path)
	if err != nil {
		t.Fatalf("the Router refuses the written file: %v", err)
	}
	if !written.ClearRouteCache {
		t.Error("clear_route_cache: on is no longer true")
	}
}
