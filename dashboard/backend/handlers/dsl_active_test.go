package handlers

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/dashboard/backend/setupmode"
)

// syntheticRecipeConfig is a valid configuration of recipes recipes, each
// with a keyword signal and decisions decisions over two models.
func syntheticRecipeConfig(recipes, decisions int) string {
	var config strings.Builder
	config.WriteString(`version: v0.5
providers:
  defaults:
    model: model-a
  models:
    - name: model-a
      backend_refs: [{endpoint: 127.0.0.1:8000, provider: vllm}]
    - name: model-b
      backend_refs: [{endpoint: 127.0.0.1:8001, provider: vllm}]
entrypoints:
`)
	for recipe := range recipes {
		fmt.Fprintf(&config, "  - model_names: [\"mix/recipe-%04d\"]\n    recipe: recipe-%04d\n", recipe, recipe)
		if recipe == 0 {
			config.WriteString("    default: true\n")
		}
	}
	config.WriteString("recipes:\n")
	for recipe := range recipes {
		fmt.Fprintf(&config, "  - name: recipe-%04d\n    signals:\n      keywords:\n        - name: intent-%04d\n          operator: OR\n          keywords: [\"alpha %d\", \"beta %d\"]\n    decisions:\n", recipe, recipe, recipe, recipe)
		for decision := range decisions {
			fmt.Fprintf(&config, "      - name: route-%04d-%02d\n        priority: %d\n        rules: {type: keyword, name: intent-%04d}\n        modelRefs: [{model: model-a}, {model: model-b}]\n", recipe, decision, 100+decision, recipe)
		}
	}
	return config.String()
}

func writeConfigFile(t *testing.T, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "config.yaml")
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func getWith(handler http.HandlerFunc, path, ifNoneMatch string, perms ...string) *httptest.ResponseRecorder {
	request := requestAs(path, perms...)
	if ifNoneMatch != "" {
		request.Header.Set("If-None-Match", ifNoneMatch)
	}
	response := httptest.NewRecorder()
	handler(response, request)
	return response
}

// The editor opens a large configuration, 600 recipes and 3,600 decisions,
// from the server's own decompile and parse: nothing comes from the browser,
// a second open is served from the cache, a client holding the view gets 304,
// and a changed configuration gets a new view.
func TestActiveDSLOpensALargeConfigWithoutAnUpload(t *testing.T) {
	path := writeConfigFile(t, syntheticRecipeConfig(600, 6))
	handler := ActiveDSLHandler(path, true)

	start := time.Now()
	first := getWith(handler, "/api/dsl/active", "", "config.read")
	built := time.Since(start)
	if first.Code != http.StatusOK {
		t.Fatalf("status %d: %s", first.Code, first.Body.String())
	}
	var view struct {
		DSL        string                 `json:"dsl"`
		AST        map[string]any         `json:"ast"`
		ErrorCount int                    `json:"errorCount"`
		Error      string                 `json:"error"`
		Readonly   bool                   `json:"readonly"`
		Source     map[string]interface{} `json:"source"`
	}
	if err := json.Unmarshal(first.Body.Bytes(), &view); err != nil {
		t.Fatal(err)
	}
	if view.Error != "" || view.ErrorCount != 0 || view.AST == nil || !view.Readonly {
		t.Fatalf("view error=%q errors=%d ast=%v readonly=%v", view.Error, view.ErrorCount, view.AST != nil, view.Readonly)
	}
	if recipes, _ := view.AST["recipes"].([]any); len(recipes) != 600 || strings.Count(view.DSL, "ROUTE ") != 3600 {
		t.Fatalf("recipes=%d routes=%d", len(recipes), strings.Count(view.DSL, "ROUTE "))
	}
	etag := first.Header().Get("ETag")
	if etag == "" || first.Header().Get("Cache-Control") != "private, no-store" {
		t.Fatalf("etag %q cache-control %q", etag, first.Header().Get("Cache-Control"))
	}

	start = time.Now()
	second := getWith(handler, "/api/dsl/active", "", "config.read")
	if second.Code != http.StatusOK || second.Body.String() != first.Body.String() {
		t.Fatalf("second open status %d differs", second.Code)
	}
	var compressed bytes.Buffer
	zipped := gzip.NewWriter(&compressed)
	_, _ = zipped.Write(first.Body.Bytes())
	_ = zipped.Close()
	t.Logf("%.0f KB config: first open %v, cached %v, %d KB view (%d KB gzipped)", view.Source["bytes"].(float64)/1024, built, time.Since(start), first.Body.Len()/1024, compressed.Len()/1024)

	if revalidated := getWith(handler, "/api/dsl/active", etag, "config.read"); revalidated.Code != http.StatusNotModified || revalidated.Body.Len() != 0 {
		t.Fatalf("revalidation status %d with %d bytes", revalidated.Code, revalidated.Body.Len())
	}
	if err := os.WriteFile(path, []byte(syntheticRecipeConfig(3, 2)), 0o600); err != nil {
		t.Fatal(err)
	}
	changed := getWith(handler, "/api/dsl/active", etag, "config.read")
	if changed.Code != http.StatusOK || changed.Header().Get("ETag") == etag || json.Unmarshal(changed.Body.Bytes(), &view) != nil ||
		strings.Count(view.DSL, "ROUTE ") != 6 {
		t.Fatalf("changed config status %d etag kept=%v routes=%d", changed.Code, changed.Header().Get("ETag") == etag, strings.Count(view.DSL, "ROUTE "))
	}
}

// The YAML view compiles the active configuration on the server too, and
// leaves the AST out of that answer.
func TestActiveDSLCompiledServesTheYAMLView(t *testing.T) {
	path := writeConfigFile(t, syntheticRecipeConfig(4, 2))
	response := getWith(ActiveDSLCompiledHandler(path, true), "/api/dsl/active/compiled", "", "config.read")
	var compiled map[string]any
	if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &compiled) != nil {
		t.Fatalf("status %d: %s", response.Code, response.Body.String())
	}
	if yaml, _ := compiled["yaml"].(string); !strings.Contains(yaml, "recipe-0003") || compiled["ast"] != nil || compiled["error"] != nil {
		t.Fatalf("compiled view: yaml=%d bytes ast=%v error=%v", len(yaml), compiled["ast"] != nil, compiled["error"])
	}
}

// Config views are never stored by the browser, but each carries an entity
// tag per credential view, so a page holding one revalidates it with a 304
// instead of downloading it again; a credential view and a redacted view of
// the same configuration never share a tag.
func TestConfigViewsRevalidateWithoutBeingStored(t *testing.T) {
	path := writeSecretConfig(t, configSecretFixture)
	for _, view := range []struct {
		name    string
		handler http.HandlerFunc
	}{
		{"/api/router/config/all", ConfigHandler(path, false)},
		{"/api/router/config/yaml", ConfigYAMLHandler(path, false)},
		{"/api/dsl/active", ActiveDSLHandler(path, false)},
	} {
		tags := map[bool]string{}
		for _, privileged := range []bool{false, true} {
			perms := []string{"config.read"}
			if privileged {
				perms = append(perms, configSecretPermission)
			}
			response := getWith(view.handler, view.name, "", perms...)
			if response.Code != http.StatusOK || response.Header().Get("Cache-Control") != "private, no-store" {
				t.Fatalf("%s privileged=%v: status %d, Cache-Control %q", view.name, privileged, response.Code, response.Header().Get("Cache-Control"))
			}
			tags[privileged] = response.Header().Get("ETag")
			if again := getWith(view.handler, view.name, "W/"+tags[privileged]+", \"other\"", perms...); again.Code != http.StatusNotModified || again.Body.Len() != 0 {
				t.Errorf("%s privileged=%v: revalidation status %d", view.name, privileged, again.Code)
			}
		}
		if view.name != "/api/dsl/active" && tags[false] == tags[true] {
			t.Errorf("%s: the credential view and the redacted view share a tag", view.name)
		}
	}
}

// The summary names each recipe with its entrypoints' model names and its
// entity counts, built once per revision, and every per-revision read of a
// large configuration after the first is served from memory.
func TestConfigSummaryAndCachedReadsOfALargeConfig(t *testing.T) {
	path := writeConfigFile(t, syntheticRecipeConfig(600, 6))
	response := getWith(ConfigSummaryHandler(path), "/api/router/config/summary", "", "config.read")
	var summary configSummary
	if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &summary) != nil || len(summary.Recipes) != 600 {
		t.Fatalf("status %d: %d recipes", response.Code, len(summary.Recipes))
	}
	want := recipeSummary{Name: "recipe-0007", Entrypoints: []string{"mix/recipe-0007"}, Counts: recipeSummaryCounts{Signals: 1, Decisions: 6, Models: 2}}
	if got := summary.Recipes[7]; got.Name != want.Name || len(got.Entrypoints) != 1 || got.Entrypoints[0] != want.Entrypoints[0] || got.Counts != want.Counts {
		t.Fatalf("recipe 7 = %+v, want %+v", got, want)
	}
	if again := getWith(ConfigSummaryHandler(path), "/api/router/config/summary", response.Header().Get("ETag"), "config.read"); again.Code != http.StatusNotModified {
		t.Fatalf("revalidation status %d", again.Code)
	}

	weightedSummary, err := summarizeConfig([]byte(`
entrypoints:
  - model_names: ["vllm-sr/auto"]
    default: true
    targets:
      - recipe: rsi
        weight: 85
      - recipe: rsi~canary
        weight: 15
recipes:
  - name: rsi
    decisions: []
  - name: rsi~canary
    decisions: []
`))
	if err != nil {
		t.Fatalf("summarizeConfig weighted: %v", err)
	}
	if len(weightedSummary.Recipes) != 2 ||
		len(weightedSummary.Recipes[0].Entrypoints) != 1 || weightedSummary.Recipes[0].Entrypoints[0] != "vllm-sr/auto" ||
		len(weightedSummary.Recipes[1].Entrypoints) != 1 || weightedSummary.Recipes[1].Entrypoints[0] != "vllm-sr/auto" {
		t.Fatalf("unexpected weighted summary: %+v", weightedSummary.Recipes)
	}

	for _, read := range []struct {
		name    string
		handler http.HandlerFunc
	}{
		{"/api/router/config/all", ConfigHandler(path, false)},
		{"/api/router/config/global", RouterDefaultsHandler(path)},
		{"/api/setup/state", SetupStateHandler(path, setupmode.New(path, false))},
	} {
		first := time.Now()
		if response := getWith(read.handler, read.name, "", "config.read"); response.Code != http.StatusOK {
			t.Fatalf("%s: status %d: %s", read.name, response.Code, response.Body.String())
		}
		built := time.Since(first)
		second := time.Now()
		getWith(read.handler, read.name, "", "config.read")
		if cached := time.Since(second); cached > built/2 && cached > 100*time.Millisecond {
			t.Errorf("%s: a second read took %v after a first of %v", read.name, cached, built)
		}
	}
}

// An editor source past the limit is refused with a message the editor
// shows, and the limit takes a large deployment's configuration.
func TestDSLEditorExplainsASourceOverItsLimit(t *testing.T) {
	body, _ := json.Marshal(map[string]string{"source": strings.Repeat("x", maxDSLSourceBytes+1)})
	response := httptest.NewRecorder()
	DSLEditorHandler("decompile")(response, httptest.NewRequest(http.MethodPost, "/api/dsl/decompile", strings.NewReader(string(body))))
	var refusal struct {
		Error      string `json:"error"`
		Bytes      int    `json:"bytes"`
		LimitBytes int    `json:"limit_bytes"`
		Message    string `json:"message"`
	}
	if response.Code != http.StatusRequestEntityTooLarge || json.Unmarshal(response.Body.Bytes(), &refusal) != nil {
		t.Fatalf("status %d: %s", response.Code, response.Body.String())
	}
	if refusal.Error != "source_too_large" || refusal.Bytes != maxDSLSourceBytes+1 || refusal.LimitBytes != maxDSLSourceBytes ||
		!strings.Contains(refusal.Message, "8 MB") {
		t.Fatalf("refusal %+v", refusal)
	}
	if maxDSLSourceBytes < 4<<20 {
		t.Fatalf("limit %d is below a large deployment's configuration", maxDSLSourceBytes)
	}
}
