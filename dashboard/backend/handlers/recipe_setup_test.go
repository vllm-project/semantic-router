package handlers

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strings"
	"sync"
	"testing"

	"github.com/vllm-project/semantic-router/dashboard/backend/auth"
	"github.com/vllm-project/semantic-router/dashboard/backend/recipesetup"
	"github.com/vllm-project/semantic-router/dashboard/backend/setupmode"
)

const recipeSetupTestKey = "sk-recipe-setup-test"

// recipeSetupRuntimeConfig is what the Router runs while the recipe is set
// up: its models are placeholders with no transport.
const recipeSetupRuntimeConfig = `version: v0.5
listeners:
  - name: http-8899
    address: 0.0.0.0
    port: 8899
    timeout: 300s
providers:
  models:
    - name: small
      context_window_size: 32768
      capabilities: [chat, tools]
recipes:
  - name: coding
    decisions:
      - name: implement
        priority: 1
        rules:
          operator: AND
        modelRefs:
          - model: small
entrypoints:
  - model_names: [vllm-sr/coding, vllm-sr/auto]
    recipe: coding
    default: true
`

// fakeRecipeSetupRunner answers as the packaged CLI does, for a recipe with a
// fast and a general level and a refusal.
type fakeRecipeSetupRunner struct {
	mu            sync.Mutex
	composed      []RecipeSetupComposeRequest
	harnessCalls  int
	harnessOutput []byte
}

func (f *fakeRecipeSetupRunner) Describe(_ context.Context, selection recipesetup.Selection, style string) ([]byte, error) {
	agent := recipesetup.Needs{Tools: true, ContextWindow: 16384}
	doc := recipesetup.Document{
		Schema:    recipesetup.DocumentSchema,
		Recipe:    recipesetup.RecipeInfo{ID: selection.Recipe, Title: "Coding", Version: "1.0.0", Entrypoint: "vllm-sr/coding", ModelNames: []string{"vllm-sr/coding", "vllm-sr/auto"}},
		Selection: selection,
		Styles:    []recipesetup.Style{{ID: "frontier-api", Title: "Frontier API"}, {ID: "open-weights", Title: "Open Weights"}},
		Groups: []recipesetup.Group{
			{ID: "fast", Kind: recipesetup.GroupLevel, Title: "Fast", Positions: []recipesetup.Recommendation{{Model: "small"}}, Needs: agent},
			{ID: "general", Kind: recipesetup.GroupLevel, Title: "General", Positions: []recipesetup.Recommendation{{Model: "vendor/general"}, {Model: "big"}}, Needs: agent},
		},
		Decisions: []recipesetup.Decision{
			{Name: "quick", Kind: recipesetup.DecisionFresh, Steps: []recipesetup.Step{{Group: "fast", Slots: []string{"fast"}, Needs: agent}}},
			{Name: "implement", Kind: recipesetup.DecisionFresh, Steps: []recipesetup.Step{{Group: "general", Slots: []string{"general", "general.1"}, Effort: "high", Needs: agent}}},
			{Name: "refuse", Kind: recipesetup.DecisionBlocks},
		},
		Harnesses: []recipesetup.Harness{{ID: "claude-code", Title: "Claude Code", Command: "vllm-sr connect claude-code --check"}},
	}
	if style == "open-weights" {
		doc.Groups[1].Positions[0].Model = "open/general"
	}
	return json.Marshal(doc)
}

// Compose writes a config whose quick and implement decisions take each
// group's live models, as the recipes' composer would.
func (f *fakeRecipeSetupRunner) Compose(_ context.Context, request RecipeSetupComposeRequest) ([]byte, error) {
	f.mu.Lock()
	f.composed = append(f.composed, request)
	f.mu.Unlock()
	var config strings.Builder
	config.WriteString("version: v0.5\nlisteners:\n  - name: http-8899\n    address: 0.0.0.0\n    port: 8899\n    timeout: 300s\nproviders:\n  models:\n")
	seen := map[string]bool{}
	taken := map[string]bool{}
	groups := make([]string, 0, len(request.Groups))
	for group := range request.Groups {
		groups = append(groups, group)
	}
	sort.Strings(groups)
	for _, group := range groups {
		for _, model := range request.Groups[group] {
			if seen[model.Name] {
				continue
			}
			seen[model.Name] = true
			taken[model.Name], taken[model.ProviderModelID] = true, true
			fmt.Fprintf(&config, "    - name: %s\n      provider_model_id: %s\n      context_window_size: %d\n      capabilities: [%s]\n      backend_refs:\n        - name: %s\n          provider: %s\n          endpoint: %s\n          auth:\n            api_key_file: %s\n",
				model.Name, model.ProviderModelID, model.Facts.ContextWindowSize, strings.Join(model.Facts.Capabilities, ", "),
				"gw", model.Provider, model.BaseURL, model.APIKeyFile)
		}
	}
	config.WriteString("recipes:\n  - name: coding\n    decisions:\n")
	for _, decision := range []struct{ name, group string }{{"quick", "fast"}, {"implement", "general"}} {
		fmt.Fprintf(&config, "      - name: %s\n        priority: 1\n        rules:\n          operator: AND\n        modelRefs:\n", decision.name)
		for _, model := range request.Groups[decision.group] {
			fmt.Fprintf(&config, "          - model: %s\n", model.Name)
		}
	}
	// The composer publishes the recipe without a name a model takes.
	var published []string
	for _, name := range []string{"vllm-sr/coding", "vllm-sr/auto"} {
		if !taken[name] {
			published = append(published, name)
		}
	}
	fmt.Fprintf(&config, "entrypoints:\n  - model_names: [%s]\n    recipe: coding\n    default: true\n", strings.Join(published, ", "))
	return []byte(config.String()), nil
}

// fakeChatSource is an OpenAI-compatible source that lists two models, answers
// with the right key only, and calls a tool when it is given one.
func fakeChatSource(t *testing.T) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer "+recipeSetupTestKey {
			http.Error(w, `{"error":"unauthorized"}`, http.StatusUnauthorized)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/v1/models":
			_, _ = io.WriteString(w, `{"data":[{"id":"small","max_model_len":32768},{"id":"big","max_model_len":131072}]}`)
		case "/v1/chat/completions":
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			if _, tools := body["tools"]; tools {
				_, _ = io.WriteString(w, `{"choices":[{"message":{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_time","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}`)
				return
			}
			_, _ = io.WriteString(w, `{"choices":[{"message":{"role":"assistant","content":"OK"},"finish_reason":"stop"}]}`)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(server.Close)
	return server
}

type recipeSetupFixture struct {
	t          *testing.T
	dir        string
	configPath string
	service    *RecipeSetupService
	runner     *fakeRecipeSetupRunner
	resolver   *setupmode.Resolver
}

func newRecipeSetupFixture(t *testing.T) *recipeSetupFixture {
	t.Helper()
	dir := t.TempDir()
	configPath := filepath.Join(dir, "runtime-config.yaml")
	if err := os.WriteFile(configPath, []byte(recipeSetupRuntimeConfig), 0o600); err != nil {
		t.Fatal(err)
	}
	marker := `{"recipe":"coding","version":"1.0.0","style":"frontier-api","decision_model":"vllm-sr/d3-turbo","platform":"cpu"}`
	if err := os.WriteFile(recipesetup.MarkerPath(configPath), []byte(marker), 0o600); err != nil {
		t.Fatal(err)
	}
	original := propagateConfig
	t.Cleanup(func() { propagateConfig = original })
	propagateConfig = func(string, string) error { return nil }
	resolver := setupmode.New(configPath, false)
	runner := &fakeRecipeSetupRunner{}
	service := NewRecipeSetupService(configPath, dir, false, resolver, runner, "")
	return &recipeSetupFixture{t: t, dir: dir, configPath: configPath, service: service, runner: runner, resolver: resolver}
}

// call sends a request as an administrator who may read config secrets.
func (f *recipeSetupFixture) call(handler http.HandlerFunc, method, path string, body any) *httptest.ResponseRecorder {
	f.t.Helper()
	var reader io.Reader = http.NoBody
	if body != nil {
		encoded, err := json.Marshal(body)
		if err != nil {
			f.t.Fatal(err)
		}
		reader = bytes.NewReader(encoded)
	}
	request := httptest.NewRequest(method, path, reader)
	request = request.WithContext(auth.WithAuthContext(request.Context(), auth.AuthContext{
		UserID: "admin", Perms: map[string]bool{auth.PermConfigWrite: true, auth.PermConfigDeploy: true, auth.PermConfigSecretsRead: true},
	}))
	recorder := httptest.NewRecorder()
	handler(recorder, request)
	return recorder
}

func decodeView(t *testing.T, recorder *httptest.ResponseRecorder) RecipeSetupView {
	t.Helper()
	if recorder.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", recorder.Code, recorder.Body.String())
	}
	var view RecipeSetupView
	if err := json.Unmarshal(recorder.Body.Bytes(), &view); err != nil {
		t.Fatalf("decode view: %v", err)
	}
	return view
}

func TestRecipeSetupWithoutAMarkerAnswersConflict(t *testing.T) {
	fixture := newRecipeSetupFixture(t)
	if err := recipesetup.RemoveMarker(fixture.configPath); err != nil {
		t.Fatal(err)
	}
	recorder := fixture.call(fixture.service.View, http.MethodGet, "/api/setup/recipe", nil)
	if recorder.Code != http.StatusConflict || !strings.Contains(recorder.Body.String(), "no_recipe_setup") {
		t.Fatalf("status = %d, body = %s; want 409 no_recipe_setup", recorder.Code, recorder.Body.String())
	}
}

func TestRecipeSetupStartsWithEveryModelDecisionWaiting(t *testing.T) {
	fixture := newRecipeSetupFixture(t)
	view := decodeView(t, fixture.call(fixture.service.View, http.MethodGet, "/api/setup/recipe", nil))
	if view.Readiness.Total != 2 || view.Readiness.Ready != 0 || view.Readiness.Exempt != 1 || view.Readiness.CanActivate {
		t.Fatalf("readiness = %+v, want 0 of 2 ready and the refusal exempt", view.Readiness)
	}
	if view.Style != "frontier-api" || view.Document.Recipe.ID != "coding" {
		t.Fatalf("view = style %q recipe %q", view.Style, view.Document.Recipe.ID)
	}
}

func TestAConnectionKeepsItsKeyInTheKeyStoreAndBindsWhatItServes(t *testing.T) {
	fixture := newRecipeSetupFixture(t)
	source := fakeChatSource(t)
	recorder := fixture.call(fixture.service.SaveConnection, http.MethodPost, "/api/setup/recipe/connections", RecipeSetupConnectionRequest{
		Name: "Lab gateway", Provider: "openai-compatible", BaseURL: source.URL + "/v1", APIKey: recipeSetupTestKey,
	})
	if strings.Contains(recorder.Body.String(), recipeSetupTestKey) {
		t.Fatal("the connection response echoes its key")
	}
	var response RecipeSetupConnectionResponse
	if recorder.Code != http.StatusOK || json.Unmarshal(recorder.Body.Bytes(), &response) != nil {
		t.Fatalf("status = %d, body = %s", recorder.Code, recorder.Body.String())
	}
	connection := response.Connections[0]
	if !connection.HasCredential || connection.ID != "lab-gateway" || len(connection.Models) != 2 || connection.ModelContext["big"] != 131072 {
		t.Fatalf("connection = %+v, want a keyed connection listing two models with their context windows", connection)
	}
	// The recommendations it serves by id: fast's small and general's second, big.
	if strings.Join(response.AutoBound, ",") != "fast.0,general.1" {
		t.Fatalf("auto_bound = %v, want fast.0 and general.1", response.AutoBound)
	}
	draft, err := os.ReadFile(filepath.Join(fixture.dir, "recipe-setup", "draft.json"))
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(draft, []byte(recipeSetupTestKey)) {
		t.Fatal("the draft holds the key itself")
	}
	keys, err := filepath.Glob(filepath.Join(fixture.dir, "provider-keys", "key-*"))
	if err != nil || len(keys) != 1 {
		t.Fatalf("key files = %v, %v; want one", keys, err)
	}
	stored, _ := os.ReadFile(keys[0])
	if string(stored) != recipeSetupTestKey {
		t.Fatal("the key store does not hold the key")
	}
}

func TestEditingAConnectionsAddressNeedsItsKeyAgain(t *testing.T) {
	fixture := newRecipeSetupFixture(t)
	source := fakeChatSource(t)
	decodeView(t, fixture.call(fixture.service.SaveConnection, http.MethodPost, "/api/setup/recipe/connections", RecipeSetupConnectionRequest{
		Name: "Lab", Provider: "openai-compatible", BaseURL: source.URL + "/v1", APIKey: recipeSetupTestKey,
	}))
	request := httptest.NewRequest(http.MethodPost, "/api/setup/recipe/connections", strings.NewReader(
		`{"id":"lab","name":"Lab","provider":"openai-compatible","base_url":"http://127.0.0.1:9/v1"}`))
	request = request.WithContext(auth.WithAuthContext(request.Context(), auth.AuthContext{Perms: map[string]bool{auth.PermConfigWrite: true}}))
	recorder := httptest.NewRecorder()
	fixture.service.SaveConnection(recorder, request)
	if recorder.Code != http.StatusForbidden || !strings.Contains(recorder.Body.String(), "key_destination_changed") {
		t.Fatalf("status = %d, body = %s; want 403 key_destination_changed", recorder.Code, recorder.Body.String())
	}
}

func TestACloudProviderStaysOnItsOwnAddress(t *testing.T) {
	fixture := newRecipeSetupFixture(t)
	recorder := fixture.call(fixture.service.SaveConnection, http.MethodPost, "/api/setup/recipe/connections", RecipeSetupConnectionRequest{
		Name: "Proxy", Provider: "anthropic", BaseURL: "https://proxy.example.com", APIKey: "x",
	})
	if recorder.Code != http.StatusBadRequest || !strings.Contains(recorder.Body.String(), "Anthropic Compatible") {
		t.Fatalf("status = %d, body = %s; want 400 pointing to the compatible provider", recorder.Code, recorder.Body.String())
	}
}

func TestTestCallsMakeBoundModelsLiveAndActivationFollowsTheRule(t *testing.T) {
	fixture := newRecipeSetupFixture(t)
	source := fakeChatSource(t)
	decodeView(t, fixture.call(fixture.service.SaveConnection, http.MethodPost, "/api/setup/recipe/connections", RecipeSetupConnectionRequest{
		Name: "Lab", Provider: "openai-compatible", BaseURL: source.URL + "/v1", APIKey: recipeSetupTestKey,
	}))
	view := decodeView(t, fixture.call(fixture.service.Test, http.MethodPost, "/api/setup/recipe/test", RecipeSetupTestRequest{}))
	if view.Readiness.Ready != 2 || !view.Readiness.CanActivate {
		t.Fatalf("readiness after the tests = %+v, want both model decisions live", view.Readiness)
	}
	for _, result := range view.Tests {
		if !result.OK || result.Tools == nil || !result.Tools.OK {
			t.Fatalf("test result = %+v, want a reply and a tool call", result)
		}
	}

	// Unbinding the fast level leaves quick without a model: activation refuses.
	decodeView(t, fixture.call(fixture.service.Unbind, http.MethodPost, "/api/setup/recipe/unbind", RecipeSetupSlotRequest{Slot: "fast.0"}))
	refused := fixture.call(fixture.service.Activate, http.MethodPost, "/api/setup/recipe/activate", nil)
	var refusal RecipeSetupActivationRefusal
	if refused.Code != http.StatusConflict || json.Unmarshal(refused.Body.Bytes(), &refusal) != nil || refusal.Readiness.Ready != 1 {
		t.Fatalf("status = %d, body = %s; want 409 with 1 of 2 ready", refused.Code, refused.Body.String())
	}
	if _, err := os.Stat(recipesetup.MarkerPath(fixture.configPath)); err != nil {
		t.Fatal("a refused activation ended the setup")
	}

	decodeView(t, fixture.call(fixture.service.Bind, http.MethodPost, "/api/setup/recipe/bind", RecipeSetupBindRequest{
		Slot: "fast.0", Connection: "lab", Model: "small",
	}))
	activated := fixture.call(fixture.service.Activate, http.MethodPost, "/api/setup/recipe/activate", nil)
	if activated.Code != http.StatusOK {
		t.Fatalf("activate status = %d, body = %s", activated.Code, activated.Body.String())
	}
	var response RecipeSetupActivateResponse
	if err := json.Unmarshal(activated.Body.Bytes(), &response); err != nil || response.Status != "success" {
		t.Fatalf("activate = %+v, %v", response, err)
	}
	if len(response.Connect.Harnesses) != 1 || response.Connect.ModelNames[0] != "vllm-sr/coding" {
		t.Fatalf("connect = %+v", response.Connect)
	}
	saved, err := os.ReadFile(fixture.configPath)
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(saved, []byte(recipeSetupTestKey)) || !bytes.Contains(saved, []byte("api_key_file:")) {
		t.Fatalf("saved config holds the key, or no key reference:\n%s", saved)
	}
	if _, err := os.Stat(recipesetup.MarkerPath(fixture.configPath)); !os.IsNotExist(err) {
		t.Fatal("activation left the recipe setup marker")
	}
	if fixture.resolver.Active() {
		t.Fatal("setup mode is still on after activation")
	}
	// The composer got each group's live models, the tested tool call declared.
	request := fixture.runner.composed[len(fixture.runner.composed)-1]
	if len(request.Groups["fast"]) != 1 || len(request.Groups["general"]) != 1 {
		t.Fatalf("composed groups = %+v", request.Groups)
	}
	if facts := request.Groups["general"][0].Facts; facts.ContextWindowSize != 131072 || !strings.Contains(strings.Join(facts.Capabilities, ","), "tools") {
		t.Fatalf("general's facts = %+v, want the listed context window and tools", facts)
	}
}

func TestABatchNamingASlotTheRecipeLacksBindsNothing(t *testing.T) {
	fixture := newRecipeSetupFixture(t)
	source := fakeChatSource(t)
	before := decodeView(t, fixture.call(fixture.service.SaveConnection, http.MethodPost, "/api/setup/recipe/connections", RecipeSetupConnectionRequest{
		Name: "Lab", Provider: "openai-compatible", BaseURL: source.URL + "/v1", APIKey: recipeSetupTestKey,
	}))
	refused := fixture.call(fixture.service.Bind, http.MethodPost, "/api/setup/recipe/bind", RecipeSetupBindRequest{
		Slots: []string{"fast.0", "fast.9"}, Connection: "lab", Model: "big",
	})
	if refused.Code != http.StatusBadRequest || !strings.Contains(refused.Body.String(), "fast.9") {
		t.Fatalf("status = %d, body = %s; want 400 naming fast.9", refused.Code, refused.Body.String())
	}
	after := decodeView(t, fixture.call(fixture.service.View, http.MethodGet, "/api/setup/recipe", nil))
	if !reflect.DeepEqual(after.Bindings, before.Bindings) {
		t.Fatalf("bindings = %+v, want them as before the refused batch: %+v", after.Bindings, before.Bindings)
	}
}

func TestAFailingSourceKeepsItsDecisionsWaiting(t *testing.T) {
	fixture := newRecipeSetupFixture(t)
	source := fakeChatSource(t)
	decodeView(t, fixture.call(fixture.service.SaveConnection, http.MethodPost, "/api/setup/recipe/connections", RecipeSetupConnectionRequest{
		Name: "Lab", Provider: "openai-compatible", BaseURL: source.URL + "/v1", APIKey: "wrong-key",
	}))
	decodeView(t, fixture.call(fixture.service.Bind, http.MethodPost, "/api/setup/recipe/bind", RecipeSetupBindRequest{
		Slot: "fast.0", Connection: "lab", Model: "small", Facts: &recipesetup.ModelFacts{ContextWindowSize: 32768},
	}))
	view := decodeView(t, fixture.call(fixture.service.Test, http.MethodPost, "/api/setup/recipe/test", RecipeSetupTestRequest{Slots: []string{"fast.0"}}))
	if len(view.Tests) != 1 || view.Tests[0].OK || view.Tests[0].Reply.Code != "provider_rejected" {
		t.Fatalf("tests = %+v, want one failed reply", view.Tests)
	}
	if want := "The source refused the key (HTTP 401): edit the connection and enter its key again."; view.Tests[0].Reply.Message != want {
		t.Fatalf("reply message = %q, want %q", view.Tests[0].Reply.Message, want)
	}
	for _, decision := range view.Readiness.Decisions {
		if decision.Name == "quick" && decision.State != recipesetup.DecisionFailing {
			t.Fatalf("quick = %+v, want failing", decision)
		}
	}
}

func TestSwitchingTheStyleKeepsBindings(t *testing.T) {
	fixture := newRecipeSetupFixture(t)
	source := fakeChatSource(t)
	decodeView(t, fixture.call(fixture.service.SaveConnection, http.MethodPost, "/api/setup/recipe/connections", RecipeSetupConnectionRequest{
		Name: "Lab", Provider: "openai-compatible", BaseURL: source.URL + "/v1", APIKey: recipeSetupTestKey,
	}))
	view := decodeView(t, fixture.call(fixture.service.SetStyle, http.MethodPost, "/api/setup/recipe/style", RecipeSetupStyleRequest{Style: "open-weights"}))
	if view.Style != "open-weights" || view.Document.Groups[1].Positions[0].Model != "open/general" {
		t.Fatalf("style %q, general's first recommendation %q", view.Style, view.Document.Groups[1].Positions[0].Model)
	}
	if _, kept := view.Bindings["fast.0"]; !kept {
		t.Fatal("switching the style dropped a binding")
	}
	unknown := fixture.call(fixture.service.SetStyle, http.MethodPost, "/api/setup/recipe/style", RecipeSetupStyleRequest{Style: "nope"})
	if unknown.Code != http.StatusBadRequest {
		t.Fatalf("unknown style status = %d, want 400", unknown.Code)
	}
}
