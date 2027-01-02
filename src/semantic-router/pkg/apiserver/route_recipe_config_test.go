//go:build !windows

package apiserver

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestRecipeLifecycleRequiresFreshETagAndProtectsReferences(t *testing.T) {
	configPath := writeDeployTestBaseConfig(t)
	server := &ClassificationAPIServer{configPath: configPath}
	etag := initialRecipeCollectionETag(t, server)

	createBody := recipeMutationRequest{
		Description: stringPointer("Managed test recipe"),
		Profile:     managedTestProfile("managed_route"),
		Entrypoints: stringSlicePointer([]string{"vllm-sr/managed"}),
	}
	missingPrecondition := executeRecipePut(t, server, "managed", createBody, "")
	requireRecipeResponseCode(t, missingPrecondition, configPreconditionRequiredStatus, "missing If-Match")

	created := executeRecipePut(t, server, "managed", createBody, etag)
	requireRecipeResponseCode(t, created, http.StatusCreated, "create recipe")
	createdETag := requireAdvancedRecipeETag(t, created, etag)
	requireManagedRecipeConfig(t, configPath)

	staleUpdate := executeRecipePut(t, server, "managed", createBody, etag)
	requireRecipeResponseCode(t, staleUpdate, http.StatusPreconditionFailed, "stale update")

	deleteReferenced := executeRecipeDelete(t, server, "managed", createdETag)
	requireRecipeResponseCode(t, deleteReferenced, http.StatusConflict, "referenced delete")

	detachBody := createBody
	detachBody.Entrypoints = stringSlicePointer([]string{})
	detached := executeRecipePut(t, server, "managed", detachBody, createdETag)
	requireRecipeResponseCode(t, detached, http.StatusOK, "detach recipe entrypoint")

	deleted := executeRecipeDelete(t, server, "managed", detached.Header().Get("ETag"))
	requireRecipeResponseCode(t, deleted, http.StatusOK, "delete recipe")
	requireRecipeAbsent(t, configPath, "managed")
}

func initialRecipeCollectionETag(t *testing.T, server *ClassificationAPIServer) string {
	t.Helper()
	req := httptest.NewRequest(http.MethodGet, "/api/v1/config/recipes", nil)
	rr := httptest.NewRecorder()
	server.handleListRecipes(rr, req)
	requireRecipeResponseCode(t, rr, http.StatusOK, "list recipes")

	etag := rr.Header().Get("ETag")
	if etag == "" {
		t.Fatal("list recipes did not return an ETag")
	}
	var collection recipeCollectionResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &collection); err != nil {
		t.Fatalf("decode recipe collection: %v", err)
	}
	if len(collection.Recipes) != 1 || collection.Recipes[0].Name != "default" {
		t.Fatalf("unexpected initial recipes: %+v", collection.Recipes)
	}
	return etag
}

func requireRecipeResponseCode(t *testing.T, rr *httptest.ResponseRecorder, want int, action string) {
	t.Helper()
	if rr.Code != want {
		t.Fatalf("%s: status=%d, want=%d body=%s", action, rr.Code, want, rr.Body.String())
	}
}

func requireAdvancedRecipeETag(t *testing.T, rr *httptest.ResponseRecorder, previous string) string {
	t.Helper()
	etag := rr.Header().Get("ETag")
	if etag == "" || etag == previous {
		t.Fatalf("recipe mutation did not advance ETag: before=%q after=%q", previous, etag)
	}
	return etag
}

func requireManagedRecipeConfig(t *testing.T, configPath string) {
	t.Helper()
	parsed, err := config.Parse(configPath)
	if err != nil {
		t.Fatalf("parse config after recipe create: %v", err)
	}
	if recipe, ok := parsed.RecipeByName("managed"); !ok || len(recipe.Profile.Decisions) != 1 {
		t.Fatalf("managed recipe was not created: %+v", recipe)
	}
	if recipe, ok := parsed.RecipeForRequestModel("vllm-sr/managed"); !ok || recipe.Name != "managed" {
		t.Fatalf("managed entrypoint was not created: %+v", recipe)
	}
	if recipe, ok := parsed.RecipeForRequestModel(config.DefaultEntrypointModel); !ok || recipe.Name != "default" || parsed.DefaultRecipe().Name != "default" {
		t.Fatalf("the first recipe stopped being the default once a second joined it: %+v", recipe)
	}
}

func requireRecipeAbsent(t *testing.T, configPath, recipeName string) {
	t.Helper()
	parsed, err := config.Parse(configPath)
	if err != nil {
		t.Fatalf("parse config after recipe delete: %v", err)
	}
	if _, ok := parsed.RecipeByName(config.RecipeName(recipeName)); ok {
		t.Fatalf("recipe %q still exists after delete", recipeName)
	}
}

func TestValidateRecipeDoesNotWriteConfig(t *testing.T) {
	configPath := writeDeployTestBaseConfig(t)
	server := &ClassificationAPIServer{configPath: configPath}
	originalETag := configDocumentETag(mustReadFile(t, configPath))

	body := recipeMutationRequest{
		Name:        "preview",
		Description: stringPointer("Preview recipe"),
		Profile:     managedTestProfile("preview_route"),
		Entrypoints: stringSlicePointer([]string{"vllm-sr/preview"}),
	}
	payload, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("marshal validate request: %v", err)
	}
	req := httptest.NewRequest(http.MethodPost, "/api/v1/config/recipes/validate", bytes.NewReader(payload))
	req.Header.Set("Content-Type", "application/json")
	rr := httptest.NewRecorder()
	server.handleValidateRecipe(rr, req)
	if rr.Code != http.StatusOK {
		t.Fatalf("validate recipe: status=%d body=%s", rr.Code, rr.Body.String())
	}
	if got := configDocumentETag(mustReadFile(t, configPath)); got != originalETag {
		t.Fatalf("validate-only request changed config: before=%s after=%s", originalETag, got)
	}
}

func TestValidateRecipeRejectsUnknownFields(t *testing.T) {
	configPath := writeDeployTestBaseConfig(t)
	server := &ClassificationAPIServer{configPath: configPath}
	req := httptest.NewRequest(
		http.MethodPost,
		"/api/v1/config/recipes/validate",
		bytes.NewBufferString(`{"name":"preview","profile":{"strategy":"priority","decisions":[]},"legacy":true}`),
	)
	req.Header.Set("Content-Type", "application/json")
	rr := httptest.NewRecorder()

	server.handleValidateRecipe(rr, req)

	if rr.Code != http.StatusBadRequest || !strings.Contains(rr.Body.String(), "unknown field") {
		t.Fatalf("status=%d body=%s", rr.Code, rr.Body.String())
	}
}

func TestRecipeValidateRouteIsReadOnly(t *testing.T) {
	for _, route := range apiRecipeRoutes() {
		if route.Path != apiRecipesPath+"/validate" || route.Method != http.MethodPost {
			continue
		}
		if route.Permission != PermConfigRead {
			t.Fatalf("permission = %q, want %q", route.Permission, PermConfigRead)
		}
		if route.Sensitivity != SensitivityConfig {
			t.Fatalf("sensitivity = %q, want %q", route.Sensitivity, SensitivityConfig)
		}
		if route.AuditAction != "" {
			t.Fatalf("audit action = %q, want no mutation audit", route.AuditAction)
		}
		return
	}
	t.Fatal("recipe validation route not found")
}

func executeRecipePut(
	t *testing.T,
	server *ClassificationAPIServer,
	name string,
	body recipeMutationRequest,
	etag string,
) *httptest.ResponseRecorder {
	t.Helper()
	payload, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("marshal recipe request: %v", err)
	}
	req := httptest.NewRequest(http.MethodPut, "/api/v1/config/recipes/"+name, bytes.NewReader(payload))
	req.SetPathValue("name", name)
	req.Header.Set("Content-Type", "application/json")
	if etag != "" {
		req.Header.Set("If-Match", etag)
	}
	rr := httptest.NewRecorder()
	server.handlePutRecipe(rr, req)
	return rr
}

func executeRecipeDelete(
	t *testing.T,
	server *ClassificationAPIServer,
	name string,
	etag string,
) *httptest.ResponseRecorder {
	t.Helper()
	req := httptest.NewRequest(http.MethodDelete, "/api/v1/config/recipes/"+name, nil)
	req.SetPathValue("name", name)
	req.Header.Set("If-Match", etag)
	rr := httptest.NewRecorder()
	server.handleDeleteRecipe(rr, req)
	return rr
}

func managedTestProfile(decisionName string) map[string]any {
	return map[string]any{
		"strategy": "priority",
		"decisions": []any{
			map[string]any{
				"name":     decisionName,
				"priority": 100,
				"rules": map[string]any{
					"operator":   "AND",
					"conditions": []any{},
				},
				"modelRefs": []any{map[string]any{"model": "qwen-test"}},
				"algorithm": map[string]any{"type": "static"},
			},
		},
	}
}

func stringPointer(value string) *string { return &value }

func stringSlicePointer(value []string) *[]string { return &value }

func mustReadFile(t *testing.T, path string) []byte {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	return data
}

func TestDefaultRecipeEntrypointsOverrideAndReset(t *testing.T) {
	recipe := managedTestProfile("default-route")
	recipe["name"] = "default"
	doc := map[string]any{"recipes": []any{recipe}}
	original := collectManagedRecipes(doc)[0]
	if original.EntrypointSource != config.EntrypointBuiltin || len(original.Entrypoints) != 1 || original.Entrypoints[0] != config.DefaultEntrypointModel {
		t.Fatalf("builtin default=%+v", original)
	}
	_, err := applyRecipeMutation(doc, "default", recipeMutationRequest{Profile: managedTestProfile("default-route"), Entrypoints: stringSlicePointer([]string{"our/route", "MoM"})})
	if err != nil {
		t.Fatal(err)
	}
	changed := collectManagedRecipes(doc)[0]
	if changed.EntrypointSource != config.EntrypointExplicit || len(changed.Entrypoints) != 2 || changed.Entrypoints[0] != "our/route" {
		t.Fatalf("override=%+v", changed)
	}
	_, err = applyRecipeMutation(doc, "default", recipeMutationRequest{Profile: managedTestProfile("default-route"), Entrypoints: stringSlicePointer([]string{})})
	if err != nil {
		t.Fatal(err)
	}
	restored := collectManagedRecipes(doc)[0]
	if restored.EntrypointSource != config.EntrypointBuiltin || len(restored.Entrypoints) != 1 || restored.Entrypoints[0] != config.DefaultEntrypointModel {
		t.Fatalf("reset=%+v", restored)
	}
	if len(sequenceValue(doc["entrypoints"])) != 0 {
		t.Fatal("reset persisted the builtin mapping as user configuration")
	}
}

func TestWeightedEntrypointRecipeListingAndDeleteProtection(t *testing.T) {
	configPath := writeDeployTestBaseConfig(t)
	// Replace single-recipe config with two recipes served via a weighted default entrypoint.
	weightedYAML := `version: v0.5
providers:
  defaults:
    model: qwen-test
  models:
    - name: qwen-test
      backend_refs:
        - endpoint: 127.0.0.1:8000
          provider: vllm
recipes:
  - name: rsi
    strategy: priority
    decisions:
      - name: base_route
        priority: 100
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: qwen-test
        algorithm:
          type: static
  - name: rsi~canary
    strategy: priority
    decisions:
      - name: canary_route
        priority: 100
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: qwen-test
        algorithm:
          type: static
entrypoints:
  - model_names: ["vllm-sr/auto"]
    default: true
    targets:
      - recipe: rsi
        weight: 90
      - recipe: rsi~canary
        weight: 10
`
	if err := os.WriteFile(configPath, []byte(weightedYAML), 0o600); err != nil {
		t.Fatalf("write weighted config: %v", err)
	}
	server := &ClassificationAPIServer{configPath: configPath}

	listReq := httptest.NewRequest(http.MethodGet, "/api/v1/config/recipes", nil)
	listRR := httptest.NewRecorder()
	server.handleListRecipes(listRR, listReq)
	requireRecipeResponseCode(t, listRR, http.StatusOK, "list weighted recipes")

	etag := listRR.Header().Get("ETag")
	var collection recipeCollectionResponse
	if err := json.Unmarshal(listRR.Body.Bytes(), &collection); err != nil {
		t.Fatalf("decode collection: %v", err)
	}
	byName := map[string]managedRecipeRecord{}
	for _, r := range collection.Recipes {
		byName[r.Name] = r
	}
	if !byName["rsi"].Default || byName["rsi"].Deletable {
		t.Fatalf("expected rsi to be default and non-deletable, got %+v", byName["rsi"])
	}
	if len(byName["rsi"].Entrypoints) != 1 || byName["rsi"].Entrypoints[0] != "vllm-sr/auto" {
		t.Fatalf("rsi entrypoints = %v, want [vllm-sr/auto]", byName["rsi"].Entrypoints)
	}
	if byName["rsi~canary"].Default || len(byName["rsi~canary"].Entrypoints) != 1 || byName["rsi~canary"].Entrypoints[0] != "vllm-sr/auto" {
		t.Fatalf("unexpected rsi~canary record: %+v", byName["rsi~canary"])
	}

	// Deleting primary default recipe must fail with DEFAULT_RECIPE_REQUIRED.
	delDefault := executeRecipeDelete(t, server, "rsi", etag)
	requireRecipeResponseCode(t, delDefault, http.StatusConflict, "delete weighted default recipe")
	if !strings.Contains(delDefault.Body.String(), "DEFAULT_RECIPE_REQUIRED") {
		t.Fatalf("expected DEFAULT_RECIPE_REQUIRED, got %s", delDefault.Body.String())
	}

	// Deleting canary target while referenced must fail with RECIPE_IN_USE.
	delCanary := executeRecipeDelete(t, server, "rsi~canary", etag)
	requireRecipeResponseCode(t, delCanary, http.StatusConflict, "delete weighted canary recipe")
	if !strings.Contains(delCanary.Body.String(), "RECIPE_IN_USE") {
		t.Fatalf("expected RECIPE_IN_USE, got %s", delCanary.Body.String())
	}

	// Detaching canary target collapses weighted entrypoint back to rsi and lets canary delete succeed.
	detach := executeRecipePut(t, server, "rsi~canary", recipeMutationRequest{
		Profile:     managedTestProfile("canary_route"),
		Entrypoints: stringSlicePointer([]string{}),
	}, etag)
	requireRecipeResponseCode(t, detach, http.StatusOK, "detach canary recipe")

	deleted := executeRecipeDelete(t, server, "rsi~canary", detach.Header().Get("ETag"))
	requireRecipeResponseCode(t, deleted, http.StatusOK, "delete detached canary recipe")
	requireRecipeAbsent(t, configPath, "rsi~canary")
}

func TestWeightedEntrypointRecipePutRejectsRenameAndPreservesOptions(t *testing.T) {
	configPath := writeDeployTestBaseConfig(t)
	weightedYAML := `version: v0.5
providers:
  defaults:
    model: qwen-test
  models:
    - name: qwen-test
      backend_refs:
        - endpoint: 127.0.0.1:8000
          provider: vllm
recipes:
  - name: rsi
    strategy: priority
    decisions:
      - name: base_route
        priority: 100
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: qwen-test
        algorithm:
          type: static
  - name: rsi~canary
    strategy: priority
    decisions:
      - name: canary_route
        priority: 100
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: qwen-test
        algorithm:
          type: static
entrypoints:
  - model_names: ["vllm-sr/auto"]
    default: true
    reasoning_effort_policy: never
    allow_lossy_translation: []
    targets:
      - recipe: rsi
        weight: 90
      - recipe: rsi~canary
        weight: 10
`
	if err := os.WriteFile(configPath, []byte(weightedYAML), 0o600); err != nil {
		t.Fatalf("write weighted config: %v", err)
	}
	server := &ClassificationAPIServer{configPath: configPath}

	listReq := httptest.NewRequest(http.MethodGet, "/api/v1/config/recipes", nil)
	listRR := httptest.NewRecorder()
	server.handleListRecipes(listRR, listReq)
	requireRecipeResponseCode(t, listRR, http.StatusOK, "list weighted recipes")
	etag := listRR.Header().Get("ETag")

	// Renaming either weighted target via recipe PUT must be rejected without
	// dropping entrypoint options or mutating the weighted mapping on disk.
	for _, tc := range []struct {
		recipeName   string
		decisionName string
	}{
		{recipeName: "rsi", decisionName: "base_route"},
		{recipeName: "rsi~canary", decisionName: "canary_route"},
	} {
		rr := executeRecipePut(t, server, tc.recipeName, recipeMutationRequest{
			Profile:     managedTestProfile(tc.decisionName),
			Entrypoints: stringSlicePointer([]string{"vllm-sr/new"}),
		}, etag)
		requireRecipeResponseCode(t, rr, http.StatusBadRequest, "rename weighted target "+tc.recipeName)
		if !strings.Contains(rr.Body.String(), "weighted entrypoint") {
			t.Fatalf("rename %s: expected weighted entrypoint error, got %s", tc.recipeName, rr.Body.String())
		}

		parsed, err := config.Parse(configPath)
		if err != nil {
			t.Fatalf("parse config after rejected rename of %s: %v", tc.recipeName, err)
		}
		ep, ok := parsed.ResolveEntrypoint(config.ChatAPI, "vllm-sr/auto")
		if !ok || len(ep.Targets) != 2 || ep.ReasoningEffortPolicy != config.ReasoningEffortNever || ep.AllowLossyTranslation == nil || len(*ep.AllowLossyTranslation) != 0 {
			t.Fatalf("rejected rename of %s mutated entrypoint: %+v (ok=%v)", tc.recipeName, ep, ok)
		}
	}

	// Same-names PUT succeeds and keeps weighted targets and all options intact.
	sameNames := executeRecipePut(t, server, "rsi", recipeMutationRequest{
		Profile:     managedTestProfile("base_route"),
		Entrypoints: stringSlicePointer([]string{"vllm-sr/auto"}),
	}, etag)
	requireRecipeResponseCode(t, sameNames, http.StatusOK, "same-names PUT on weighted target")
	parsed, err := config.Parse(configPath)
	if err != nil {
		t.Fatalf("parse config after same-names PUT: %v", err)
	}
	ep, ok := parsed.ResolveEntrypoint(config.ChatAPI, "vllm-sr/auto")
	if !ok || len(ep.Targets) != 2 || ep.ReasoningEffortPolicy != config.ReasoningEffortNever || ep.AllowLossyTranslation == nil || len(*ep.AllowLossyTranslation) != 0 {
		t.Fatalf("same-names PUT lost weighted entrypoint options: %+v (ok=%v)", ep, ok)
	}
}
