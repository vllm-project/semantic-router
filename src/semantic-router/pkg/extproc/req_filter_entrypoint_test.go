package extproc

import (
	"context"
	"encoding/json"
	"fmt"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/publicmodels"
)

const entrypointTestConfigYAML = `
version: v0.5
recipes:
  - name: default
    signals:
      keywords:
        - name: route_keyword
          operator: OR
          keywords: ["urgent"]
    decisions:
      - name: default_route
        rules:
          operator: AND
          conditions:
            - type: keyword
              name: route_keyword
        modelRefs:
          - model: model-a
            use_reasoning: false
  - name: privacy
    signals:
      keywords:
        - name: route_keyword
          operator: OR
          keywords: ["ssn"]
    decisions:
      - name: privacy_route
        rules:
          operator: AND
          conditions:
            - type: keyword
              name: route_keyword
        modelRefs:
          - model: model-b
            use_reasoning: false
entrypoints:
  - model_names: ["vllm-sr/privacy"]
    recipe: privacy
  - model_names: ["vllm-sr/auto", "vllm-sr/default-alias"]
    recipe: default
    default: true
providers:
  defaults:
    model: model-a
  models:
    - name: model-a
      backend_refs:
        - endpoint: 127.0.0.1:8000
          provider: vllm
      description: default tier
    - name: model-b
      backend_refs:
        - endpoint: 127.0.0.1:8001
          provider: vllm
      description: privacy tier
`

func newEntrypointTestRouter(t *testing.T) *OpenAIRouter {
	t.Helper()
	cfg, err := config.ParseYAMLBytes([]byte(entrypointTestConfigYAML))
	if err != nil {
		t.Fatalf("unexpected parse error: %v", err)
	}
	return &OpenAIRouter{Config: cfg}
}

func TestResolveEntrypointForRequest(t *testing.T) {
	router := newEntrypointTestRouter(t)

	ctx := &RequestContext{}
	router.resolveEntrypointForRequest("vllm-sr/privacy", ctx)
	if ctx.Routing.SelectedRecipe() == nil || ctx.Routing.SelectedRecipe().Name != "privacy" {
		t.Fatalf("expected the privacy recipe to be resolved, got %+v", ctx.Routing.SelectedRecipe())
	}

	ctx = &RequestContext{}
	router.resolveEntrypointForRequest("model-a", ctx)
	if ctx.Routing.SelectedRecipe() != nil {
		t.Fatalf("expected a plain model name to resolve no recipe, got %+v", ctx.Routing.SelectedRecipe())
	}
}

func TestClassifierForRequestNeverFallsBackAcrossRecipes(t *testing.T) {
	defaultClassifier := &classification.Classifier{}
	router := &OpenAIRouter{Classifier: defaultClassifier}

	defaultContext := &RequestContext{}
	defaultContext.Routing.SelectRecipe(&config.RoutingRecipe{Name: config.DefaultRecipeName})
	if got := router.classifierForRequest(defaultContext); got != defaultClassifier {
		t.Fatalf("default recipe classifier = %p, want %p", got, defaultClassifier)
	}

	namedContext := &RequestContext{}
	namedContext.Routing.SelectRecipe(&config.RoutingRecipe{Name: "privacy"})
	if got := router.classifierForRequest(namedContext); got != nil {
		t.Fatalf("named recipe unexpectedly fell back to the default classifier: %p", got)
	}
}

func TestRequestModelActsAsAuto(t *testing.T) {
	router := newEntrypointTestRouter(t)

	cases := []struct {
		model string
		want  bool
	}{
		{model: config.DefaultEntrypointModel, want: true},
		{model: "vllm-sr/privacy", want: true},
		{model: "vllm-sr/default-alias", want: true},
		{model: "model-a", want: false},
		{model: "unknown-model", want: false},
	}
	for _, testCase := range cases {
		if got := router.requestModelActsAsAuto(testCase.model); got != testCase.want {
			t.Fatalf("requestModelActsAsAuto(%q) = %v, want %v", testCase.model, got, testCase.want)
		}
	}
}

func TestDecisionCandidatesForRequest(t *testing.T) {
	router := newEntrypointTestRouter(t)

	ctx := &RequestContext{}
	router.resolveEntrypointForRequest("vllm-sr/privacy", ctx)
	candidates := router.decisionCandidatesForRequest("vllm-sr/privacy", ctx)
	if len(candidates) != 1 || candidates[0].Name != "privacy_route" {
		t.Fatalf("expected the privacy recipe's decisions as candidates, got %+v", candidates)
	}

	// Default aliases resolve to the normalized default recipe just like named
	// entrypoints resolve to their named recipe.
	ctx = &RequestContext{}
	router.resolveEntrypointForRequest("vllm-sr/default-alias", ctx)
	if ctx.Routing.SelectedRecipe() == nil || ctx.Routing.SelectedRecipe().Name != config.DefaultRecipeName {
		t.Fatalf("expected the default recipe to be resolved, got %+v", ctx.Routing.SelectedRecipe())
	}
	if candidates := router.decisionCandidatesForRequest("vllm-sr/default-alias", ctx); len(candidates) != 1 || candidates[0].Name != "default_route" {
		t.Fatalf("expected the default recipe candidates, got %+v", candidates)
	}

	ctx = &RequestContext{}
	router.resolveEntrypointForRequest(config.DefaultEntrypointModel, ctx)
	if candidates := router.decisionCandidatesForRequest(config.DefaultEntrypointModel, ctx); len(candidates) != 1 || candidates[0].Name != "default_route" {
		t.Fatalf("expected the auto model to use default recipe candidates, got %+v", candidates)
	}
}

func TestDirectLooperAliasesResolveOnlyTheirAlgorithm(t *testing.T) {
	decisions := []config.Decision{
		{
			Name:      "remom_route",
			ModelRefs: []config.ModelRef{{Model: "model-a"}},
			Algorithm: &config.AlgorithmConfig{Type: config.DecisionAlgorithmReMoM},
		},
		{
			Name:      "fusion_route",
			ModelRefs: []config.ModelRef{{Model: "model-a"}},
			Algorithm: &config.AlgorithmConfig{Type: config.DecisionAlgorithmFusion},
		},
		{
			Name:      "flow_route",
			ModelRefs: []config.ModelRef{{Model: "model-a"}},
			Algorithm: &config.AlgorithmConfig{Type: config.DecisionAlgorithmWorkflows},
		},
	}
	router := &OpenAIRouter{Config: &config.RouterConfig{}}
	for i, alias := range []string{"router/remom", "router/fusion", "router/flow"} {
		recipeName := config.RecipeName(decisions[i].Name)
		router.Config.Entrypoints = append(router.Config.Entrypoints, config.EntrypointMapping{ModelNames: []string{alias}, Recipe: recipeName})
		router.Config.Recipes = append(router.Config.Recipes, config.RoutingRecipe{Name: recipeName, Profile: config.RoutingProfile{Decisions: []config.Decision{decisions[i]}}})
	}

	testCases := []struct {
		alias        string
		wantDecision string
	}{
		{alias: "router/remom", wantDecision: "remom_route"},
		{alias: "router/fusion", wantDecision: "fusion_route"},
		{alias: "router/flow", wantDecision: "flow_route"},
	}
	for _, testCase := range testCases {
		t.Run(testCase.alias, func(t *testing.T) {
			ctx := &RequestContext{}
			router.resolveEntrypointForRequest(testCase.alias, ctx)
			if ctx.Routing.SelectedRecipe() == nil || string(ctx.Routing.SelectedRecipe().Name) != testCase.wantDecision {
				t.Fatalf("direct alias %q did not resolve the default recipe", testCase.alias)
			}
			candidates := router.decisionCandidatesForRequest(testCase.alias, ctx)
			if len(candidates) != 1 || candidates[0].Name != testCase.wantDecision {
				t.Fatalf("direct alias %q candidates = %+v, want %q", testCase.alias, candidates, testCase.wantDecision)
			}
			ctx.VSRSelectedDecision = &candidates[0]
			if !router.routeExecutesLooper(ctx) {
				t.Fatalf("direct alias %q did not enter the unified Looper path", testCase.alias)
			}
		})
	}
}

// newEntrypointFlowRouter builds a router with a real classifier so decision
// evaluation runs the full signal → decision → model-selection chain. The
// fixture only uses keyword signals, which need no local model artifacts.
func newEntrypointFlowRouter(t *testing.T) *OpenAIRouter {
	t.Helper()
	cfg, err := config.ParseYAMLBytes([]byte(entrypointTestConfigYAML))
	if err != nil {
		t.Fatalf("unexpected parse error: %v", err)
	}
	classifiers, err := classification.BuildRecipeClassifiers(cfg)
	if err != nil {
		t.Fatalf("failed to build recipe classifiers: %v", err)
	}
	return &OpenAIRouter{
		Config:            cfg,
		Classifier:        classifiers.Default(),
		RecipeClassifiers: classifiers,
	}
}

func TestPerformDecisionEvaluationSelectsRecipeByEntrypoint(t *testing.T) {
	router := newEntrypointFlowRouter(t)

	cases := []struct {
		name         string
		model        string
		message      string
		wantDecision string
		wantModel    string
	}{
		{
			name:         "privacy entrypoint routes through the privacy recipe",
			model:        "vllm-sr/privacy",
			message:      "my ssn is exposed",
			wantDecision: "privacy_route",
			wantModel:    "model-b",
		},
		{
			// The privacy signal does not even run for the default recipe.
			name:         "auto model ignores other recipes' decisions",
			model:        config.DefaultEntrypointModel,
			message:      "my ssn is exposed",
			wantDecision: "",
			wantModel:    "model-a",
		},
		{
			name:         "auto model matches the default recipe decision",
			model:        config.DefaultEntrypointModel,
			message:      "this is urgent",
			wantDecision: "default_route",
			wantModel:    "model-a",
		},
		{
			name:         "privacy entrypoint falls back to the default model when its recipe matches nothing",
			model:        "vllm-sr/privacy",
			message:      "this is urgent",
			wantDecision: "",
			wantModel:    "model-a",
		},
		{
			name:         "default recipe alias behaves like the auto model",
			model:        "vllm-sr/default-alias",
			message:      "this is urgent",
			wantDecision: "default_route",
			wantModel:    "model-a",
		},
		{
			name:         "explicit model preserves the client selection",
			model:        "model-a",
			message:      "this is urgent",
			wantDecision: "",
			wantModel:    "",
		},
	}

	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			ctx := &RequestContext{
				TraceContext: context.Background(),
				Headers:      map[string]string{},
			}
			router.resolveEntrypointForRequest(testCase.model, ctx)

			decisionName, _, _, selectedModel, err := router.performDecisionEvaluation(
				testCase.model,
				signalConversationHistory{currentUserMessage: testCase.message},
				ctx,
			)
			if err != nil {
				t.Fatalf("performDecisionEvaluation failed: %v", err)
			}
			if decisionName != testCase.wantDecision {
				t.Fatalf("expected decision %q, got %q", testCase.wantDecision, decisionName)
			}
			if selectedModel != testCase.wantModel {
				t.Fatalf("expected selected model %q, got %q", testCase.wantModel, selectedModel)
			}
			if testCase.wantDecision != "" && ctx.VSRSelectedDecision != nil && ctx.VSRSelectedDecision.Name != testCase.wantDecision {
				t.Fatalf("expected ctx.VSRSelectedDecision %q, got %q", testCase.wantDecision, ctx.VSRSelectedDecision.Name)
			}
		})
	}
}

func TestModelsListingIncludesEntrypointNames(t *testing.T) {
	router := newEntrypointTestRouter(t)

	response := router.handleModelsRequest("/v1/models", &RequestContext{})
	immediateResp := response.GetImmediateResponse()
	if immediateResp == nil {
		t.Fatal("expected an immediate response")
	}

	var modelList OpenAIModelList
	if err := json.Unmarshal(immediateResp.Body, &modelList); err != nil {
		t.Fatalf("failed to parse response body: %v", err)
	}

	descriptionByID := make(map[string]string, len(modelList.Data))
	for _, model := range modelList.Data {
		descriptionByID[model.ID] = model.Description
	}
	if _, ok := descriptionByID["vllm-sr/privacy"]; !ok {
		t.Fatalf("expected vllm-sr/privacy in the model list, got %+v", descriptionByID)
	}
	if _, ok := descriptionByID["vllm-sr/default-alias"]; !ok {
		t.Fatalf("expected vllm-sr/default-alias in the model list, got %+v", descriptionByID)
	}
	if got := descriptionByID["vllm-sr/default-alias"]; got != "Entrypoint for the default routing recipe" {
		t.Fatalf("expected the generic entrypoint description for the default alias, got %q", got)
	}
}

func TestModelsListingUsesExplicitRoutingMetadata(t *testing.T) {
	router := &OpenAIRouter{
		Config: &config.RouterConfig{
			RouterOptions: config.RouterOptions{},
			Entrypoints: []config.EntrypointMapping{
				{ModelNames: []string{"router/balanced"}, Recipe: config.DefaultRecipeName},
				{ModelNames: []string{"router/flash"}, Recipe: "speed-first"},
			},
			Recipes: []config.RoutingRecipe{
				{
					Name:        "speed-first",
					Description: "Intelligent Router for Mixture-of-Models",
				},
			},
		},
	}

	response := router.handleModelsRequest("/v1/models", &RequestContext{})
	var modelList OpenAIModelList
	if err := json.Unmarshal(response.GetImmediateResponse().Body, &modelList); err != nil {
		t.Fatalf("failed to parse response body: %v", err)
	}
	if len(modelList.Data) != 2 {
		t.Fatalf("model count = %d, want 2", len(modelList.Data))
	}
	wantDefaultRoute := map[string]bool{
		"router/balanced": true,
		"router/flash":    false,
	}
	for _, model := range modelList.Data {
		if model.OwnedBy != "vllm-semantic-router" {
			t.Fatalf("%s owned_by = %q, want vllm-semantic-router", model.ID, model.OwnedBy)
		}
		if model.Routing.Resolution != publicmodels.ResolutionVirtual || !model.Routing.Selectable {
			t.Fatalf("%s routing metadata = %+v, want selectable virtual model", model.ID, model.Routing)
		}
		if model.Routing.DefaultRoute != wantDefaultRoute[model.ID] {
			t.Fatalf(
				"%s default_route = %t, want %t",
				model.ID,
				model.Routing.DefaultRoute,
				wantDefaultRoute[model.ID],
			)
		}
		if model.Description == "" {
			t.Fatalf("%s has an empty description", model.ID)
		}
	}
}

// entrypointRecipesOnlyConfigYAML keeps every decision inside a non-default
// recipe: the flat Decisions field stays empty, which used to trip the
// "no decisions configured" short-circuit before decision evaluation.
const entrypointRecipesOnlyConfigYAML = `
version: v0.5
recipes:
  - name: default
  - name: privacy
    signals:
      keywords:
        - name: pii_keywords
          operator: OR
          keywords: ["ssn"]
    decisions:
      - name: privacy_route
        rules:
          operator: AND
          conditions:
            - type: keyword
              name: pii_keywords
        modelRefs:
          - model: model-b
            use_reasoning: false
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    default: true
  - model_names: ["vllm-sr/privacy"]
    recipe: privacy
providers:
  defaults:
    model: model-a
  models:
    - name: model-a
      backend_refs:
        - endpoint: 127.0.0.1:8000
          provider: vllm
      description: default tier
    - name: model-b
      backend_refs:
        - endpoint: 127.0.0.1:8001
          provider: vllm
      description: privacy tier
`

func TestPerformDecisionEvaluationRecipesOnlyConfig(t *testing.T) {
	cfg, err := config.ParseYAMLBytes([]byte(entrypointRecipesOnlyConfigYAML))
	if err != nil {
		t.Fatalf("unexpected parse error: %v", err)
	}
	classifiers, err := classification.BuildRecipeClassifiers(cfg)
	if err != nil {
		t.Fatalf("failed to build recipe classifiers: %v", err)
	}
	router := &OpenAIRouter{Config: cfg, Classifier: classifiers.Default(), RecipeClassifiers: classifiers}

	cases := []struct {
		name         string
		model        string
		message      string
		wantDecision string
		wantModel    string
	}{
		{
			name:         "entrypoint routes through its recipe despite empty flat decisions",
			model:        "vllm-sr/privacy",
			message:      "my ssn is exposed",
			wantDecision: "privacy_route",
			wantModel:    "model-b",
		},
		{
			name:         "auto model keeps the default profile fallback",
			model:        config.DefaultEntrypointModel,
			message:      "my ssn is exposed",
			wantDecision: "",
			wantModel:    "model-a",
		},
	}
	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			ctx := &RequestContext{
				TraceContext: context.Background(),
				Headers:      map[string]string{},
			}
			router.resolveEntrypointForRequest(testCase.model, ctx)

			decisionName, _, _, selectedModel, err := router.performDecisionEvaluation(
				testCase.model,
				signalConversationHistory{currentUserMessage: testCase.message},
				ctx,
			)
			if err != nil {
				t.Fatalf("performDecisionEvaluation failed: %v", err)
			}
			if decisionName != testCase.wantDecision {
				t.Fatalf("expected decision %q, got %q", testCase.wantDecision, decisionName)
			}
			if selectedModel != testCase.wantModel {
				t.Fatalf("expected selected model %q, got %q", testCase.wantModel, selectedModel)
			}
		})
	}
}

// entrypointDecisionlessRecipeYAML maps an entrypoint to a recipe that
// declares signals but no decisions. Its traffic must not be routed by the
// default profile's decisions.
const entrypointDecisionlessRecipeYAML = `
version: v0.5
recipes:
  - name: default
    signals:
      keywords:
        - name: urgent_keywords
          operator: OR
          keywords: ["urgent"]
    decisions:
      - name: default_route
        rules:
          operator: AND
          conditions:
            - type: keyword
              name: urgent_keywords
        modelRefs:
          - model: model-a
            use_reasoning: false
  - name: screening
    signals:
      keywords:
        - name: screening_keywords
          operator: OR
          keywords: ["screening"]
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    default: true
  - model_names: ["vllm-sr/screening"]
    recipe: screening
providers:
  defaults:
    model: model-a
  models:
    - name: model-a
      backend_refs:
        - endpoint: 127.0.0.1:8000
          provider: vllm
      description: default tier
`

func TestDecisionlessRecipeStaysIsolatedFromDefaultDecisions(t *testing.T) {
	cfg, err := config.ParseYAMLBytes([]byte(entrypointDecisionlessRecipeYAML))
	if err != nil {
		t.Fatalf("unexpected parse error: %v", err)
	}
	classifiers, err := classification.BuildRecipeClassifiers(cfg)
	if err != nil {
		t.Fatalf("failed to build recipe classifiers: %v", err)
	}
	router := &OpenAIRouter{Config: cfg, Classifier: classifiers.Default(), RecipeClassifiers: classifiers}

	ctx := &RequestContext{}
	router.resolveEntrypointForRequest("vllm-sr/screening", ctx)
	candidates := router.decisionCandidatesForRequest("vllm-sr/screening", ctx)
	if candidates == nil {
		t.Fatal("a decision-less recipe must scope candidates to an empty slice, not nil")
	}
	if len(candidates) != 0 {
		t.Fatalf("expected no candidates, got %+v", candidates)
	}

	flowCtx := &RequestContext{
		TraceContext: context.Background(),
		Headers:      map[string]string{},
	}
	router.resolveEntrypointForRequest("vllm-sr/screening", flowCtx)
	decisionName, _, _, selectedModel, err := router.performDecisionEvaluation(
		"vllm-sr/screening",
		signalConversationHistory{currentUserMessage: "this is urgent"},
		flowCtx,
	)
	if err != nil {
		t.Fatalf("performDecisionEvaluation failed: %v", err)
	}
	if decisionName != "" {
		t.Fatalf("a decision-less recipe must not select the default profile's decision, got %q", decisionName)
	}
	if selectedModel != "model-a" {
		t.Fatalf("expected the default-model fallback, got %q", selectedModel)
	}
}

func TestSemanticCacheScopeStaysRouteLocalForRecipesOnlyConfig(t *testing.T) {
	cfg, err := config.ParseYAMLBytes([]byte(entrypointRecipesOnlyConfigYAML))
	if err != nil {
		t.Fatalf("unexpected parse error: %v", err)
	}
	cfg.SemanticCache.InUse = true
	router := &OpenAIRouter{Config: cfg}

	privacy, ok := cfg.RecipeByName("privacy")
	if !ok || len(privacy.Profile.Decisions) != 1 {
		t.Fatalf("privacy recipe not normalized: %+v", privacy)
	}
	ctx := &RequestContext{}
	ctx.Routing.SelectRecipe(privacy)
	if router.semanticCacheEnabledForRequest(ctx) {
		t.Fatal("an unmatched recipe request must not fall back to the global cache toggle")
	}
	ctx.VSRSelectedDecision = &privacy.Profile.Decisions[0]
	if router.semanticCacheEnabledForRequest(ctx) != cfg.IsCacheEnabledForDecisionObject(&privacy.Profile.Decisions[0]) {
		t.Fatal("request-scoped lookup must use the selected recipe decision object")
	}
}

func TestConcreteModelBypassesSemanticCache(t *testing.T) {
	router := &OpenAIRouter{Config: &config.RouterConfig{
		SemanticCache: config.SemanticCache{InUse: true},
	}}
	ctx := &RequestContext{}
	ctx.Routing.SelectPassthrough()

	if router.semanticCacheEnabledForRequest(ctx) {
		t.Fatal("a concrete backend request must not enter recipe cache state")
	}
}

func TestModelsListingGivesCodexAnEmptyCatalogOfItsOwn(t *testing.T) {
	router := newEntrypointTestRouter(t)

	for path, wantCatalog := range map[string]bool{
		"/v1/models?client_version=0.166.0": true,
		"/v1/models":                        false,
	} {
		response := router.handleModelsRequest(path, &RequestContext{})
		var listed map[string]json.RawMessage
		if err := json.Unmarshal(response.GetImmediateResponse().Body, &listed); err != nil {
			t.Fatalf("%s: %v", path, err)
		}
		models, ok := listed["models"]
		if ok != wantCatalog || (wantCatalog && string(models) != "[]") {
			t.Fatalf("%s: models = %s (present %v), want an empty catalog only for Codex", path, models, ok)
		}
		if len(listed["data"]) < 3 {
			t.Fatalf("%s: data = %s, want the OpenAI list either way", path, listed["data"])
		}
	}
}

func newWeightedEntrypointTestRouter(t *testing.T, baseWeight, canaryWeight int) *OpenAIRouter {
	t.Helper()
	yamlDoc := fmt.Sprintf(`
version: v0.5
recipes:
  - name: default
    decisions:
      - name: default_route
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: model-a, use_reasoning: false}]
  - name: canary
    decisions:
      - name: canary_route
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: model-b, use_reasoning: false}]
entrypoints:
  - model_names: ["vllm-sr/auto"]
    default: true
    allow_lossy_translation: ["tools.defer_loading"]
    targets:
      - recipe: default
        weight: %d
      - recipe: canary
        weight: %d
providers:
  defaults:
    model: model-a
  models:
    - name: model-a
      backend_refs: [{endpoint: 127.0.0.1:8000, provider: vllm}]
    - name: model-b
      backend_refs: [{endpoint: 127.0.0.1:8001, provider: vllm}]
`, baseWeight, canaryWeight)
	cfg, err := config.ParseYAMLBytes([]byte(yamlDoc))
	if err != nil {
		t.Fatalf("unexpected parse error: %v", err)
	}
	return &OpenAIRouter{Config: cfg}
}

func TestResolveEntrypointWeightedSticky(t *testing.T) {
	router := newWeightedEntrypointTestRouter(t, 50, 50)

	// Explicit SessionID stays pinned across turns.
	for _, sessionID := range []string{"sess-alpha", "sess-beta", "sess-gamma"} {
		ctx1 := &RequestContext{SessionID: sessionID, SessionProvenance: SessionProvenanceHeader}
		router.resolveEntrypointForRequest("vllm-sr/auto", ctx1)
		if ctx1.Routing.SelectedRecipe() == nil {
			t.Fatalf("expected recipe for %s", sessionID)
		}
		first := ctx1.Routing.SelectedRecipe().Name
		for turn := 0; turn < 10; turn++ {
			ctxN := &RequestContext{SessionID: sessionID, SessionProvenance: SessionProvenanceHeader}
			router.resolveEntrypointForRequest("vllm-sr/auto", ctxN)
			if got := ctxN.Routing.SelectedRecipe().Name; got != first {
				t.Fatalf("session %s turn %d drifted from %q to %q", sessionID, turn, first, got)
			}
		}
	}

	// Header-only request before populatePinnedSessionFromHeaders also pins via pinnedSessionID.
	ctxHeader := &RequestContext{Headers: map[string]string{"x-vsr-session-id": "hdr-session-42"}}
	router.resolveEntrypointForRequest("vllm-sr/auto", ctxHeader)
	hdrFirst := ctxHeader.Routing.SelectedRecipe().Name
	for turn := 0; turn < 10; turn++ {
		ctxNext := &RequestContext{Headers: map[string]string{"x-vsr-session-id": "hdr-session-42"}}
		router.resolveEntrypointForRequest("vllm-sr/auto", ctxNext)
		if got := ctxNext.Routing.SelectedRecipe().Name; got != hdrFirst {
			t.Fatalf("header-only session drifted from %q to %q", hdrFirst, got)
		}
	}

	// Trusted non-standalone ResponseAPI and Harness sessions stay pinned across turns.
	for _, tc := range []struct {
		name       string
		sessionID  string
		provenance SessionProvenance
	}{
		{"response_api_conversation", "respapi:conversation:conv-1", SessionProvenanceResponseAPI},
		{"response_api_lineage", "respapi:lineage:resp-root-1", SessionProvenanceResponseAPI},
		{"harness", "antigravity:conv-42", SessionProvenanceHarness},
	} {
		ctx1 := &RequestContext{SessionID: tc.sessionID, SessionProvenance: tc.provenance}
		router.resolveEntrypointForRequest("vllm-sr/auto", ctx1)
		if ctx1.Routing.SelectedRecipe() == nil {
			t.Fatalf("%s: expected recipe", tc.name)
		}
		first := ctx1.Routing.SelectedRecipe().Name
		for turn := 0; turn < 10; turn++ {
			ctxN := &RequestContext{SessionID: tc.sessionID, SessionProvenance: tc.provenance}
			router.resolveEntrypointForRequest("vllm-sr/auto", ctxN)
			if got := ctxN.Routing.SelectedRecipe().Name; got != first {
				t.Fatalf("%s turn %d drifted from %q to %q", tc.name, turn, first, got)
			}
		}
	}

	// Responses API turn 1 and follow-up turns both use sessionTrackingLineagePrefix
	// with the chain root's response ID so a previous_response_id chain stays sticky.
	seenRecipes := map[config.RecipeName]int{}
	for i := 0; i < 200; i++ {
		respID := fmt.Sprintf("resp-chain-%d", i)
		turn1 := &RequestContext{
			SessionID:         sessionTrackingLineagePrefix + respID,
			SessionProvenance: SessionProvenanceResponseAPI,
		}
		router.resolveEntrypointForRequest("vllm-sr/auto", turn1)
		if turn1.Routing.SelectedRecipe() == nil {
			t.Fatalf("chain %d turn 1 selected nil recipe", i)
		}
		first := turn1.Routing.SelectedRecipe().Name
		seenRecipes[first]++

		turn2 := &RequestContext{
			SessionID:         sessionTrackingLineagePrefix + respID,
			SessionProvenance: SessionProvenanceResponseAPI,
		}
		router.resolveEntrypointForRequest("vllm-sr/auto", turn2)
		if got := turn2.Routing.SelectedRecipe().Name; got != first {
			t.Fatalf("chain %d drifted between turn 1 (%q) and turn 2 (%q)", i, first, got)
		}
	}
	if seenRecipes["default"] == 0 || seenRecipes["canary"] == 0 {
		t.Fatalf("expected standalone response chains to split across both recipes, got %v", seenRecipes)
	}

	// Preserves allow_lossy_translation and client_auth on weighted entrypoint.
	ingressCtx := &RequestContext{Headers: map[string]string{}}
	router.resolveIngressEntrypoint([]byte(`{"model":"vllm-sr/auto"}`), ingressCtx)
	if got := router.acceptedLosses(ingressCtx); len(got) != 1 || got[0] != "tools.defer_loading" {
		t.Fatalf("acceptedLosses = %v, want [tools.defer_loading]", got)
	}
	authEP := config.EntrypointMapping{
		ModelNames: []string{"vllm-sr/protected"},
		Targets:    []config.EntrypointTarget{{Recipe: "default", Weight: 80}, {Recipe: "canary", Weight: 20}},
		ClientAuth: &config.EntrypointClientAuth{Type: config.ClientAuthBearerAPIKey, APIKeyEnvs: []string{"K"}},
	}
	router.Config.Entrypoints = append(router.Config.Entrypoints, authEP)
	resolvedAuth, ok := router.Config.ResolveEntrypoint(config.ChatAPI, "vllm-sr/protected")
	if !ok || resolvedAuth.ClientAuth == nil || len(resolvedAuth.Targets) != 2 {
		t.Fatalf("weighted entrypoint lost ClientAuth or Targets: %+v", resolvedAuth)
	}
}

func TestResolveEntrypointWeightedRandomAndLooperHopNoReroll(t *testing.T) {
	router := newWeightedEntrypointTestRouter(t, 80, 20)

	// Stateless and untrusted derived fingerprints (request_id, identical message_hash,
	// and anthropic_prompt_cache) split randomly ~80/20 instead of collapsing into a
	// single sticky bucket; distinct first-turn Responses API requests also split ~80/20.
	for _, tc := range []struct {
		name       string
		sessionID  func(int) string
		provenance SessionProvenance
	}{
		{"request_id", func(int) string { return "req-same" }, SessionProvenanceRequestID},
		{"message_hash", func(int) string { return "msghash:identical-prompt" }, SessionProvenanceMessageHash},
		{"anthropic_prompt_cache", func(int) string { return "anth:identical-cache" }, SessionProvenanceAnthropicPromptCache},
		{"response_api_first_turn", func(i int) string { return fmt.Sprintf("%sresp-%d", sessionTrackingLineagePrefix, i) }, SessionProvenanceResponseAPI},
	} {
		counts := map[config.RecipeName]int{}
		const trials = 1000
		for i := 0; i < trials; i++ {
			ctx := &RequestContext{
				SessionID:         tc.sessionID(i),
				SessionProvenance: tc.provenance,
			}
			router.resolveEntrypointForRequest("vllm-sr/auto", ctx)
			if ctx.Routing.SelectedRecipe() == nil {
				t.Fatalf("%s trial %d selected nil recipe", tc.name, i)
			}
			counts[ctx.Routing.SelectedRecipe().Name]++
		}
		canaryShare := float64(counts["canary"]) / trials
		if canaryShare < 0.14 || canaryShare > 0.26 {
			t.Fatalf("%s canary share = %.3f (%v), want ~0.20 within [0.14, 0.26]", tc.name, canaryShare, counts)
		}
	}

	// Looper internal hops short-circuit before runRequestPreRoutingStages and keep
	// their hydrated recipe instead of re-rolling.
	canaryRecipe, ok := router.Config.RecipeByName("canary")
	if !ok {
		t.Fatal("missing canary recipe")
	}
	hopCtx := &RequestContext{
		LooperRequest: true,
		Headers: map[string]string{
			headers.VSRSelectedRecipe: "canary",
		},
	}
	hopCtx.Routing.SelectRecipe(canaryRecipe)
	if !router.isLooperRequest(hopCtx) {
		t.Fatal("expected hopCtx.isLooperRequest() to be true")
	}
	if _, err := router.handleLooperInternalRequestWithPlugins("model-b", hopCtx); err != nil {
		t.Fatalf("handleLooperInternalRequestWithPlugins: %v", err)
	}
	if got := hopCtx.Routing.RecipeName(); got != "canary" {
		t.Fatalf("looper hop re-rolled recipe to %q, want canary", got)
	}
}
