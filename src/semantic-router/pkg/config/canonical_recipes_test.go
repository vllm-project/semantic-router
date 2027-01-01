package config

import (
	"reflect"
	"strings"
	"testing"

	"gopkg.in/yaml.v2"
)

const recipeTestBaseYAML = `
version: v0.5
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
`

const recipeTestPrivacyBlockYAML = `
  - name: privacy
    description: privacy profile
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
  - model_names: ["vllm-sr/privacy"]
    recipe: privacy
  - model_names: ["vllm-sr/default-alias"]
    recipe: default
    default: true
`

func TestCanonicalRecipesRoutingOnlyNormalizesToDefaultRecipe(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte(recipeTestBaseYAML))
	if err != nil {
		t.Fatalf("unexpected parse error: %v", err)
	}

	if len(cfg.Recipes) != 1 {
		t.Fatalf("expected 1 normalized recipe, got %d", len(cfg.Recipes))
	}
	defaultRecipe := cfg.DefaultRecipe()
	if defaultRecipe == nil {
		t.Fatal("expected a default recipe")
	}
	if len(defaultRecipe.Profile.Decisions) != 1 || defaultRecipe.Profile.Decisions[0].Name != "default_route" {
		t.Fatalf("default recipe does not mirror the top-level routing profile: %+v", defaultRecipe.Profile.Decisions)
	}
	if len(cfg.Entrypoints) != 0 {
		t.Fatalf("expected no entrypoints, got %+v", cfg.Entrypoints)
	}
}

func TestCanonicalRecipesWithEntrypoints(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte(recipeTestBaseYAML + recipeTestPrivacyBlockYAML))
	if err != nil {
		t.Fatalf("unexpected parse error: %v", err)
	}

	if len(cfg.Recipes) != 2 {
		t.Fatalf("expected 2 normalized recipes, got %d", len(cfg.Recipes))
	}

	privacy, ok := cfg.RecipeForRequestModel("vllm-sr/privacy")
	if !ok {
		t.Fatal("expected vllm-sr/privacy to resolve to a recipe")
	}
	if privacy.Name != "privacy" || len(privacy.Profile.Decisions) != 1 || privacy.Profile.Decisions[0].Name != "privacy_route" {
		t.Fatalf("unexpected privacy recipe: %+v", privacy)
	}
	if privacy.Profile.Decisions[0].ModelRefs[0].UseReasoning == nil {
		t.Fatal("expected recipe decisions to receive modelRef defaults")
	}
}

func TestCanonicalEntrypointsResolveDefaultRecipeAlias(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte(recipeTestBaseYAML + recipeTestPrivacyBlockYAML))
	if err != nil {
		t.Fatalf("unexpected parse error: %v", err)
	}

	viaAlias, ok := cfg.RecipeForRequestModel("vllm-sr/default-alias")
	if !ok || viaAlias.Name != DefaultRecipeName {
		t.Fatalf("expected vllm-sr/default-alias to resolve to the default recipe, got %+v", viaAlias)
	}
	if len(viaAlias.Profile.Decisions) != 1 || viaAlias.Profile.Decisions[0].Name != "default_route" {
		t.Fatalf("default recipe does not mirror the flat routing fields: %+v", viaAlias.Profile.Decisions)
	}

	if _, ok := cfg.RecipeForRequestModel("model-a"); ok {
		t.Fatal("expected a plain model name to miss the entrypoint table")
	}
}

func TestCanonicalRecipesOnlyDefaultBridgesFlatFields(t *testing.T) {
	yaml := `
version: v0.5
recipes:
  - name: default
    signals:
      keywords:
        - name: urgent_keywords
          operator: OR
          keywords: ["urgent"]
    decisions:
      - name: recipe_default_route
        rules:
          operator: AND
          conditions:
            - type: keyword
              name: urgent_keywords
        modelRefs:
          - model: model-a
            use_reasoning: false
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
	cfg, err := ParseYAMLBytes([]byte(yaml))
	if err != nil {
		t.Fatalf("unexpected parse error: %v", err)
	}

	if len(cfg.Decisions) != 1 || cfg.Decisions[0].Name != "recipe_default_route" {
		t.Fatalf("expected the explicit default recipe to bridge into the flat routing fields, got %+v", cfg.Decisions)
	}
	if len(cfg.Recipes) != 1 || cfg.Recipes[0].Name != DefaultRecipeName {
		t.Fatalf("expected a single default recipe, got %+v", cfg.Recipes)
	}
}

func TestCanonicalExportEmitsRecipesAndEntrypoints(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte(recipeTestBaseYAML + recipeTestPrivacyBlockYAML))
	if err != nil {
		t.Fatalf("unexpected parse error: %v", err)
	}

	canonical := CanonicalConfigFromRouterConfig(cfg)
	if len(canonical.Recipes) != 2 || canonical.Recipes[0].Name != string(DefaultRecipeName) || canonical.Recipes[1].Name != "privacy" {
		t.Fatalf("expected the default and privacy recipes to be exported, got %+v", canonical.Recipes)
	}
	if len(canonical.Entrypoints) != 2 {
		t.Fatalf("expected 2 exported entrypoints, got %+v", canonical.Entrypoints)
	}

	static := CanonicalStaticConfigFromRouterConfig(cfg)
	if len(static.Recipes) != 0 || len(static.Entrypoints) != 0 {
		t.Fatalf("static export must not carry recipes or entrypoints, got %+v / %+v", static.Recipes, static.Entrypoints)
	}
}

func TestCanonicalExportRoundTripsRecipesAndEntrypoints(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte(recipeTestBaseYAML + recipeTestPrivacyBlockYAML))
	if err != nil {
		t.Fatalf("unexpected parse error: %v", err)
	}

	exported, err := yaml.Marshal(CanonicalConfigFromRouterConfig(cfg))
	if err != nil {
		t.Fatalf("unexpected marshal error: %v", err)
	}
	reparsed, err := ParseYAMLBytes(exported)
	if err != nil {
		t.Fatalf("exported config failed to re-parse: %v", err)
	}

	if !reflect.DeepEqual(cfg.Recipes, reparsed.Recipes) {
		t.Fatalf("recipes did not round-trip:\nbefore: %+v\nafter: %+v", cfg.Recipes, reparsed.Recipes)
	}
	if !reflect.DeepEqual(cfg.Entrypoints, reparsed.Entrypoints) {
		t.Fatalf("entrypoints did not round-trip:\nbefore: %+v\nafter: %+v", cfg.Entrypoints, reparsed.Entrypoints)
	}
}

var canonicalRecipeErrorCases = []struct {
	name    string
	extra   string
	wantErr string
}{
	{
		name: "duplicate recipe name",
		extra: `
  - name: privacy
  - name: privacy
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    default: true
`,
		wantErr: "duplicate recipe name",
	},
	{
		name: "a second recipe named default",
		extra: `
  - name: default
`,
		wantErr: "duplicate recipe name",
	},
	{
		name: "recipe owns model cards",
		extra: `
  - name: privacy
    modelCards:
      - name: rogue-model
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    default: true
`,
		wantErr: `unknown field "modelCards"`,
	},
	{
		name: "recipe decision references unknown model",
		extra: `
  - name: privacy
    decisions:
      - name: privacy_route
        rules:
          operator: AND
          conditions:
            - type: keyword
              name: urgent_keywords
        modelRefs:
          - model: missing-model
            use_reasoning: false
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    default: true
`,
		wantErr: "references unknown model",
	},
	{
		name: "entrypoint references unknown recipe",
		extra: `
entrypoints:
  - model_names: ["vllm-sr/privacy"]
    recipe: missing
`,
		wantErr: "unknown recipe",
	},
	{
		name: "entrypoint without model names",
		extra: `
entrypoints:
  - model_names: []
    recipe: default
`,
		wantErr: "model_names cannot be empty",
	},
	{
		name: "duplicate model name across entrypoints",
		extra: `
  - name: privacy
entrypoints:
  - model_names: ["vllm-sr/dup"]
    recipe: default
    default: true
  - model_names: ["vllm-sr/dup"]
    recipe: privacy
`,
		wantErr: "already mapped by another entrypoint",
	},
	{
		name: "recipe name with surrounding whitespace",
		extra: `
  - name: " privacy "
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    default: true
`,
		wantErr: "must not contain surrounding whitespace",
	},
}

func TestCanonicalRecipeValidationErrors(t *testing.T) {
	for _, testCase := range canonicalRecipeErrorCases {
		t.Run(testCase.name, func(t *testing.T) {
			_, err := ParseYAMLBytes([]byte(recipeTestBaseYAML + testCase.extra))
			if err == nil {
				t.Fatalf("expected parse error containing %q", testCase.wantErr)
			}
			if !strings.Contains(err.Error(), testCase.wantErr) {
				t.Fatalf("expected error containing %q, got: %v", testCase.wantErr, err)
			}
		})
	}
}

func TestDuplicateIdenticalSignalWithinRecipeRejected(t *testing.T) {
	needle := `        - name: urgent_keywords
          operator: OR
          keywords: ["urgent"]`
	yamlConfig := strings.Replace(
		recipeTestBaseYAML,
		needle,
		needle+"\n"+needle,
		1,
	) + recipeTestPrivacyBlockYAML

	_, err := ParseYAMLBytes([]byte(yamlConfig))
	if err == nil ||
		!strings.Contains(err.Error(), "duplicate local name") {
		t.Fatalf("expected same-profile duplicate signal error, got %v", err)
	}
}

func TestCanonicalRecipeTargetsValidation(t *testing.T) {
	validYAML := recipeTestBaseYAML + `
  - name: privacy
    decisions:
      - name: privacy_route
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: model-b
            use_reasoning: false
entrypoints:
  - model_names: ["vllm-sr/auto", "vllm-sr/canary-alias"]
    default: true
    targets:
      - recipe: default
        weight: 90
      - recipe: privacy
        weight: 10
`
	cfg, err := ParseYAMLBytes([]byte(validYAML))
	if err != nil {
		t.Fatalf("unexpected parse error for valid weighted targets: %v", err)
	}
	if cfg.defaultRecipeName() != DefaultRecipeName {
		t.Fatalf("default recipe = %q, want %q", cfg.defaultRecipeName(), DefaultRecipeName)
	}
	if got := cfg.Entrypoints[0].PrimaryRecipe(); got != DefaultRecipeName {
		t.Fatalf("PrimaryRecipe = %q, want %q", got, DefaultRecipeName)
	}
	if got := cfg.Entrypoints[0].TargetRecipes(); !reflect.DeepEqual(got, []RecipeName{DefaultRecipeName, "privacy"}) {
		t.Fatalf("TargetRecipes = %v, want [default privacy]", got)
	}

	// Round-trip YAML export preserves targets and keeps recipe empty.
	canonical := CanonicalConfigFromRouterConfig(cfg)
	if canonical.Entrypoints[0].Recipe != "" || len(canonical.Entrypoints[0].Targets) != 2 {
		t.Fatalf("canonical export unexpected: %+v", canonical.Entrypoints[0])
	}
	exported, err := yaml.Marshal(canonical)
	if err != nil {
		t.Fatalf("marshal error: %v", err)
	}
	reparsed, err := ParseYAMLBytes(exported)
	if err != nil {
		t.Fatalf("round-trip reparse error: %v", err)
	}
	if !reflect.DeepEqual(cfg.Entrypoints, reparsed.Entrypoints) {
		t.Fatalf("round-trip entrypoints mismatch:\nbefore: %+v\nafter: %+v", cfg.Entrypoints, reparsed.Entrypoints)
	}

	// ReachableRoutingRecipes includes all weighted target recipes.
	reachable := cfg.ReachableRoutingRecipes()
	var reachableNames []RecipeName
	for _, r := range reachable {
		reachableNames = append(reachableNames, r.Name)
	}
	if !reflect.DeepEqual(reachableNames, []RecipeName{DefaultRecipeName, "privacy"}) {
		t.Fatalf("ReachableRoutingRecipes = %v, want [default privacy]", reachableNames)
	}

	// SelectRecipe: 1:1 zero-overhead compat, deterministic sticky, and draw fallback.
	unsplit := EntrypointMapping{ModelNames: []string{"m"}, Recipe: "solo"}
	if got := unsplit.SelectRecipe("sess-1", nil); got != "solo" {
		t.Fatalf("unsplit SelectRecipe = %q, want solo", got)
	}
	ep := cfg.Entrypoints[0]
	first := ep.SelectRecipe("session-abc", nil)
	for i := 0; i < 20; i++ {
		if again := ep.SelectRecipe("session-abc", nil); again != first {
			t.Fatalf("sticky SelectRecipe drifted: %q -> %q", first, again)
		}
	}
	if got := ep.SelectRecipe("", func(_ int) int { return 0 }); got != DefaultRecipeName {
		t.Fatalf("draw(0) = %q, want %q", got, DefaultRecipeName)
	}
	if got := ep.SelectRecipe("", func(_ int) int { return 95 }); got != "privacy" {
		t.Fatalf("draw(95) = %q, want privacy", got)
	}
	// Uniform draw across all 100 slots reproduces 90/10 weights exactly.
	counts := map[RecipeName]int{}
	for slot := 0; slot < 100; slot++ {
		s := slot
		counts[ep.SelectRecipe("", func(_ int) int { return s })]++
	}
	if counts[DefaultRecipeName] != 90 || counts["privacy"] != 10 {
		t.Fatalf("slot distribution = %v, want default=90 privacy=10", counts)
	}

	// Validation error cases.
	errorCases := []struct {
		name    string
		yaml    string
		wantErr string
	}{
		{
			name: "both recipe and targets",
			yaml: recipeTestBaseYAML + `
  - name: privacy
entrypoints:
  - model_names: ["vllm-sr/auto"]
    recipe: default
    default: true
    targets:
      - recipe: default
        weight: 50
      - recipe: privacy
        weight: 50
`,
			wantErr: "cannot specify both recipe and targets",
		},
		{
			name: "neither recipe nor targets",
			yaml: recipeTestBaseYAML + `
entrypoints:
  - model_names: ["vllm-sr/auto"]
`,
			wantErr: "recipe cannot be empty",
		},
		{
			name: "duplicate target recipe",
			yaml: recipeTestBaseYAML + `
  - name: privacy
entrypoints:
  - model_names: ["vllm-sr/auto"]
    default: true
    targets:
      - recipe: default
        weight: 50
      - recipe: default
        weight: 50
`,
			wantErr: "duplicate recipe",
		},
		{
			name: "non-positive weight",
			yaml: recipeTestBaseYAML + `
  - name: privacy
entrypoints:
  - model_names: ["vllm-sr/auto"]
    default: true
    targets:
      - recipe: default
        weight: 100
      - recipe: privacy
        weight: 0
`,
			wantErr: "weight must be positive",
		},
		{
			name: "unknown target recipe",
			yaml: recipeTestBaseYAML + `
entrypoints:
  - model_names: ["vllm-sr/auto"]
    default: true
    targets:
      - recipe: default
        weight: 90
      - recipe: nope
        weight: 10
`,
			wantErr: "unknown recipe",
		},
		{
			name: "systemone rejects targets",
			yaml: recipeTestBaseYAML + `
  - name: privacy
entrypoints:
  - model_names: ["vllm-sr/auto"]
    recipe: default
    default: true
  - api: systemone
    model_names: ["vllm-sr/native"]
    targets:
      - recipe: privacy
        weight: 100
`,
			wantErr: "only chat entrypoints support weighted targets",
		},
	}
	for _, tc := range errorCases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseYAMLBytes([]byte(tc.yaml))
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("got err=%v, want substring %q", err, tc.wantErr)
			}
		})
	}
}
