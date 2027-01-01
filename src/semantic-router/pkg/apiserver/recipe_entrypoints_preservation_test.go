//go:build !windows

package apiserver

import (
	"os"
	"testing"

	"gopkg.in/yaml.v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// TestRecipeEntrypointUpdateKeepsEntrypointOptions checks that PUT
// /api/v1/config/recipes/{name} with an entrypoints list updates only the
// mapping's model names and keeps the entrypoint's own options.
func TestRecipeEntrypointUpdateKeepsEntrypointOptions(t *testing.T) {
	cfg := minimalDeployTestConfig("old_route")
	losses := []string{"tools.defer_loading"}
	cfg.Entrypoints = []config.EntrypointMapping{
		{
			ModelNames:            []string{"company/fast"},
			Recipe:                config.DefaultRecipeName,
			ReviewModel:           "company/review",
			MemoryModel:           "company/review",
			AllowLossyTranslation: &losses,
			ReasoningEffortPolicy: config.ReasoningEffortWhenClientUnset,
		},
		{
			ModelNames: []string{"company/review"},
			Recipe:     config.DefaultRecipeName,
		},
	}
	configPath := writeDeployTestBaseConfigWith(t, cfg)

	server := &ClassificationAPIServer{configPath: configPath}
	etag := initialRecipeCollectionETag(t, server)
	body := recipeMutationRequest{
		Profile:     managedTestProfile("default-route"),
		Entrypoints: stringSlicePointer([]string{"company/fast", "company/review"}),
	}
	rr := executeRecipePut(t, server, "default", body, etag)
	if rr.Code != 200 && rr.Code != 201 {
		t.Fatalf("recipe PUT: status=%d body=%s", rr.Code, rr.Body.String())
	}

	updated, err := config.Parse(configPath)
	if err != nil {
		t.Fatalf("parse updated config: %v", err)
	}
	chat, ok := updated.ResolveEntrypoint(config.ChatAPI, "company/fast")
	if !ok {
		t.Fatalf("company/fast entrypoint lost: %+v", updated.Entrypoints)
	}
	if chat.ReviewModel != "company/review" || chat.MemoryModel != "company/review" {
		t.Errorf("delegates = (%q,%q), want company/review for both", chat.ReviewModel, chat.MemoryModel)
	}
	if chat.AllowLossyTranslation == nil || len(*chat.AllowLossyTranslation) != 1 || (*chat.AllowLossyTranslation)[0] != "tools.defer_loading" {
		t.Errorf("allow_lossy_translation = %v, want [tools.defer_loading]", chat.AllowLossyTranslation)
	}
	if chat.ReasoningEffortPolicy != config.ReasoningEffortWhenClientUnset {
		t.Errorf("reasoning_effort_policy = %q, want %q", chat.ReasoningEffortPolicy, config.ReasoningEffortWhenClientUnset)
	}
}

// TestRecipeEntrypointUpdateKeepsOtherEntrypointFields pins api and
// client_auth dropped by the same entrypoint rebuild, independent of the
// Router's current publication gate on client_auth.
func TestRecipeEntrypointUpdateKeepsOtherEntrypointFields(t *testing.T) {
	doc := map[string]any{
		"entrypoints": []any{
			map[string]any{
				"api":         "systemone",
				"model_names": []any{"company/fast"},
				"recipe":      "default",
				"client_auth": map[string]any{
					"type":         "bearer_api_key",
					"api_key_envs": []any{"FAST_CURRENT", "FAST_NEXT"},
				},
			},
		},
	}
	if err := replaceRecipeEntrypoints(doc, "default", []string{"company/fast"}); err != nil {
		t.Fatal(err)
	}
	out, err := yaml.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("entrypoint after replaceRecipeEntrypoints:\n%s", out)
	entrypoints := doc["entrypoints"].([]any)
	entry := entrypoints[0].(map[string]any)
	if _, ok := entry["api"]; !ok {
		t.Errorf("api dropped from entrypoint: %v", entry)
	}
	if _, ok := entry["client_auth"]; !ok {
		t.Errorf("client_auth dropped from entrypoint: %v", entry)
	}
}

func writeDeployTestBaseConfigWith(t *testing.T, cfg *config.RouterConfig) string {
	t.Helper()
	dir := t.TempDir()
	path := dir + "/config.yaml"
	data := mustMarshalCanonicalConfigYAML(t, cfg)
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := config.Parse(path); err != nil {
		t.Fatalf("seed config invalid: %v\n%s", err, data)
	}
	return path
}

// Changing a recipe's public names on a single mapping keeps every option on
// that mapping.
func TestRecipeEntrypointUpdateChangingNamesKeepsOptions(t *testing.T) {
	doc := map[string]any{
		"entrypoints": []any{
			map[string]any{
				"model_names":  []any{"company/fast"},
				"recipe":       "default",
				"review_model": "company/review",
				"api":          "systemone",
			},
		},
	}
	if err := replaceRecipeEntrypoints(doc, "default", []string{"company/new"}); err != nil {
		t.Fatal(err)
	}
	entry := doc["entrypoints"].([]any)[0].(map[string]any)
	names := entry["model_names"].([]string)
	if len(names) != 1 || names[0] != "company/new" {
		t.Fatalf("model_names = %v, want [company/new]", names)
	}
	if entry["review_model"] != "company/review" || entry["api"] != "systemone" {
		t.Fatalf("entrypoint options dropped: %v", entry)
	}
}

// When several mappings of one recipe carry different options, a rename that
// would have to merge them is refused instead of silently losing options.
func TestRecipeEntrypointUpdateRefusesDifferentOptionsOnRename(t *testing.T) {
	doc := map[string]any{
		"entrypoints": []any{
			map[string]any{
				"model_names":  []any{"company/fast"},
				"recipe":       "default",
				"review_model": "company/review",
			},
			map[string]any{
				"model_names": []any{"company/review"},
				"recipe":      "default",
			},
		},
	}
	if err := replaceRecipeEntrypoints(doc, "default", []string{"company/new"}); err == nil {
		t.Fatal("rename merged differently configured entrypoints without refusing")
	}
	if got := len(doc["entrypoints"].([]any)); got != 2 {
		t.Fatalf("refused rename still changed the entrypoints: %d", got)
	}
}
