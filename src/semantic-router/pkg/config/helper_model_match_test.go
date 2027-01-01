package config

import "testing"

func TestModelNameMatchesDeterministicWithSharedExternalID(t *testing.T) {
	cfg := &RouterConfig{
		BackendModels: BackendModels{
			ModelConfig: map[string]ModelParams{
				"model-a": {ExternalModelIDs: map[string]string{"p1": "shared-ext"}},
				"model-b": {ExternalModelIDs: map[string]string{"p2": "shared-ext"}},
				"model-c": {ExternalModelIDs: map[string]string{"p3": "shared-ext"}},
			},
		},
	}

	// Consistent with resolveModelConfigEntry, a shared external ID resolves
	// deterministically to the lexicographically first configured model name.
	for range 50 {
		if !cfg.ModelNameMatches("model-a", "shared-ext") {
			t.Fatal("ModelNameMatches(model-a, shared-ext) = false, want true")
		}
		if cfg.ModelNameMatches("model-b", "shared-ext") {
			t.Fatal("ModelNameMatches(model-b, shared-ext) = true, want false")
		}
	}
}
