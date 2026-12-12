package catalog

import (
	"strings"
	"testing"
)

// Baseten's built-in contract: the provider resolves from the shipped catalog,
// its Chat Completions and model-inventory paths are reachable, and each
// authored mapping resolves to the existing Model Card at Baseten's list price.
func TestBasetenProviderMappings(t *testing.T) {
	registry, err := BuiltIn()
	if err != nil {
		t.Fatal(err)
	}
	provider, ok := registry.Provider("baseten")
	if !ok {
		t.Fatal("baseten provider is missing")
	}
	if provider.DisplayName != "Baseten" || provider.Category != "model_api" ||
		provider.SupportTier != "compatible" {
		t.Fatalf("provider identity = %+v", provider)
	}
	if provider.DefaultBaseURL != "https://inference.baseten.co/v1" {
		t.Fatalf("default base URL = %q", provider.DefaultBaseURL)
	}
	if provider.DefaultProtocol != "openai/chat-completions@1" {
		t.Fatalf("default protocol = %q", provider.DefaultProtocol)
	}
	if got := provider.Auth; got.Strategy != "bearer" || got.Header != "Authorization" || got.Prefix != "Bearer" {
		t.Fatalf("auth = %+v", got)
	}
	if provider.Presentation.Logo != "monogram" || provider.Presentation.Monogram != "B" ||
		provider.Presentation.Featured {
		t.Fatalf("presentation = %+v", provider.Presentation)
	}
	if provider.Conformance.Status != "unverified" {
		t.Fatalf("conformance = %+v", provider.Conformance)
	}
	if len(provider.SupportedOperations) != 2 ||
		provider.SupportedOperations[0] != "openai/chat-completions@1#create" ||
		provider.SupportedOperations[1] != "openai/chat-completions@1#list_models" {
		t.Fatalf("supported operations = %v", provider.SupportedOperations)
	}
	for operation, want := range map[string]string{
		"create":      "/v1/chat/completions",
		"list_models": "/v1/models",
	} {
		path, err := registry.ResolveOperationPath("baseten", "", operation, "/v1")
		if err != nil || path != want {
			t.Fatalf("%s path = %q, err = %v, want %q", operation, path, err, want)
		}
	}

	type mapping struct {
		id             string
		prompt         float64
		cachedInput    float64
		hasCachedInput bool
		completion     float64
		efforts        string
		modes          string
	}
	want := map[string]mapping{
		"deepseek/deepseek-v4.1-flash": {
			id:     "deepseek-ai/DeepSeek-V4.1-Flash",
			prompt: 0.30, cachedInput: 0.007, hasCachedInput: true, completion: 1.20,
			efforts: "low,high,max",
		},
		"deepseek/deepseek-v4-pro": {
			id:     "deepseek-ai/DeepSeek-V4-Pro-0813",
			prompt: 1.32, cachedInput: 0.132, hasCachedInput: true, completion: 3.96,
			efforts: "low,high,max",
		},
		"deepseek/deepseek-v4-flash": {
			id:     "deepseek-ai/DeepSeek-V4-Flash-0731",
			prompt: 0.13, cachedInput: 0.028, hasCachedInput: true, completion: 0.26,
			efforts: "low,high,max",
		},
		"zai/glm-5.2": {
			id:     "zai-org/GLM-5.2",
			prompt: 1.40, cachedInput: 0.14, hasCachedInput: true, completion: 4.40,
			efforts: "high,max", modes: "enabled",
		},
		"zai/glm-5.3": {
			id:     "zai-org/GLM-5.3",
			prompt: 1.40, cachedInput: 0.14, hasCachedInput: true, completion: 4.40,
			efforts: "low,high,max",
		},
		"zai/glm-5.3-flash": {
			id:     "zai-org/GLM-5.3-Flash",
			prompt: 0.15, cachedInput: 0.03, hasCachedInput: true, completion: 0.50,
			efforts: "low,high,max",
		},
		"moonshot/kimi-k3": {
			id:     "moonshotai/Kimi-K3",
			prompt: 3.00, cachedInput: 0.30, hasCachedInput: true, completion: 15.00,
			efforts: "low,high,max",
		},
		"moonshot/kimi-k3.1-pro": {
			id:     "moonshotai/Kimi-K3.1-Pro",
			prompt: 2.00, cachedInput: 0.20, hasCachedInput: true, completion: 10.00,
			efforts: "low,high,max",
		},
		"meta/muse-spark-open": {
			id:     "meta-models/muse-spark-open",
			prompt: 1.25, cachedInput: 0.15, hasCachedInput: true, completion: 4.25,
			efforts: "low,medium,high,xhigh",
		},
		"nvidia/nemotron-3.5-super-vl": {
			id:     "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B",
			prompt: 0.20, cachedInput: 0.04, hasCachedInput: true, completion: 0.50,
			efforts: "high", modes: "enabled",
		},
		"nvidia/nemotron-3-ultra": {
			id:     "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B",
			prompt: 0.60, cachedInput: 0.12, hasCachedInput: true, completion: 2.40,
			efforts: "high", modes: "enabled",
		},
		"openai/gpt-oss-120b": {
			id:     "openai/gpt-oss-120b",
			prompt: 0.10, completion: 0.50,
			efforts: "low,medium,high",
		},
		"reflection/beam-1.0": {
			id:     "reflection/Beam-1.0",
			prompt: 0.40, cachedInput: 0.04, hasCachedInput: true, completion: 1.20,
			efforts: "low,medium,high,xhigh,max",
		},
	}
	if len(provider.Models) != len(want) {
		t.Fatalf("baseten mappings = %d, want %d", len(provider.Models), len(want))
	}
	for _, binding := range provider.Models {
		expected, ok := want[binding.Catalog]
		if !ok {
			t.Fatalf("unexpected baseten mapping %q", binding.Catalog)
		}
		if binding.Relationship != CatalogModelRelationshipManagedCloud {
			t.Fatalf("%s relationship = %q", binding.Catalog, binding.Relationship)
		}
		if binding.ID != expected.id {
			t.Fatalf("%s native ID = %q, want %q", binding.Catalog, binding.ID, expected.id)
		}
		if len(binding.Protocols) != 1 || binding.Protocols[0] != "openai/chat-completions@1" {
			t.Fatalf("%s protocols = %v", binding.Catalog, binding.Protocols)
		}
		if binding.Lifecycle != "active" {
			t.Fatalf("%s lifecycle = %q", binding.Catalog, binding.Lifecycle)
		}
		if _, ok := registry.Model(binding.Catalog); !ok {
			t.Fatalf("%s does not resolve to a Model Card", binding.Catalog)
		}
		if binding.Pricing.Currency != "USD" ||
			binding.Pricing.PromptPer1M != expected.prompt ||
			binding.Pricing.CompletionPer1M != expected.completion {
			t.Fatalf("%s pricing = %+v", binding.Catalog, binding.Pricing)
		}
		if expected.hasCachedInput {
			if binding.Pricing.CachedInputPer1M != expected.cachedInput {
				t.Fatalf("%s cached input = %v, want %v", binding.Catalog, binding.Pricing.CachedInputPer1M, expected.cachedInput)
			}
		} else if binding.Pricing.CachedInputPer1M != 0 {
			t.Fatalf("%s cached input = %v, want unpriced", binding.Catalog, binding.Pricing.CachedInputPer1M)
		}
		if got := strings.Join(binding.ReasoningEfforts, ","); got != expected.efforts {
			t.Fatalf("%s reasoning efforts = %q, want %q", binding.Catalog, got, expected.efforts)
		}
		if got := strings.Join(binding.ReasoningModes, ","); got != expected.modes {
			t.Fatalf("%s reasoning modes = %q, want %q", binding.Catalog, got, expected.modes)
		}
		if binding.Verification.Status != "claimed" || binding.Verification.VerifiedAt != "2026-12-12" ||
			binding.Verification.Source != "https://www.baseten.co/pricing" {
			t.Fatalf("%s verification = %+v", binding.Catalog, binding.Verification)
		}
	}
}
