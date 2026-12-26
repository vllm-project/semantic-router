package config

import (
	"reflect"
	"testing"
)

func TestPublicAIListPriceOnlyOnPublicAIHosts(t *testing.T) {
	for endpoint, wantPriced := range map[string]bool{
		"":                                true,
		"https://api.publicai.co/v1":      true,
		"https://provider.example.com/v1": false,
		"http://127.0.0.1:8000/v1":        false,
	} {
		cfg, err := ParseYAMLBytes([]byte(`version: v0.5
providers:
  models:
    - name: hosted
      provider_model_id: swiss-ai/apertus-v1.5-8b
      backend_refs:
        - {name: hosted, endpoint: "` + endpoint + `", provider: publicai}
recipes:
  - name: default
`))
		if err != nil {
			t.Fatalf("%q: %v", endpoint, err)
		}
		pricing, priced := cfg.GetFullModelPricing("hosted")
		if priced != wantPriced {
			t.Fatalf("endpoint %q pricing = %+v, %v; want priced %v", endpoint, pricing, priced, wantPriced)
		}
		if wantPriced && !reflect.DeepEqual(pricing, ModelPricing{
			Currency:        "USD",
			PromptPer1M:     0.10,
			CompletionPer1M: 0.20,
		}) {
			t.Fatalf("endpoint %q pricing = %+v, want Public AI Apertus 8B list price", endpoint, pricing)
		}
	}
}
