package config

import "testing"

// A model's publisher comes from its card, the catalog's or the one its entry
// declares, and an adapter shares its base model's. A model whose card names
// none has none.
func TestAModelsPublisherComesFromItsCard(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte(`version: v0.5
listeners:
  - name: http
    port: 8899
providers:
  models:
    - name: astra
      catalog: openai/gpt-6-astra
      api_format: responses
      backend_refs:
        - name: primary
          provider: openai
          auth: {credential: caller}
    - name: house
      publisher: Example Labs
      api_format: chat_completions
      backend_refs:
        - {name: house, provider: vllm, endpoint: 127.0.0.1:8001}
      loras:
        - name: house-adapter
          description: An adapter of the house model.
    - name: plain
      api_format: chat_completions
      backend_refs:
        - {name: plain, provider: vllm, endpoint: 127.0.0.1:8002}
recipes:
  - name: default
`))
	if err != nil {
		t.Fatal(err)
	}
	for model, want := range map[string]string{"house": "Example Labs", "house-adapter": "Example Labs", "plain": ""} {
		if got := cfg.ModelPublisher(model); got != want {
			t.Errorf("%s's publisher is %q, want %q", model, got, want)
		}
	}
	if got := cfg.ModelPublisher("astra"); got == "" {
		t.Error("a catalog model takes its card's publisher")
	}
}
