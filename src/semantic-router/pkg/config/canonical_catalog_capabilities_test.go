package config

import (
	"reflect"
	"strings"
	"testing"
)

func TestSparseCustomModelCardCarriesNoDeclaredCapabilities(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte(`
version: v0.5
providers:
  defaults:
    model: base-model
  models:
    - name: base-model
      backend_refs:
        - name: local
          provider: vllm
          endpoint: 127.0.0.1:8000
          weight: 1
recipes:
  - name: default
`))
	if err != nil {
		t.Fatalf("ParseYAMLBytes returned error: %v", err)
	}
	if got := cfg.ModelConfig["base-model"].Capabilities; len(got) != 0 {
		t.Fatalf("sparse custom card must not declare capabilities, got %v", got)
	}
}

// A provider's unsupported capabilities apply by default; a model's explicit
// list composes with them without changing another provider's behavior.
func TestProviderUnsupportedCapabilitiesAreModelDefaults(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte(`
version: v0.5
providers:
  models:
    - name: mistral-model
      backend_refs:
        - provider: mistral
    - name: openai-model
      backend_refs:
        - provider: openai
    - name: gemini-model
      backend_refs:
        - provider: gemini
    - name: groq-model
      backend_refs:
        - provider: groq
    - name: nvidia-model
      backend_refs:
        - provider: nvidia-nim
    - name: explicit-model
      unsupported_capabilities: [sampling_min_p]
      backend_refs:
        - provider: openai
    - name: mistral-explicit-model
      unsupported_capabilities: [sampling_min_p]
      backend_refs:
        - provider: mistral
recipes:
  - name: default
`))
	if err != nil {
		t.Fatalf("ParseYAMLBytes returned error: %v", err)
	}
	for _, test := range []struct {
		model string
		want  []string
	}{
		{model: "mistral-model", want: []string{
			"cache_isolation", "chat_template_kwargs", "developer_role", "end_user_id", "participant_names", "prompt_cache_retention",
			"request_storage", "sampling_logit_bias", "sampling_min_p", "text_verbosity",
		}},
		{model: "openai-model"},
		{model: "gemini-model", want: []string{"prompt_cache_key"}},
		{model: "groq-model", want: []string{"prompt_cache_key"}},
		{model: "nvidia-model", want: []string{"prompt_cache_key"}},
		{model: "explicit-model", want: []string{"sampling_min_p"}},
		{model: "mistral-explicit-model", want: []string{
			"sampling_min_p", "cache_isolation", "chat_template_kwargs", "developer_role", "end_user_id", "participant_names",
			"prompt_cache_retention", "request_storage", "sampling_logit_bias", "text_verbosity",
		}},
	} {
		got := cfg.ModelConfig[test.model].UnsupportedCapabilities
		if len(got) != len(test.want) {
			t.Errorf("%s unsupported capabilities = %v, want %v", test.model, got, test.want)
			continue
		}
		for index, capability := range test.want {
			if got[index] != capability {
				t.Errorf("%s unsupported capabilities = %v, want %v", test.model, got, test.want)
				break
			}
		}
	}
}

// Over an API that doesn't define Anthropic's cache markers, a model gets them
// when its provider or its own entry declares that it reads them, or when it is a
// Claude.
func TestCacheDirectivesAreForBackendsKnownToReadThem(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte(`
version: v0.5
providers:
  models:
    - {name: openrouter, backend_refs: [{provider: openrouter}]}
    - {name: dashscope, backend_refs: [{provider: dashscope}]}
    - {name: openai, backend_refs: [{provider: openai}]}
    - {name: mistral, backend_refs: [{provider: mistral}]}
    - {name: opus, provider_model_id: us.anthropic.Claude-opus-5-6, backend_refs: [{provider: openai-compatible, endpoint: "http://127.0.0.1:4000/v1"}]}
    - {name: catalog-claude, catalog: anthropic/claude-opus-5.5, provider_model_id: big, api_format: openai, backend_refs: [{provider: openai-compatible, endpoint: "http://127.0.0.1:4000/v1"}]}
    - {name: gateway, backend_refs: [{provider: openai-compatible, endpoint: "http://127.0.0.1:4000/v1"}]}
    - {name: declared, capabilities: [chat, tools, cache_directives], backend_refs: [{provider: openai-compatible, endpoint: "http://127.0.0.1:4000/v1"}]}
recipes:
  - name: default
`))
	if err != nil {
		t.Fatalf("ParseYAMLBytes returned error: %v", err)
	}
	for model, want := range map[string]bool{
		"openrouter": true, "dashscope": true, "opus": true, "catalog-claude": true, "declared": true,
		"openai": false, "mistral": false, "gateway": false,
	} {
		if got := cfg.ModelConfig[model].CacheDirectives; got != want {
			t.Errorf("%s gets the client's cache markers: %t, want %t", model, got, want)
		}
	}
}

// Anthropic's own API takes what a client asks for thinking whose prefix changed.
// Whether a gateway in front of a Claude does, its name doesn't say.
func TestBlockBindingIsForBackendsSaidToTakeIt(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte(`
version: v0.5
providers:
  models:
    - {name: anthropic, catalog: anthropic/claude-opus-5.5, backend_refs: [{provider: anthropic}]}
    - {name: gateway, provider_model_id: Claude-Opus-5-6, api_format: anthropic, backend_refs: [{provider: anthropic-compatible, endpoint: "http://127.0.0.1:4000"}]}
    - {name: declared, provider_model_id: Claude-Opus-5-6, api_format: anthropic, capabilities: [chat, tools, thinking_block_binding], backend_refs: [{provider: anthropic-compatible, endpoint: "http://127.0.0.1:4000"}]}
recipes:
  - name: default
`))
	if err != nil {
		t.Fatalf("ParseYAMLBytes returned error: %v", err)
	}
	for model, want := range map[string]bool{"anthropic": true, "gateway": false, "declared": true} {
		if got := cfg.ModelConfig[model].ThinkingBlockBinding; got != want {
			t.Errorf("%s gets thinking.block_binding: %t, want %t", model, got, want)
		}
	}
}

// A model gets the thought signatures of its tool calls back when its provider or
// its own entry declares them, or when it is a Gemini behind a gateway.
func TestThoughtSignaturesAreForGeminis(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte(`
version: v0.5
providers:
  models:
    - {name: google, provider_model_id: flash, backend_refs: [{provider: gemini}]}
    - {name: vertex, provider_model_id: flash, backend_refs: [{provider: vertex-ai, endpoint: "https://vertex.example.com/v1"}]}
    - {name: gateway, provider_model_id: google/Gemini-3.8-flash, backend_refs: [{provider: openai-compatible, endpoint: "http://127.0.0.1:4000/v1"}]}
    - {name: declared, provider_model_id: fast, capabilities: [chat, tools, thought_signatures], backend_refs: [{provider: openai-compatible, endpoint: "http://127.0.0.1:4000/v1"}]}
    - {name: other, provider_model_id: fast, backend_refs: [{provider: openai-compatible, endpoint: "http://127.0.0.1:4000/v1"}]}
    - {name: gemma, provider_model_id: google/gemma-4-31b, backend_refs: [{provider: vllm, endpoint: "http://127.0.0.1:8000/v1"}]}
recipes:
  - name: default
`))
	if err != nil {
		t.Fatalf("ParseYAMLBytes returned error: %v", err)
	}
	for model, want := range map[string]bool{"google": true, "vertex": true, "gateway": true, "declared": true, "other": false, "gemma": false} {
		if got := cfg.ModelConfig[model].ThoughtSignatures; got != want {
			t.Errorf("%s gets thought signatures: %t, want %t", model, got, want)
		}
	}
}

// What a backend does with the reasoning of earlier replies, and with a later
// system message, comes from its provider, and a model's own settings replace it.
func TestWhatABackendTakesIsItsProvidersOrItsModels(t *testing.T) {
	document := `
version: v0.5
providers:
  models:
    - {name: groq, backend_refs: [{provider: groq}]}
    - {name: gemini, backend_refs: [{provider: gemini}]}
    - {name: openai, backend_refs: [{provider: openai}]}
    - {name: vllm, backend_refs: [{provider: vllm, endpoint: "http://127.0.0.1:8000/v1"}]}
    - {name: gateway, reasoning_history: required, system_messages: anywhere, backend_refs: [{provider: openai-compatible, endpoint: "http://127.0.0.1:4000/v1"}]}
    - {name: own-server, reasoning_history: accepted, system_messages: first, backend_refs: [{provider: openai}]}
recipes:
  - name: default
`
	cfg, err := ParseYAMLBytes([]byte(document))
	if err != nil {
		t.Fatalf("ParseYAMLBytes returned error: %v", err)
	}
	type takes struct{ reasoning, system string }
	want := map[string]takes{
		"groq": {"refused", ""}, "gemini": {"", "first"}, "openai": {"refused", "anywhere"}, "vllm": {},
		"gateway": {"required", "anywhere"}, "own-server": {"accepted", "first"},
	}
	for model, want := range want {
		if got := (takes{cfg.ModelConfig[model].ReasoningHistory, cfg.ModelConfig[model].SystemMessages}); got != want {
			t.Errorf("%s: %v, want %v", model, got, want)
		}
	}
	// An export keeps what the operator wrote, and what is in effect for a model
	// nobody wrote.
	openai := cfg.ModelConfig["openai"]
	openai.AuthoredModel = nil
	cfg.ModelConfig["openai"] = openai
	want["groq"], want["gemini"] = takes{}, takes{}
	exported := map[string]takes{}
	for _, model := range CanonicalConfigFromRouterConfig(cfg).Providers.Models {
		exported[model.Name] = takes{model.ReasoningHistory, model.SystemMessages}
	}
	if !reflect.DeepEqual(exported, want) {
		t.Errorf("the export says %v, want %v", exported, want)
	}
	for field, says := range map[string]string{
		"reasoning_history: accepted": `providers.models[own-server].reasoning_history: "never" is none of accepted, refused, required`,
		"system_messages: first":      `providers.models[own-server].system_messages: "never" is none of anywhere, first`,
	} {
		name, _, _ := strings.Cut(field, ":")
		if _, err := ParseYAMLBytes([]byte(strings.Replace(document, field, name+": never", 1))); err == nil || !strings.Contains(err.Error(), says) {
			t.Errorf("an unknown value: %v, want %s", err, says)
		}
	}
}

// A tool that joins in the middle of a conversation, and another effort there,
// need a model that takes them on a provider with a place for them. Of a gateway
// only the operator knows.
func TestAModelTakesChangesInItsConversation(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte(`
version: v0.5
providers:
  models:
    - {name: astra, catalog: openai/gpt-6-astra, backend_refs: [{provider: openai}]}
    - {name: sol, catalog: openai/gpt-5.6-sol, backend_refs: [{provider: openai}]}
    - {name: older, catalog: openai/gpt-5.5, backend_refs: [{provider: openai}]}
    - {name: opus, catalog: anthropic/claude-opus-5.5, backend_refs: [{provider: anthropic}]}
    - {name: elsewhere, catalog: openai/gpt-6-astra, backend_refs: [{provider: openrouter}]}
    - {name: own-name, backend_refs: [{provider: openai}]}
    - {name: gateway, backend_refs: [{provider: openai-compatible, endpoint: "http://127.0.0.1:4000/v1"}]}
    - {name: said, capabilities: [additional_tools, mid_conversation_effort], backend_refs: [{provider: openai-compatible, endpoint: "http://127.0.0.1:4000/v1"}]}
recipes:
  - name: default
`))
	if err != nil {
		t.Fatalf("ParseYAMLBytes returned error: %v", err)
	}
	for model, want := range map[string]struct{ tools, effort bool }{
		"astra": {true, true}, "sol": {true, false}, "older": {}, "opus": {false, true}, "elsewhere": {}, "own-name": {}, "gateway": {}, "said": {true, true},
	} {
		params := cfg.ModelConfig[model]
		if got := (struct{ tools, effort bool }{params.AdditionalTools, params.MidConversationEffort}); got != want {
			t.Errorf("%s: %+v, want %+v", model, got, want)
		}
	}
}

// The efforts a model takes are the operator's word. A decision can't ask for
// another, nor turn reasoning off by one.
func TestReasoningEffortsAModelTakes(t *testing.T) {
	document := `
version: v0.5
providers:
  models:
    - {name: model, reasoning_efforts: EFFORTS, reasoning: {family: gpt-5.6}, backend_refs: [{provider: openai-compatible, endpoint: "http://127.0.0.1:4000/v1"}]}
recipes:
  - name: default
    decisions:
      - {name: all, rules: {operator: AND, conditions: []}, modelRefs: [{model: model, REASONING}]}
`
	for _, test := range []struct{ efforts, reasoning, says string }{
		{"[none, low, high]", "use_reasoning: true, reasoning_effort: high", ""},
		{"[none, low, high]", "use_reasoning: false", ""},
		{"[none, low, high]", "use_reasoning: true, reasoning_effort: medium", `reasoning_effort "medium" is none of the model's reasoning_efforts, none, low, high`},
		{"[none, low, high]", "use_reasoning: true", `reasoning_effort "medium" is none of`}, // the family's default
		{"[low, medium]", "use_reasoning: false", `reasoning_effort "none" is none of`},
		{"[low, turbo]", "use_reasoning: true, reasoning_effort: low", `providers.models[model].reasoning_efforts: "turbo" is given twice or is none of none, minimal, low`},
		{"[low, low]", "use_reasoning: true, reasoning_effort: low", `reasoning_efforts: "low" is given twice`},
	} {
		cfg, err := ParseYAMLBytes([]byte(strings.NewReplacer("EFFORTS", test.efforts, "REASONING", test.reasoning).Replace(document)))
		if test.says != "" {
			if err == nil || !strings.Contains(err.Error(), test.says) {
				t.Errorf("%s, %s: %v, want %s", test.efforts, test.reasoning, err, test.says)
			}
			continue
		}
		if err != nil {
			t.Fatalf("%s, %s: %v", test.efforts, test.reasoning, err)
		}
		for _, authored := range []bool{true, false} {
			if params := cfg.ModelConfig["model"]; !authored {
				params.AuthoredModel = nil
				cfg.ModelConfig["model"] = params
			}
			want := []string{"none", "low", "high"}
			if got := CanonicalConfigFromRouterConfig(cfg).Providers.Models[0].ReasoningEfforts; !reflect.DeepEqual(got, want) {
				t.Errorf("the export says %v, want %v (authored: %t)", got, want, authored)
			}
		}
	}
}

// Who carries a model's encrypted reasoning is the operator's word, by the client's
// API.
func TestWhoCarriesAModelsReasoning(t *testing.T) {
	const document = `
version: v0.5
providers:
  models:
    - {name: model, sealed_reasoning: [CLIENT], backend_refs: [{provider: openai}]}
recipes:
  - name: default
`
	if _, err := ParseYAMLBytes([]byte(strings.Replace(document, "CLIENT", "fax", 1))); err == nil || !strings.Contains(err.Error(), `providers.models[model].sealed_reasoning: "fax" is none of messages, chat, responses`) {
		t.Errorf("an unknown client: %v", err)
	}
	cfg, err := ParseYAMLBytes([]byte(strings.Replace(document, "CLIENT", "messages", 1)))
	if err != nil {
		t.Fatal(err)
	}
	for _, authored := range []bool{true, false} {
		if params := cfg.ModelConfig["model"]; !authored {
			params.AuthoredModel = nil
			cfg.ModelConfig["model"] = params
		}
		want := []string{"messages"}
		if got := CanonicalConfigFromRouterConfig(cfg).Providers.Models[0].SealedReasoning; !reflect.DeepEqual(got, want) || !reflect.DeepEqual(cfg.ModelConfig["model"].SealedReasoning, want) {
			t.Errorf("the export says %v, want %v (authored: %t)", got, want, authored)
		}
	}
}

func TestOperatorModelCardCapabilitiesAreDeclared(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte(`
version: v0.5
providers:
  defaults:
    model: base-model
  models:
    - name: base-model
      backend_refs:
        - name: local
          provider: vllm
          endpoint: 127.0.0.1:8000
          weight: 1
      capabilities: [chat, vision]
recipes:
  - name: default
`))
	if err != nil {
		t.Fatalf("ParseYAMLBytes returned error: %v", err)
	}
	got := cfg.ModelConfig["base-model"].Capabilities
	if len(got) != 2 || got[0] != "chat" || got[1] != "vision" {
		t.Fatalf("operator capabilities must be carried verbatim, got %v", got)
	}
}

// provider_model_id names what the backend serves, not another catalog
// entry, so the Provider mapping's pricing and reasoning stay attached.
func TestCatalogMappingSurvivesProviderModelID(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte(`
version: v0.5
providers:
  defaults:
    model: palmyra
  models:
    - name: palmyra
      catalog: writer/palmyra-x5
      provider_model_id: palmyra-x5-v2
      backend_refs:
        - provider: writer
          api_key: sk-test
    - name: qwen
      catalog: qwen/qwen3.8-27b
      provider_model_id: qwen38
      backend_refs:
        - provider: vllm
          endpoint: http://127.0.0.1:8000/v1
recipes:
  - name: default
`))
	if err != nil {
		t.Fatalf("ParseYAMLBytes returned error: %v", err)
	}
	palmyra := cfg.ModelConfig["palmyra"]
	if palmyra.ExternalModelIDs["writer"] != "palmyra-x5-v2" ||
		palmyra.Pricing.PromptPer1M != 0.6 || palmyra.Pricing.CompletionPer1M != 6.0 {
		t.Fatalf("palmyra model id %q pricing %+v, want palmyra-x5-v2 at 0.6/6.0",
			palmyra.ExternalModelIDs["writer"], palmyra.Pricing)
	}
	qwen := cfg.ProviderProfiles[cfg.ModelConfig["qwen"].PreferredEndpoints[0]]
	if qwen.ReasoningTransport != "top_level_effort_template_switch" {
		t.Fatalf("qwen reasoning transport = %q, want top_level_effort_template_switch", qwen.ReasoningTransport)
	}
}

func TestGemini31ProCatalogCardMaterializesItsLimits(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte(`
version: v0.5
providers:
  models:
    - name: gemini-pro
      catalog: google/gemini-3.1-pro
      backend_refs:
        - provider: gemini
recipes:
  - name: default
`))
	if err != nil {
		t.Fatalf("ParseYAMLBytes returned error: %v", err)
	}
	params := cfg.ModelConfig["gemini-pro"]
	if params.Catalog != "google/gemini-3.1-pro" ||
		params.ContextWindowSize != 1048576 ||
		params.MaxOutputTokens != 65536 {
		t.Fatalf(
			"catalog=%q context_window=%d max_output=%d",
			params.Catalog,
			params.ContextWindowSize,
			params.MaxOutputTokens,
		)
	}
}
