package config

import (
	"reflect"
	"strings"
	"testing"
)

func TestCanonicalProviderDefaultsAreKnownFields(t *testing.T) {
	raw, err := parseRawConfigMap([]byte(`
version: v0.5
providers:
  defaults:
    model: private-model
    reasoning_effort: medium
`))
	if err != nil {
		t.Fatalf("parse canonical provider defaults: %v", err)
	}

	if diagnostics := collectUnknownFields(raw, reflect.TypeOf(CanonicalConfig{})); len(diagnostics) != 0 {
		t.Fatalf("canonical provider defaults produced unknown-field diagnostics: %v", diagnostics)
	}
}

func TestProviderFeaturedMetadataIsNotAUserModelCardField(t *testing.T) {
	raw, err := parseRawConfigMap([]byte(`
version: v0.5
providers:
  defaults:
    model: private-model
  models:
    - name: private-model
      presentation:
        logo: monogram
        monogram: P
        monochrome: false
        featured: true
recipes:
  - name: default
`))
	if err != nil {
		t.Fatalf("parse canonical config: %v", err)
	}

	diagnostics := collectUnknownFields(raw, reflect.TypeOf(CanonicalConfig{}))
	if len(diagnostics) != 1 || !strings.Contains(diagnostics[0], `unknown field "featured"`) {
		t.Fatalf("featured must remain repository-only Provider metadata, diagnostics: %v", diagnostics)
	}
}

func TestParseYAMLBytesRejectsUnknownCanonicalField(t *testing.T) {
	_, err := ParseYAMLBytes([]byte(`
version: v0.5
providers:
  defaults:
    model: private-model
  models:
    - name: private-model
      descriptin: typo
recipes:
  - name: default
`))
	if err == nil {
		t.Fatal("expected unknown canonical field to be rejected")
	}
	for _, fragment := range []string{
		`unknown field "descriptin"`,
		"providers.models",
		`did you mean "description"`,
	} {
		if !strings.Contains(err.Error(), fragment) {
			t.Fatalf("expected error to contain %q, got: %s", fragment, err)
		}
	}
}

func TestParseYAMLBytesRejectsLegacyUserConfigLayout(t *testing.T) {
	legacyYAML := []byte(`
version: v0.5
signals:
  keywords:
    - name: urgent_keywords
      operator: OR
      keywords: ["urgent"]
decisions:
  - name: urgent_route
    rules:
      operator: AND
      conditions:
        - type: keyword
          name: urgent_keywords
    modelRefs:
      - model: qwen2.5:3b
        use_reasoning: false
providers:
  default_model: qwen2.5:3b
  models:
    - name: qwen2.5:3b
      endpoints:
        - endpoint: 127.0.0.1:11434
`)

	_, err := ParseYAMLBytes(legacyYAML)
	if err == nil {
		t.Fatal("expected legacy user config layout to be rejected")
	}

	message := err.Error()
	for _, fragment := range []string{
		"signals: removed_section: top-level signals belongs to the layout before config v0.3; run `vllm-sr config migrate` (" + previousReleaseLayout + ")",
		"decisions: removed_section: top-level decisions belongs to the layout before config v0.3",
		"providers.default_model: removed_field: providers.default_model belongs to the provider catalog before config v0.3",
		"providers.models[qwen2.5:3b].endpoints: removed_field: providers.models[qwen2.5:3b].endpoints belongs to the provider catalog before config v0.3",
	} {
		if !strings.Contains(message, fragment) {
			t.Fatalf("expected error to mention %q, got: %s", fragment, message)
		}
	}
}

func TestParseYAMLBytesRejectsTopLevelLegacyRuntimeLayout(t *testing.T) {
	legacyYAML := []byte(`
version: v0.5
default_model: qwen2.5:3b
semantic_cache:
  enabled: false
`)

	_, err := ParseYAMLBytes(legacyYAML)
	if err == nil {
		t.Fatal("expected top-level legacy runtime layout to be rejected")
	}

	message := err.Error()
	for _, fragment := range []string{
		"default_model: removed_section: top-level default_model belongs to the layout before config v0.3",
		"semantic_cache: removed_section: top-level semantic_cache belongs to the layout before config v0.3",
	} {
		if !strings.Contains(message, fragment) {
			t.Fatalf("expected error to mention %q, got: %s", fragment, message)
		}
	}
}

func TestParseYAMLBytesAllowsRoutingOnlyDefaultModel(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte(`
version: v0.5
providers:
  defaults:
    model: private-model
  models:
    - name: private-model
      description: Metadata-only routing model
recipes:
  - name: default
`))
	if err != nil {
		t.Fatalf("expected routing-only default model to be valid: %v", err)
	}
	if cfg.DefaultModel != "private-model" {
		t.Fatalf("default model = %q, want private-model", cfg.DefaultModel)
	}
	if cfg.EffectiveModelRegistry == nil {
		t.Fatal("expected routing-only model to be materialized")
	}
	if _, ok := cfg.EffectiveModelRegistry.Model("private-model"); !ok {
		t.Fatal("expected routing-only model in effective registry")
	}
}

func TestParseYAMLBytesMaterializesRichCustomModelCard(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte(`
version: v0.5
providers:
  defaults:
    model: private-model
  models:
    - name: private-model
      provider_model_id: acme/reasoner-awq
      backend_refs:
        - provider: vllm
          endpoint: 127.0.0.1:8000/v1
      publisher: Acme Research
      presentation:
        logo: https://models.example/acme.svg
        monogram: A
        monochrome: false
      distribution:
        type: open_weights
        source: https://models.example/acme-reasoner
        license: Apache-2.0
recipes:
  - name: default
`))
	if err != nil {
		t.Fatalf("expected rich custom card to be valid: %v", err)
	}
	model, ok := cfg.EffectiveModelRegistry.Model("private-model")
	if !ok {
		t.Fatal("expected custom model in effective registry")
	}
	if model.Card.Card.Publisher != "Acme Research" ||
		model.Card.Card.Distribution.License != "Apache-2.0" ||
		model.Card.Card.Presentation.Monogram != "A" {
		t.Fatalf("unexpected custom model card: %+v", model.Card.Card)
	}
}

func TestParseYAMLBytesRejectsDeprecatedGlobalModulesLayout(t *testing.T) {
	canonicalYAML := []byte(`
version: v0.5
listeners:
  - name: http
    address: 0.0.0.0
    port: 8899
providers:
  defaults:
    model: qwen2.5:3b
  models:
    - name: qwen2.5:3b
      backend_refs:
        - endpoint: 127.0.0.1:11434
          provider: vllm
recipes:
  - name: default
    decisions:
      - name: default-route
        description: fallback
        priority: 100
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: qwen2.5:3b
global:
  modules:
    prompt_guard:
      model_ref: prompt_guard
`)

	_, err := ParseYAMLBytes(canonicalYAML)
	if err == nil {
		t.Fatal("expected deprecated global.modules layout to be rejected")
	}
	if !strings.Contains(err.Error(), "global.modules") {
		t.Fatalf("expected error to mention global.modules, got: %v", err)
	}
}

func TestParseYAMLBytesRejectsDeprecatedGlobalModelCatalogEmbeddingsBertLayout(t *testing.T) {
	canonicalYAML := []byte(`
version: v0.5
listeners:
  - name: http
    address: 0.0.0.0
    port: 8899
providers:
  defaults:
    model: qwen2.5:3b
  models:
    - name: qwen2.5:3b
      backend_refs:
        - endpoint: 127.0.0.1:11434
          provider: vllm
recipes:
  - name: default
    decisions:
      - name: default-route
        description: fallback
        priority: 100
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: qwen2.5:3b
global:
  model_catalog:
    embeddings:
      bert:
        model_id: models/mom-embedding-light
        threshold: 0.6
        use_cpu: true
`)

	_, err := ParseYAMLBytes(canonicalYAML)
	if err == nil {
		t.Fatal("expected deprecated global.model_catalog.embeddings.bert layout to be rejected")
	}
	if !strings.Contains(err.Error(), "global.model_catalog.embeddings.bert") {
		t.Fatalf("expected error to mention global.model_catalog.embeddings.bert, got: %v", err)
	}
}

func TestParseYAMLBytesRejectsDeprecatedDecisionModelSelectionAlgorithmField(t *testing.T) {
	canonicalYAML := []byte(`
version: v0.5
listeners:
  - name: http
    address: 0.0.0.0
    port: 8899
providers:
  defaults:
    model: qwen2.5:3b
  models:
    - name: qwen2.5:3b
      backend_refs:
        - endpoint: 127.0.0.1:11434
          provider: vllm
recipes:
  - name: default
    decisions:
      - name: support-route
        description: fallback
        priority: 100
        rules:
          operator: AND
          conditions: []
        modelSelectionAlgorithm:
          enabled: true
          method: router_dc
        modelRefs:
          - model: qwen2.5:3b
            use_reasoning: false
global:
  router:
    strategy: priority
`)

	_, err := ParseYAMLBytes(canonicalYAML)
	if err == nil {
		t.Fatal("expected deprecated decision modelSelectionAlgorithm field to be rejected")
	}
	if !strings.Contains(err.Error(), "recipes[default].decisions[0].modelSelectionAlgorithm") {
		t.Fatalf("expected error to mention deprecated decision field, got: %v", err)
	}
}

func TestParseYAMLBytesParsesNestedCanonicalModelCatalog(t *testing.T) {
	canonicalYAML := []byte(`
version: v0.5
listeners:
  - name: http
    address: 0.0.0.0
    port: 8899
providers:
  defaults:
    model: qwen2.5:3b
    reasoning_effort: low
  models:
    - name: qwen2.5:3b
      reasoning:
        family: qwen3
      provider_model_id: served-qwen
      backend_refs:
        - name: primary
          provider: vllm
          endpoint: 127.0.0.1:11434
          protocol: http
      param_size: 3b
recipes:
  - name: default
global:
  router:
    clear_route_cache: false
    streamed_body:
      enabled: true
      max_bytes: 4096
      timeout_sec: 12
  stores:
    response_cache: {}
  model_catalog:
    deployments:
      remote-embed: {provider: openai_embeddings, endpoint: "http://embed:8000/v1", model: e5}
    embeddings:
      default: {deployment: remote-embed}
`)

	cfg, err := ParseYAMLBytes(canonicalYAML)
	if err != nil {
		t.Fatalf("ParseYAMLBytes returned error: %v", err)
	}

	if cfg.DefaultModel != "qwen2.5:3b" {
		t.Fatalf("expected default model to be preserved, got %q", cfg.DefaultModel)
	}
	if cfg.DefaultReasoningEffort != "low" {
		t.Fatalf("expected default reasoning effort to be preserved, got %q", cfg.DefaultReasoningEffort)
	}
	if cfg.ClearRouteCache {
		t.Fatal("expected clear_route_cache override to be false")
	}
	if !cfg.StreamedBodyMode || cfg.MaxStreamedBodyBytes != 4096 || cfg.StreamedBodyTimeoutSec != 12 {
		t.Fatalf("expected streamed body runtime override, got enabled=%v max=%d timeout=%d", cfg.StreamedBodyMode, cfg.MaxStreamedBodyBytes, cfg.StreamedBodyTimeoutSec)
	}
	if cfg.SemanticCache.InUse {
		t.Fatal("expected semantic cache enabled override to be false")
	}
	if cfg.EmbeddingDeployment != "remote-embed" {
		t.Fatalf("expected the embeddings.default override, got %q", cfg.EmbeddingDeployment)
	}
	if got := cfg.ModelConfig["qwen2.5:3b"].ReasoningFamily; got != "qwen3" {
		t.Fatalf("expected provider model reasoning family, got %q", got)
	}
	if len(cfg.VLLMEndpoints) != 1 || cfg.VLLMEndpoints[0].Name != "qwen2.5:3b_primary" {
		t.Fatalf("expected canonical provider endpoint to normalize, got %#v", cfg.VLLMEndpoints)
	}
}

func TestParseYAMLBytesPreservesGlobalServiceDefaultsForSparseCanonicalOverrides(t *testing.T) {
	canonicalYAML := []byte(`
version: v0.5
listeners:
  - name: http
    address: 0.0.0.0
    port: 8888
providers:
  defaults:
    model: qwen3
  models:
    - name: qwen3
      provider_model_id: qwen3
      backend_refs:
        - endpoint: 127.0.0.1:8000
          provider: vllm
recipes:
  - name: default
    signals:
      domains: [{name: general, labels: [other]}]
    decisions:
      - name: default_route
        priority: 1
        rules:
          operator: OR
          conditions:
            - type: domain
              name: general
        modelRefs:
          - model: qwen3
global:
  stores:
    memory:
      auto_store: true
  plugins:
    - type: context
      configuration:
        enabled: true
        sources:
          - type: memory
`)

	cfg, err := ParseYAMLBytes(canonicalYAML)
	if err != nil {
		t.Fatalf("ParseYAMLBytes returned error: %v", err)
	}

	if !cfg.ResponseAPI.Enabled {
		t.Fatal("expected sparse global override to preserve default response_api.enabled=true")
	}
	if cfg.ResponseAPI.StoreBackend != "memory" {
		t.Fatalf("expected response api backend to keep default, got %q", cfg.ResponseAPI.StoreBackend)
	}
	if cfg.ResponseAPI.TTLSeconds != 86400 {
		t.Fatalf("expected response api ttl default to be preserved, got %d", cfg.ResponseAPI.TTLSeconds)
	}
	if !cfg.UsesRouterReplay() {
		t.Fatal("expected sparse global override to keep the default routing record of router_replay")
	}
	if cfg.RouterReplay.StoreBackend != "file" {
		t.Fatalf("expected router replay backend to keep default, got %q", cfg.RouterReplay.StoreBackend)
	}
	if cfg.RouterReplay.TTLSeconds != 2592000 {
		t.Fatalf("expected router replay ttl default to be preserved, got %d", cfg.RouterReplay.TTLSeconds)
	}
	if !cfg.Memory.InUse || !cfg.Memory.AutoStore {
		t.Fatalf("expected memory override to still apply, got enabled=%v auto_store=%v", cfg.Memory.InUse, cfg.Memory.AutoStore)
	}
	if got := cfg.Memory.Persistence.Queue; got != 64 {
		t.Fatalf("expected sparse memory override to preserve default persistence queue 64, got %d", got)
	}
}

func TestParseYAMLBytesPreservesProviderModelPricing(t *testing.T) {
	canonicalYAML := []byte(`
version: v0.5
listeners:
  - name: http
    address: 0.0.0.0
    port: 8888
providers:
  defaults:
    model: qwen3
  models:
    - name: qwen3
      provider_model_id: qwen3
      pricing:
        currency: USD
        prompt_per_1m: 0.24
        cached_input_per_1m: 0.06
        cache_write_per_1m: 0.30
        completion_per_1m: 0.96
      backend_refs:
        - endpoint: 127.0.0.1:8000
          provider: vllm
recipes:
  - name: default
    signals:
      domains: [{name: general, labels: [other]}]
    decisions:
      - name: default_route
        priority: 1
        rules:
          operator: OR
          conditions:
            - type: domain
              name: general
        modelRefs:
          - model: qwen3
`)

	cfg, err := ParseYAMLBytes(canonicalYAML)
	if err != nil {
		t.Fatalf("ParseYAMLBytes returned error: %v", err)
	}

	pricing := cfg.ModelConfig["qwen3"].Pricing
	if pricing.PromptPer1M != 0.24 || pricing.CachedInputPer1M == nil || *pricing.CachedInputPer1M != 0.06 || pricing.CacheWritePer1M == nil || *pricing.CacheWritePer1M != 0.30 || pricing.CompletionPer1M != 0.96 || pricing.Currency != "USD" {
		t.Fatalf("expected provider pricing to be preserved in model config, got %#v", pricing)
	}

	promptPer1M, completionPer1M, currency, ok := cfg.GetModelPricing("qwen3")
	if !ok {
		t.Fatal("expected GetModelPricing to resolve provider pricing")
	}
	if promptPer1M != 0.24 || completionPer1M != 0.96 || currency != "USD" {
		t.Fatalf(
			"expected GetModelPricing to return provider pricing, got prompt=%v completion=%v currency=%q",
			promptPer1M,
			completionPer1M,
			currency,
		)
	}
}

func TestGetModelPricingResolvesProviderModelIDFromCanonicalConfig(t *testing.T) {
	canonicalYAML := []byte(`
version: v0.5
listeners: []
providers:
  defaults:
    model: claude-haiku
  models:
    - name: claude-haiku
      provider_model_id: eu.anthropic.claude-haiku-4-5-20251001-v1:0
      pricing:
        currency: USD
        prompt_per_1m: 1.00
        completion_per_1m: 5.00
recipes:
  - name: default
    signals:
      domains: [{name: general, labels: [other]}]
    decisions:
      - name: default
        priority: 1
        rules:
          operator: OR
          conditions:
            - type: domain
              name: general
        modelRefs:
          - model: claude-haiku
`)

	cfg, err := ParseYAMLBytes(canonicalYAML)
	if err != nil {
		t.Fatalf("ParseYAMLBytes returned error: %v", err)
	}

	// An external-gateway metadata-only model should still have ExternalModelIDs populated.
	params := cfg.ModelConfig["claude-haiku"]
	if len(params.ExternalModelIDs) == 0 {
		t.Fatal("expected ExternalModelIDs to be populated for metadata-only model")
	}

	// Pricing lookup by provider model ID should work
	prompt, completion, currency, ok := cfg.GetModelPricing("eu.anthropic.claude-haiku-4-5-20251001-v1:0")
	if !ok {
		t.Fatal("expected pricing lookup by provider model ID to succeed")
	}
	if prompt != 1.00 || completion != 5.00 || currency != "USD" {
		t.Fatalf("provider ID lookup: got prompt=%v completion=%v currency=%q", prompt, completion, currency)
	}
}

func TestProviderBackendRefProviderDrivesEndpointTypeForModelIDRewrite(t *testing.T) {
	canonicalYAML := []byte(`
version: v0.5
providers:
  defaults:
    model: gpt-worker
  models:
    - name: gpt-worker
      provider_model_id: openai/gpt-5.5
      backend_refs:
        - name: openrouter
          endpoint: https://openrouter.ai/api/v1
          provider: openai
recipes:
  - name: default
    decisions:
      - name: default
        priority: 1
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: gpt-worker
`)

	cfg, err := ParseYAMLBytes(canonicalYAML)
	if err != nil {
		t.Fatalf("ParseYAMLBytes returned error: %v", err)
	}

	endpointName := cfg.ModelConfig["gpt-worker"].PreferredEndpoints[0]
	endpoint, ok := cfg.GetEndpointByName(endpointName)
	if !ok {
		t.Fatalf("endpoint %q not found", endpointName)
	}
	if endpoint.Type != "openai" {
		t.Fatalf("endpoint.Type = %q, want openai", endpoint.Type)
	}
	if got := cfg.ResolveExternalModelID("gpt-worker", endpointName); got != "openai/gpt-5.5" {
		t.Fatalf("ResolveExternalModelID() = %q, want openai/gpt-5.5", got)
	}
}

func TestGetModelPricingTreatsExplicitZeroPricingAsConfigured(t *testing.T) {
	cfg := &RouterConfig{
		BackendModels: BackendModels{
			ModelConfig: map[string]ModelParams{
				"qwen-rocm": {
					Pricing: ModelPricing{
						Currency:        "USD",
						PromptPer1M:     0,
						CompletionPer1M: 0,
					},
				},
			},
		},
	}

	promptPer1M, completionPer1M, currency, ok := cfg.GetModelPricing("qwen-rocm")
	if !ok {
		t.Fatal("expected explicit zero pricing to be treated as configured")
	}
	if promptPer1M != 0 || completionPer1M != 0 || currency != "USD" {
		t.Fatalf(
			"expected zero pricing with USD currency, got prompt=%v completion=%v currency=%q",
			promptPer1M,
			completionPer1M,
			currency,
		)
	}
}

func TestGetModelPricingResolvesProviderModelID(t *testing.T) {
	cfg := &RouterConfig{
		BackendModels: BackendModels{
			ModelConfig: map[string]ModelParams{
				"claude-opus-4-6": {
					Pricing: ModelPricing{
						Currency:        "USD",
						PromptPer1M:     5.50,
						CompletionPer1M: 27.50,
					},
					ExternalModelIDs: map[string]string{
						"default": "eu.anthropic.claude-opus-4-6-v1",
					},
				},
			},
		},
	}

	// Lookup by short name should work as before
	prompt, completion, currency, ok := cfg.GetModelPricing("claude-opus-4-6")
	if !ok {
		t.Fatal("expected pricing lookup by short name to succeed")
	}
	if prompt != 5.50 || completion != 27.50 || currency != "USD" {
		t.Fatalf("short name lookup: got prompt=%v completion=%v currency=%q", prompt, completion, currency)
	}

	// Lookup by provider model ID (Envoy AI Gateway rewrites to this)
	prompt, completion, currency, ok = cfg.GetModelPricing("eu.anthropic.claude-opus-4-6-v1")
	if !ok {
		t.Fatal("expected pricing lookup by provider model ID to succeed")
	}
	if prompt != 5.50 || completion != 27.50 || currency != "USD" {
		t.Fatalf("provider ID lookup: got prompt=%v completion=%v currency=%q", prompt, completion, currency)
	}

	// Unknown model should still return false
	_, _, _, ok = cfg.GetModelPricing("nonexistent-model")
	if ok {
		t.Fatal("expected pricing lookup for unknown model to return false")
	}
}

func TestParseYAMLBytesAppliesCanonicalRouterConfigSource(t *testing.T) {
	canonicalYAML := []byte(`
version: v0.5
listeners: []
providers:
  defaults: {}
recipes:
  - name: default
    signals: {}
global:
  router:
    config_source: kubernetes
`)

	cfg, err := ParseYAMLBytes(canonicalYAML)
	if err != nil {
		t.Fatalf("ParseYAMLBytes returned error: %v", err)
	}
	if cfg.ConfigSource != ConfigSourceKubernetes {
		t.Fatalf("expected ConfigSourceKubernetes, got %q", cfg.ConfigSource)
	}
}

const configSourceDocument = `
version: v0.5
listeners: []
providers:
  defaults: {}
recipes:
  - name: default
    signals: {}
global:
  router:
    config_source: `

// Only the exact value kubernetes starts the CRD controller, so a misspelled
// source must not load as a file configuration.
func TestParseYAMLBytesRefusesUnknownRouterConfigSource(t *testing.T) {
	for _, source := range []string{"file", "kubernetes"} {
		cfg, err := ParseYAMLBytes([]byte(configSourceDocument + source + "\n"))
		if err != nil || string(cfg.ConfigSource) != source {
			t.Fatalf("config_source %q: %v", source, err)
		}
	}
	for _, source := range []string{"kubrenetes", "Kubernetes", "k8s"} {
		cfg, err := ParseYAMLBytes([]byte(configSourceDocument + source + "\n"))
		want := `global.router.config_source: "` + source + `" is not supported, use one of: file, kubernetes`
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("config_source %q: error %v, want %q", source, err, want)
		}
		if cfg != nil {
			t.Errorf("config_source %q: an invalid config was returned", source)
		}
	}
}

// A load that keeps environment references as written cannot judge a
// config_source written as one; the Router's own load resolves it and does.
func TestParseYAMLBytesChecksRouterConfigSourceAfterEnvExpansion(t *testing.T) {
	document := []byte(configSourceDocument + "${VSR_TEST_CONFIG_SOURCE}\n")
	if _, err := ParseYAMLBytesWithoutEnvExpansion(document); err != nil {
		t.Fatalf("a load that keeps the reference refuses it: %v", err)
	}

	t.Setenv("VSR_TEST_CONFIG_SOURCE", "kubernetes")
	cfg, err := ParseYAMLBytes(document)
	if err != nil || cfg.ConfigSource != ConfigSourceKubernetes {
		t.Fatalf("reference to kubernetes: %v", err)
	}

	t.Setenv("VSR_TEST_CONFIG_SOURCE", "kubrenetes")
	want := `global.router.config_source: "kubrenetes" is not supported, use one of: file, kubernetes`
	if _, err := ParseYAMLBytes(document); err == nil || !strings.Contains(err.Error(), want) {
		t.Fatalf("reference to kubrenetes: error %v, want %q", err, want)
	}
}

func TestParseYAMLBytesParsesCanonicalLoRACatalog(t *testing.T) {
	canonicalYAML := []byte(`
version: v0.5
listeners:
  - name: http
    address: 0.0.0.0
    port: 8888
providers:
  defaults:
    model: qwen3
  models:
    - name: qwen3
      backend_refs:
        - endpoint: 127.0.0.1:8000
          provider: vllm
      loras:
        - name: sql-expert
          description: SQL-specialized adapter
        - name: code-review
recipes:
  - name: default
    signals:
      domains:
        - name: other
          description: fallback
    decisions:
      - name: default_route
        priority: 1
        rules:
          operator: AND
          conditions:
            - type: domain
              name: other
        modelRefs:
          - model: qwen3
            lora_name: sql-expert
`)

	cfg, err := ParseYAMLBytes(canonicalYAML)
	if err != nil {
		t.Fatalf("ParseYAMLBytes returned error: %v", err)
	}

	loras := cfg.ModelConfig["qwen3"].LoRAs
	if len(loras) != 2 {
		t.Fatalf("expected 2 LoRA adapters, got %#v", loras)
	}
	if loras[0].Name != "sql-expert" || loras[0].Description != "SQL-specialized adapter" {
		t.Fatalf("unexpected first LoRA adapter: %#v", loras[0])
	}
	if cfg.Decisions[0].ModelRefs[0].LoRAName != "sql-expert" {
		t.Fatalf("expected lora_name to survive parse, got %q", cfg.Decisions[0].ModelRefs[0].LoRAName)
	}
}

// A configuration written when the Responses store defaulted to Redis names
// only the Redis server. Leaving store_backend out keeps that store; with no
// server named, the default is memory.
func TestResponseAPIStoreDefaultsToTheRedisServerItNames(t *testing.T) {
	for redis, want := range map[string]string{
		"":                                  "memory",
		"redis: {address: redis:6379}":      "redis",
		"redis: {cluster_addresses: [a:1]}": "redis",
		"redis: {config_path: redis.yaml}":  "redis",
	} {
		cfg, err := ParseYAMLBytes([]byte(`
version: v0.5
providers:
  models:
    - name: chat
      provider_model_id: chat
      backend_refs:
        - endpoint: 127.0.0.1:8000
          provider: vllm
recipes:
  - name: default
global:
  services:
    response_api:
      enabled: true
      ` + redis + `
`))
		if err != nil {
			t.Fatalf("%q: %v", redis, err)
		}
		if got := cfg.ResponseAPI.StoreBackend; got != want {
			t.Errorf("%q: store_backend = %q, want %q", redis, got, want)
		}
	}
}
