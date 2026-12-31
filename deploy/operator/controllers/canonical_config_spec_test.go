package controllers

import (
	"context"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	apiextensionsv1 "k8s.io/apiextensions-apiserver/pkg/apis/apiextensions/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/yaml"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestBuildCanonicalConfigAppliesOperatorDefaults(t *testing.T) {
	r := &SemanticRouterReconciler{}
	sr := &vllmv1alpha1.SemanticRouter{
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Config: vllmv1alpha1.ConfigSpec{
				Strategy:        "priority",
				ReasoningEffort: "high",
				ComplexityRules: []vllmv1alpha1.ComplexityRulesConfig{
					{Name: "code", Description: "Code difficulty"},
				},
			},
		},
	}

	canonical, err := r.buildCanonicalConfig(context.Background(), sr)
	if err != nil {
		t.Fatalf("buildCanonicalConfig failed: %v", err)
	}

	assertOperatorRouterProviderConfig(t, canonical)
	assertOperatorComplexityConfig(t, defaultRecipe(canonical).Signals.Complexity)
}

func TestOperatorResponseCacheConfigNormalizesLegacyAndRejectsConflict(t *testing.T) {
	legacy := &vllmv1alpha1.SemanticCacheConfig{Enabled: ptr.To(true)}
	got, err := operatorResponseCacheConfig(vllmv1alpha1.ConfigSpec{SemanticCache: legacy})
	if err != nil || got != legacy {
		t.Fatalf("legacy response cache = %v, %v", got, err)
	}
	_, err = operatorResponseCacheConfig(vllmv1alpha1.ConfigSpec{
		ResponseCache: legacy,
		SemanticCache: legacy.DeepCopy(),
	})
	if err == nil {
		t.Fatal("operatorResponseCacheConfig() accepted canonical and legacy fields")
	}
}

func TestBuildCanonicalConfigAppliesCanonicalRoutingOverride(t *testing.T) {
	r := &SemanticRouterReconciler{}
	sr := &vllmv1alpha1.SemanticRouter{
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Config: vllmv1alpha1.ConfigSpec{
				Recipes: rawCanonicalRoutingJSON(t, `[{"name": "default",
					"signals": {
						"conversation": [
							{
								"name": "active_tool_use",
								"feature": {
									"type": "count",
									"source": {"type": "assistant_tool_cycle"}
								},
								"predicate": {"gte": 1}
							}
						],
						"keywords": [
							{
								"name": "critical_payment_event",
								"operator": "AND",
								"keywords": ["payment_failed", "critical"]
							}
						]
					},
					"projections": {
						"scores": [
							{
								"name": "session_risk_score",
								"method": "weighted_sum",
								"inputs": [
									{"type": "keyword", "name": "critical_payment_event", "weight": 1.0, "value_source": "binary"}
								]
							}
						],
						"mappings": [
							{
								"name": "session_risk_band",
								"source": "session_risk_score",
								"method": "threshold_bands",
								"outputs": [
									{"name": "risk_high", "gte": 0.8}
								]
							}
						]
					},
					"decisions": [
						{
							"name": "agentic_workflow_route",
							"rules": {
								"operator": "AND",
								"conditions": [
									{"type": "conversation", "name": "active_tool_use"},
									{"type": "keyword", "name": "critical_payment_event"},
									{"type": "projection", "name": "risk_high"}
								]
							},
							"modelRefs": [
								{"model": "fast-model"},
								{"model": "deep-model"}
							],
							"algorithm": {
								"type": "multi_factor",
								"multi_factor": {
									"weights": {"quality": 0.6, "cost": 0.4}
								}
							}
						}
					]
				}]`),
			},
		},
	}

	canonical, err := r.buildCanonicalConfig(context.Background(), sr)
	if err != nil {
		t.Fatalf("buildCanonicalConfig failed: %v", err)
	}

	assertCanonicalDefaultRecipe(t, canonical)
}

func TestBuildCanonicalConfigPreservesDecisionAlgorithm(t *testing.T) {
	r := &SemanticRouterReconciler{}
	sr := &vllmv1alpha1.SemanticRouter{
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Config: vllmv1alpha1.ConfigSpec{
				Decisions: []vllmv1alpha1.DecisionConfig{
					{
						Name: "weighted-route",
						Rules: vllmv1alpha1.RuleCombinationConfig{
							Operator:  "AND",
							OnUnknown: "fail_request",
							Conditions: []vllmv1alpha1.RuleConditionConfig{
								{Type: "keyword", Name: "critical_payment_event"},
							},
						},
						ModelRefs: []vllmv1alpha1.ModelRefConfig{
							{Model: "fast-model"},
							{Model: "deep-model"},
						},
						Algorithm: rawCanonicalRoutingJSON(t, `{
							"type": "multi_factor",
							"multi_factor": {
								"weights": {"quality": 0.6, "cost": 0.4}
							}
						}`),
					},
				},
			},
		},
	}

	canonical, err := r.buildCanonicalConfig(context.Background(), sr)
	if err != nil {
		t.Fatalf("buildCanonicalConfig failed: %v", err)
	}

	if len(defaultRecipe(canonical).Decisions) != 1 {
		t.Fatalf("expected one decision, got %#v", defaultRecipe(canonical).Decisions)
	}
	algorithm := defaultRecipe(canonical).Decisions[0].Algorithm
	if algorithm == nil || algorithm.Type != "multi_factor" || algorithm.MultiFactor == nil || algorithm.MultiFactor.Weights == nil {
		t.Fatalf("expected multi_factor algorithm to survive typed decision conversion, got %#v", algorithm)
	}
	if algorithm.MultiFactor.Weights.Quality != 0.6 || algorithm.MultiFactor.Weights.Cost != 0.4 {
		t.Fatalf("expected multi_factor weights to survive typed decision conversion, got %#v", algorithm.MultiFactor)
	}
	if defaultRecipe(canonical).Decisions[0].Rules.Conditions[0].Type != "keyword" {
		t.Fatalf("expected keyword condition to survive typed decision conversion, got %#v", defaultRecipe(canonical).Decisions[0].Rules)
	}
	if defaultRecipe(canonical).Decisions[0].Rules.OnUnknown != "fail_request" {
		t.Fatalf("expected on_unknown to survive typed decision conversion, got %#v", defaultRecipe(canonical).Decisions[0].Rules)
	}
}

func TestBuildCanonicalConfigCarriesDecisionReliabilityAndFallback(t *testing.T) {
	r := &SemanticRouterReconciler{}
	sr := &vllmv1alpha1.SemanticRouter{
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Config: vllmv1alpha1.ConfigSpec{
				Decisions: []vllmv1alpha1.DecisionConfig{{
					Name: "long_report",
					Rules: vllmv1alpha1.RuleCombinationConfig{
						Operator:   "AND",
						Conditions: []vllmv1alpha1.RuleConditionConfig{{Type: "keyword", Name: "long_report"}},
					},
					ModelRefs: []vllmv1alpha1.ModelRefConfig{{Model: "small"}, {Model: "large"}},
					Reliability: &vllmv1alpha1.DecisionReliabilityConfig{
						TotalTimeout: "600s", PerTryTimeout: "300s", RetryCount: ptr.To[int32](1),
						RetryOn: "reset", RetriableStatusCodes: []int32{429},
					},
					Fallback: &vllmv1alpha1.DecisionFallbackConfig{
						Enabled: ptr.To(true), MaxAttempts: 2, TotalTimeout: "900s", PerAttemptTimeout: "450s",
						RetryableStatusCodes: []int32{502, 503},
					},
				}},
			},
		},
	}

	canonical, err := r.buildCanonicalConfig(context.Background(), sr)
	if err != nil {
		t.Fatalf("buildCanonicalConfig failed: %v", err)
	}
	if len(defaultRecipe(canonical).Decisions) != 1 {
		t.Fatalf("expected one decision, got %#v", defaultRecipe(canonical).Decisions)
	}
	decision := defaultRecipe(canonical).Decisions[0]
	reliability := decision.Reliability
	if reliability == nil || reliability.TotalTimeout != "600s" || reliability.PerTryTimeout != "300s" ||
		reliability.RetryCount == nil || *reliability.RetryCount != 1 || reliability.RetryOn != "reset" ||
		len(reliability.RetriableStatusCodes) != 1 || reliability.RetriableStatusCodes[0] != 429 {
		t.Fatalf("decision reliability = %#v, want the CR's block", reliability)
	}
	fallback := decision.Fallback
	if fallback == nil || fallback.Enabled == nil || !*fallback.Enabled || fallback.MaxAttempts != 2 ||
		fallback.TotalTimeout != 900*time.Second || fallback.PerAttemptTimeout != 450*time.Second ||
		len(fallback.RetryableStatusCodes) != 2 {
		t.Fatalf("decision fallback = %#v, want the CR's block", fallback)
	}
}

func TestConfigRoutingIsRefusedWithItsReplacement(t *testing.T) {
	r := &SemanticRouterReconciler{}
	global := routerconfig.DefaultCanonicalGlobal()
	canonical := &routerconfig.CanonicalConfig{Global: &global}
	err := r.applyOperatorRouting(canonical, vllmv1alpha1.ConfigSpec{Routing: rawCanonicalRoutingJSON(t, `{"decisions":[]}`)})
	if err == nil || !strings.Contains(err.Error(), "config.routing is removed") || !strings.Contains(err.Error(), "config.recipes") {
		t.Fatalf("config.routing was not refused with its replacement: %v", err)
	}
}

// Several recipes publish their entrypoints, and config.models states facts
// on the provider models of the same name.
func TestConfigRecipesEntrypointsAndModelFacts(t *testing.T) {
	global := routerconfig.DefaultCanonicalGlobal()
	canonical := &routerconfig.CanonicalConfig{Global: &global, Providers: routerconfig.CanonicalProviders{
		Models: []routerconfig.CanonicalProviderModel{{Name: "local"}},
	}}
	if err := applyOperatorRecipes(canonical, configRoutingSpec{
		recipes:     rawCanonicalRoutingJSON(t, `[{"name":"default","strategy":"priority"},{"name":"private","decisions":[]}]`),
		entrypoints: rawCanonicalRoutingJSON(t, `[{"model_names":["vllm-sr/auto"],"recipe":"default","default":true},{"model_names":["acme/private"],"recipe":"private"}]`),
		models:      rawCanonicalRoutingJSON(t, `[{"name":"local","capabilities":["chat"],"context_window_size":32768}]`),
	}); err != nil {
		t.Fatal(err)
	}
	if len(canonical.Recipes) != 2 || defaultRecipe(canonical).Strategy != "priority" || canonical.Recipes[1].Name != "private" {
		t.Fatalf("recipes = %+v", canonical.Recipes)
	}
	if len(canonical.Entrypoints) != 2 || !canonical.Entrypoints[0].Default {
		t.Fatalf("entrypoints = %+v", canonical.Entrypoints)
	}
	if facts := canonical.Providers.Models[0].ModelFacts; facts.ContextWindowSize != 32768 || len(facts.Capabilities) != 1 {
		t.Fatalf("model facts = %+v", facts)
	}
	err := applyOperatorRecipes(canonical, configRoutingSpec{models: rawCanonicalRoutingJSON(t, `[{"name":"local","backend_refs":[{"endpoint":"x:1"}]}]`)})
	if err == nil || !strings.Contains(err.Error(), "its transport comes from vllmEndpoints") {
		t.Fatalf("config.models accepted a transport: %v", err)
	}
}

func TestBuildCanonicalConfigCarriesDecisionOutput(t *testing.T) {
	r := &SemanticRouterReconciler{}
	sr := &vllmv1alpha1.SemanticRouter{
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Config: vllmv1alpha1.ConfigSpec{
				Decisions: []vllmv1alpha1.DecisionConfig{{
					Name: "image",
					Rules: vllmv1alpha1.RuleCombinationConfig{
						Operator:   "AND",
						Conditions: []vllmv1alpha1.RuleConditionConfig{{Type: "modality", Name: "wants_image"}},
					},
					ModelRefs: []vllmv1alpha1.ModelRefConfig{{Model: "painter"}},
					Output:    rawCanonicalRoutingJSON(t, `{"kind":["text","image"],"action":"generate"}`),
				}},
			},
		},
	}

	canonical, err := r.buildCanonicalConfig(context.Background(), sr)
	if err != nil {
		t.Fatalf("buildCanonicalConfig failed: %v", err)
	}
	decisions := defaultRecipe(canonical).Decisions
	if len(decisions) != 1 {
		t.Fatalf("expected one decision, got %#v", decisions)
	}
	output := decisions[0].Output
	if output == nil || output.String() != "[text, image]" || output.EffectiveAction() != "generate" {
		t.Fatalf("decision output = %#v, want the CR's contract", output)
	}
}

func rawCanonicalRoutingJSON(t *testing.T, raw string) *apiextensionsv1.JSON {
	t.Helper()

	return &apiextensionsv1.JSON{Raw: []byte(raw)}
}

func assertOperatorRouterProviderConfig(t *testing.T, canonical *routerconfig.CanonicalConfig) {
	t.Helper()

	if canonical.Global.Router.Strategy != "priority" {
		t.Fatalf("expected priority strategy, got %q", canonical.Global.Router.Strategy)
	}
	if canonical.Providers.Defaults.DefaultReasoningEffort != "high" {
		t.Fatalf("unexpected default reasoning effort: %q", canonical.Providers.Defaults.DefaultReasoningEffort)
	}
}

func assertCanonicalDefaultRecipe(t *testing.T, canonical *routerconfig.CanonicalConfig) {
	t.Helper()

	assertCanonicalConversationSignal(t, defaultRecipe(canonical).Signals.Conversation)
	assertCanonicalKeywordSignal(t, defaultRecipe(canonical).Signals.Keywords)
	assertCanonicalProjectionConfig(t, defaultRecipe(canonical).Projections)
	assertCanonicalAgenticWorkflowDecision(t, defaultRecipe(canonical).Decisions)
}

func assertCanonicalConversationSignal(t *testing.T, signals []routerconfig.ConversationRule) {
	t.Helper()

	if len(signals) != 1 {
		t.Fatalf("expected one conversation signal, got %#v", signals)
	}
	conversation := signals[0]
	if conversation.Name != "active_tool_use" || conversation.Feature.Type != "count" {
		t.Fatalf("unexpected conversation signal: %#v", conversation)
	}
	if conversation.Predicate == nil || conversation.Predicate.GTE == nil || *conversation.Predicate.GTE != 1 {
		t.Fatalf("unexpected conversation predicate: %#v", conversation.Predicate)
	}
}

func assertCanonicalKeywordSignal(t *testing.T, signals []routerconfig.KeywordRule) {
	t.Helper()

	if len(signals) != 1 {
		t.Fatalf("expected one keyword signal, got %#v", signals)
	}
	keyword := signals[0]
	if keyword.Name != "critical_payment_event" || keyword.Operator != "AND" ||
		len(keyword.Keywords) != 2 || keyword.Keywords[0] != "payment_failed" {
		t.Fatalf("unexpected keyword signal: %#v", keyword)
	}
}

func assertCanonicalProjectionConfig(t *testing.T, projections routerconfig.CanonicalProjections) {
	t.Helper()

	if len(projections.Scores) != 1 || len(projections.Mappings) != 1 {
		t.Fatalf("expected projection score and mapping, got %#v", projections)
	}
	if projections.Mappings[0].Outputs[0].Name != "risk_high" {
		t.Fatalf("unexpected projection mapping: %#v", projections.Mappings[0])
	}
}

func assertCanonicalAgenticWorkflowDecision(t *testing.T, decisions []routerconfig.Decision) {
	t.Helper()

	if len(decisions) != 1 {
		t.Fatalf("expected one decision, got %#v", decisions)
	}
	decision := decisions[0]
	if decision.Rules.Operator != "AND" || len(decision.Rules.Conditions) != 3 {
		t.Fatalf("unexpected decision rules: %#v", decision.Rules)
	}
	if decision.Rules.Conditions[0].Type != "conversation" ||
		decision.Rules.Conditions[1].Type != "keyword" ||
		decision.Rules.Conditions[2].Type != "projection" {
		t.Fatalf("unexpected decision condition types: %#v", decision.Rules.Conditions)
	}
	if decision.Algorithm == nil || decision.Algorithm.Type != "multi_factor" || decision.Algorithm.MultiFactor == nil || decision.Algorithm.MultiFactor.Weights == nil {
		t.Fatalf("expected multi_factor algorithm, got %#v", decision.Algorithm)
	}
	if decision.Algorithm.MultiFactor.Weights.Quality != 0.6 || decision.Algorithm.MultiFactor.Weights.Cost != 0.4 {
		t.Fatalf("expected multi_factor weights, got %#v", decision.Algorithm.MultiFactor)
	}
}

func assertOperatorComplexityConfig(t *testing.T, rules []routerconfig.ComplexityRule) {
	t.Helper()

	if len(rules) != 1 || rules[0].Name != "code" || rules[0].Description != "Code difficulty" {
		t.Fatalf("unexpected complexity rules: %#v", rules)
	}
}

func TestOperatorRefusesTheRemovedEmbeddingFields(t *testing.T) {
	r := &SemanticRouterReconciler{}
	canonical := &routerconfig.CanonicalConfig{Global: &routerconfig.CanonicalGlobal{}}
	spec := vllmv1alpha1.ConfigSpec{EmbeddingModels: &apiextensionsv1.JSON{Raw: []byte(`{"mmbert_model_path":"models/x"}`)}}
	if err := r.applyOperatorModelCatalog(canonical, spec); err == nil || !strings.Contains(err.Error(), "config.embedding_models is removed") {
		t.Fatalf("embedding_models: %v", err)
	}
	for field, spec := range map[string]vllmv1alpha1.ConfigSpec{
		"config.response_cache": {ResponseCache: &vllmv1alpha1.SemanticCacheConfig{EmbeddingModel: "qwen3"}},
		"config.semantic_cache": {SemanticCache: &vllmv1alpha1.SemanticCacheConfig{EmbeddingModel: "qwen3"}},
	} {
		if _, err := operatorResponseCacheConfig(spec); err == nil || !strings.Contains(err.Error(), field+".embedding_model is removed") {
			t.Fatalf("%s: %v", field, err)
		}
	}
}

// The modules and fields only the removed classifiers read are refused, not
// dropped, so a resource that writes them learns why.
func TestOperatorRefusesTheRemovedClassifierFields(t *testing.T) {
	r := &SemanticRouterReconciler{}
	block := func(raw string) *apiextensionsv1.JSON { return &apiextensionsv1.JSON{Raw: []byte(raw)} }
	for field, spec := range map[string]vllmv1alpha1.ConfigSpec{
		"config.prompt_guard":     {PromptGuard: block(`{"threshold":"0.6"}`)},
		"config.classifier":       {Classifier: block(`{"pii_model":{"threshold":"0.3"}}`)},
		"config.complexity_model": {ComplexityModel: block(`{}`)},
		"config.external_models":  {ExternalModels: block(`[{"name":"rewriter","model_role":"memory_rewrite"}]`)},
	} {
		canonical := &routerconfig.CanonicalConfig{Global: &routerconfig.CanonicalGlobal{}}
		if err := r.applyOperatorModelCatalog(canonical, spec); err == nil || !strings.Contains(err.Error(), field+" is removed") {
			t.Fatalf("%s: %v", field, err)
		}
	}
	if _, err := r.convertComplexityRules([]vllmv1alpha1.ComplexityRulesConfig{{Name: "code", Threshold: "0.5"}}); err == nil || !strings.Contains(err.Error(), "no longer scores example banks") {
		t.Fatalf("a complexity threshold: %v", err)
	}
}

// The Router reads a CR decision's condition tree as written: labels,
// predicates, on_error and nested operators included.
func TestBuildCanonicalConfigCarriesDecisionConditionTrees(t *testing.T) {
	var decision vllmv1alpha1.DecisionConfig
	if err := yaml.Unmarshal([]byte(`name: nested
modelRefs: [{model: small}]
rules:
  operator: AND
  conditions:
    - {type: complexity, name: needs_reasoning, label: hard}
    - {type: systemone, name: risk, label: RISKY, predicate: {gte: 0.7}, on_error: no_match}
    - operator: OR
      conditions:
        - {type: keyword, name: urgent}
        - {operator: NOT, conditions: [{type: domain, name: other}]}
`), &decision); err != nil {
		t.Fatal(err)
	}
	r := &SemanticRouterReconciler{}
	sr := &vllmv1alpha1.SemanticRouter{Spec: vllmv1alpha1.SemanticRouterSpec{Config: vllmv1alpha1.ConfigSpec{Decisions: []vllmv1alpha1.DecisionConfig{decision}}}}
	canonical, err := r.buildCanonicalConfig(context.Background(), sr)
	if err != nil {
		t.Fatalf("buildCanonicalConfig failed: %v", err)
	}
	want := routerconfig.RuleNode{Operator: "AND", Conditions: []routerconfig.RuleNode{
		{Type: "complexity", Name: "needs_reasoning", Label: "hard"},
		{Type: "systemone", Name: "risk", Label: "RISKY", Predicate: &routerconfig.NumericPredicate{GTE: ptr.To(0.7)}, OnError: "no_match"},
		{Operator: "OR", Conditions: []routerconfig.RuleNode{
			{Type: "keyword", Name: "urgent"},
			{Operator: "NOT", Conditions: []routerconfig.RuleNode{{Type: "domain", Name: "other"}}},
		}},
	}}
	if got := defaultRecipe(canonical).Decisions[0].Rules; !reflect.DeepEqual(got, want) {
		t.Fatalf("decision rules = %#v, want %#v", got, want)
	}
}

// The CRD keeps fractional values as strings. They reach the Router's number
// fields as numbers, while a Router string field keeps the text as written.
func TestOperatorConvertsStringsOnlyForRouterNumberFields(t *testing.T) {
	r := &SemanticRouterReconciler{}
	sr := &vllmv1alpha1.SemanticRouter{Spec: vllmv1alpha1.SemanticRouterSpec{Config: vllmv1alpha1.ConfigSpec{
		API: &vllmv1alpha1.APIConfig{BatchClassification: &vllmv1alpha1.BatchClassificationConfig{
			Metrics: &vllmv1alpha1.BatchMetricsConfig{SampleRate: "0.5", DurationBuckets: []string{"0.001", "2.5", "30"}},
		}},
		Observability: &vllmv1alpha1.ObservabilityConfig{Tracing: &vllmv1alpha1.TracingConfig{
			Sampling: &vllmv1alpha1.SamplingConfig{Type: "probabilistic", Rate: "0.25"},
			Resource: &vllmv1alpha1.ResourceConfig{ServiceName: "2026", ServiceVersion: "1.10", DeploymentEnvironment: "true"},
		}},
	}}}
	data, err := r.generateConfigYAML(context.Background(), sr)
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := routerconfig.ParseYAMLBytes([]byte(data))
	if err != nil {
		t.Fatal(err)
	}
	metrics := cfg.API.BatchClassification.Metrics
	if metrics.SampleRate != 0.5 || !reflect.DeepEqual(metrics.DurationBuckets, []float64{0.001, 2.5, 30}) {
		t.Errorf("sample_rate = %v, duration_buckets = %v, want 0.5 and [0.001 2.5 30]", metrics.SampleRate, metrics.DurationBuckets)
	}
	tracing := cfg.Observability.Tracing
	if tracing.Sampling.Rate != 0.25 {
		t.Errorf("sampling rate = %v, want 0.25", tracing.Sampling.Rate)
	}
	if got := tracing.Resource; got.ServiceName != "2026" || got.ServiceVersion != "1.10" || got.DeploymentEnvironment != "true" {
		t.Errorf("tracing resource = %+v, want service_name 2026, service_version 1.10, deployment_environment true as written", got)
	}
}

// A plugin payload has no Router type to decide, so a string the CR writes
// stays a string, even one that reads as a number.
func TestOperatorKeepsStringsInPluginPayloads(t *testing.T) {
	r := &SemanticRouterReconciler{}
	sr := &vllmv1alpha1.SemanticRouter{Spec: vllmv1alpha1.SemanticRouterSpec{Config: vllmv1alpha1.ConfigSpec{
		Decisions: []vllmv1alpha1.DecisionConfig{{
			Name:      "tagged",
			Rules:     vllmv1alpha1.RuleCombinationConfig{Operator: "AND"},
			ModelRefs: []vllmv1alpha1.ModelRefConfig{{Model: "m"}},
			Plugins: []runtime.RawExtension{{Raw: []byte(`{"type":"header_mutation","configuration":{"add":[` +
				`{"name":"x-version","value":"1.10"},{"name":"x-port","value":"08080"},{"name":"x-flag","value":"true"}]}}`)}},
		}},
	}}}
	canonical, err := r.buildCanonicalConfig(context.Background(), sr)
	if err != nil {
		t.Fatal(err)
	}
	var mutation routerconfig.HeaderMutationPluginConfig
	if err := defaultRecipe(canonical).Decisions[0].Plugins[0].Configuration.DecodeInto(&mutation); err != nil {
		t.Fatalf("the Router cannot read the header_mutation payload: %v", err)
	}
	want := []routerconfig.HeaderPair{{Name: "x-version", Value: "1.10"}, {Name: "x-port", Value: "08080"}, {Name: "x-flag", Value: "true"}}
	if !reflect.DeepEqual(mutation.Add, want) {
		t.Fatalf("header_mutation add = %+v, want %+v", mutation.Add, want)
	}
}

// The Operator has no CRD field for most of global.services and global.stores.
// What it does not set keeps the Router's default, the value the Router uses
// when a configuration leaves global out.
func TestOperatorConfigKeepsTheRouterDefaultsItDoesNotSet(t *testing.T) {
	r := &SemanticRouterReconciler{}
	data, err := r.generateConfigYAML(context.Background(), &vllmv1alpha1.SemanticRouter{})
	if err != nil {
		t.Fatal(err)
	}
	got, err := routerconfig.ParseYAMLBytes([]byte(data))
	if err != nil {
		t.Fatal(err)
	}
	want, err := routerconfig.ParseYAMLBytes([]byte(`version: v0.5
listeners: [{name: http-8801, address: 0.0.0.0, port: 8801, timeout: 300s}]
recipes: [{name: default, signals: {domains: [{name: general, description: General queries, labels: [other]}]}}]
`))
	if err != nil {
		t.Fatal(err)
	}
	for _, field := range []struct {
		name      string
		got, want interface{}
	}{
		{"stores.response_cache.ttl_seconds", got.SemanticCache.TTLSeconds, want.SemanticCache.TTLSeconds},
		{"stores.memory.default_retrieval_limit", got.Memory.DefaultRetrievalLimit, want.Memory.DefaultRetrievalLimit},
		{"services.router_replay.ttl_seconds", got.RouterReplay.TTLSeconds, want.RouterReplay.TTLSeconds},
		{"services.startup_status.store_backend", got.StartupStatus.StoreBackend, want.StartupStatus.StoreBackend},
	} {
		if field.got != field.want {
			t.Errorf("%s = %v, want the Router default %v", field.name, field.got, field.want)
		}
	}
	// Both stay off as before: the Operator deploys neither the trace
	// collector nor the Redis their defaults name.
	if got.Observability.Tracing.Enabled || got.ResponseAPI.Enabled {
		t.Errorf("tracing enabled = %v, response_api enabled = %v, want both off", got.Observability.Tracing.Enabled, got.ResponseAPI.Enabled)
	}
}

// The API server defaults the fields of a tracing block only when the CR wrote
// the block. A block the CR leaves out keeps the Router's defaults: written as
// empty values, it has an exporter type the Router refuses to load.
func TestOmittedTracingBlocksKeepTheRouterDefaults(t *testing.T) {
	structural := loadSemanticRouterStructural(t, filepath.Join("..", "config", "crd", "bases", "vllm.ai_semanticrouters.yaml"))
	for _, tc := range []struct {
		name, tracing string
		want          func(*routerconfig.TracingConfig)
	}{
		{"enabled alone", `{enabled: true}`, func(*routerconfig.TracingConfig) {}},
		{"exporter alone", `{enabled: true, exporter: {endpoint: "otel-collector:4317", insecure: false}}`, func(want *routerconfig.TracingConfig) {
			want.Exporter = routerconfig.TracingExporterConfig{Type: "otlp", Endpoint: "otel-collector:4317", Insecure: false}
		}},
		{"sampling alone", `{enabled: true, sampling: {type: probabilistic, rate: "0"}}`, func(want *routerconfig.TracingConfig) {
			want.Sampling = routerconfig.TracingSamplingConfig{Type: "probabilistic", Rate: 0}
		}},
		{"empty exporter", `{enabled: true, exporter: {}}`, func(want *routerconfig.TracingConfig) {
			want.Exporter = routerconfig.TracingExporterConfig{Type: "otlp", Endpoint: "jaeger:4317", Insecure: true}
		}},
		{"resource alone", `{enabled: true, resource: {service_name: my-router}}`, func(want *routerconfig.TracingConfig) {
			want.Resource = routerconfig.TracingResourceConfig{ServiceName: "my-router", ServiceVersion: "v0.1.0", DeploymentEnvironment: "development"}
		}},
		{"off", `{enabled: false}`, func(want *routerconfig.TracingConfig) { want.Enabled = false }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var spec map[string]interface{}
			if err := yaml.Unmarshal([]byte("config: {observability: {tracing: "+tc.tracing+"}}"), &spec); err != nil {
				t.Fatal(err)
			}
			data, err := (&SemanticRouterReconciler{}).generateConfigYAML(context.Background(), admitSemanticRouter(t, structural, spec))
			if err != nil {
				t.Fatal(err)
			}
			cfg, err := routerconfig.ParseYAMLBytes([]byte(data))
			if err != nil {
				t.Fatalf("the Router refuses the generated configuration: %v", err)
			}
			want := routerconfig.DefaultCanonicalGlobal().Services.Observability.Tracing
			tc.want(&want)
			if got := cfg.Observability.Tracing; got != want {
				t.Errorf("tracing = %+v, want %+v", got, want)
			}
		})
	}
}
