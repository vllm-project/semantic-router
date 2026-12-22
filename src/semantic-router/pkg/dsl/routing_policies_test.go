package dsl

import (
	"reflect"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestRoutingPoliciesRoundTrip(t *testing.T) {
	source := `ROUTING {candidate_requirements: {capabilities: declared}}
MODEL local {context_window_size: 8192 max_output_tokens: 1024 capabilities: ["chat"]}
RECIPE secondary {
 ROUTING {candidate_requirements: {context: known_limits}}
}
ENTRYPOINT {model_names: ["secondary"] recipe: secondary}
`
	cfg, errs := Compile(source)
	if len(errs) > 0 {
		t.Fatal(errs)
	}
	text, err := DecompileConfig(cfg)
	if err != nil {
		t.Fatal(err)
	}
	again, errs := Compile(text)
	if len(errs) > 0 {
		t.Fatal(errs)
	}
	if !reflect.DeepEqual(cfg.Recipes, again.Recipes) || !reflect.DeepEqual(cfg.CandidateRequirements, again.CandidateRequirements) || again.ModelConfig["local"].MaxOutputTokens != 1024 {
		t.Fatalf("DSL roundtrip lost contract:\n%s", text)
	}
	ast := ProgramToJSON(DecompileRoutingToAST(cfg))
	if !reflect.DeepEqual(ast.CandidateRequirements, cfg.CandidateRequirements) {
		t.Fatal("builder AST lost policies")
	}
	data, err := EmitRoutingYAMLFromConfig(cfg)
	if err != nil {
		t.Fatal(err)
	}
	parsed, err := config.ParseYAMLBytes(append([]byte("version: v0.5\n"), data...))
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(parsed.CandidateRequirements, cfg.CandidateRequirements) {
		t.Fatal("YAML lost candidate requirements")
	}
	if _, crdErr := EmitCRD(cfg, "test", "default"); crdErr == nil {
		t.Fatal("CRD silently discarded named routing")
	}
	defaultOnly, errs := Compile(`ROUTING {candidate_requirements: {context: known_limits}}`)
	if len(errs) > 0 {
		t.Fatal(errs)
	}
	crd, err := EmitCRD(defaultOnly, "test", "default")
	if err != nil || !strings.Contains(string(crd), "candidate_requirements:") {
		t.Fatalf("default CRD lost policy: %v\n%s", err, crd)
	}
}

func TestReplayPluginOverridesRoundTrip(t *testing.T) {
	for _, fields := range []string{
		"", "enabled: false", "capture_personal_data: false", `prompt_capture: "none"`, `prompt_capture: "verified"`,
		"capture_request_body: false capture_response_body: false max_tool_trace_bytes: 0 max_tool_trace_steps: 0",
		"enabled: true capture_personal_data: true max_records: 500 max_body_bytes: 2048",
		`enabled: true prompt_capture: "raw" capture_tool_results: true max_tool_trace_bytes: 8192`,
		`enabled: true cost_baseline_model: "premium-model"`,
		`enabled: false shadow: {models: ["candidate"] sample_rate: 0}`,
		`shadow: {models: [" candidate ", "other"] sample_rate: 0.5 execution: {max_concurrency: 1.0 max_queue_size: 8 timeout: "1m30s"} budget: {max_response_bytes: 4.0} capture: {enabled: true max_bytes: 1024}}`,
		`shadow: {sample_rate: 0 execution: {timeout: "1s"} capture: {enabled: true}}`,
	} {
		t.Run(fields, func(t *testing.T) {
			cfg, errs := Compile("ROUTE everything {PRIORITY 1 MODEL \"local\" PLUGIN router_replay {" + fields + "}}")
			if len(errs) > 0 {
				t.Fatal(errs)
			}
			original, err := cfg.Decisions[0].Plugins[0].Configuration.AsStringMap()
			if err != nil {
				t.Fatal(err)
			}
			text, err := DecompileConfig(cfg)
			if err != nil {
				t.Fatal(err)
			}
			again, errs := Compile(text)
			if len(errs) > 0 {
				t.Fatal(errs)
			}
			got, err := again.Decisions[0].Plugins[0].Configuration.AsStringMap()
			if err != nil || !reflect.DeepEqual(got, original) {
				t.Fatalf("plugin overrides changed: %v\n%s", err, text)
			}
			astConfig, errs := CompileAST(DecompileRoutingToAST(cfg))
			if len(errs) > 0 {
				t.Fatal(errs)
			}
			ast, err := astConfig.Decisions[0].Plugins[0].Configuration.AsStringMap()
			if err != nil || !reflect.DeepEqual(ast, original) {
				t.Fatalf("AST overrides changed: %v %+v", err, ast)
			}
		})
	}
	for _, fields := range []string{`capture_personal_data: "false"`, `prompt_capture: "full"`, `prompt_capture: true`, `capture_request_body: 1`, `enabled: true unknown_field: false`, `cost_baseline_model: 3`} {
		if _, errs := Compile("ROUTE invalid {PRIORITY 1 MODEL \"local\" PLUGIN router_replay {" + fields + "}}"); len(errs) == 0 {
			t.Fatalf("accepted invalid replay override: %s", fields)
		}
	}
}

func TestRoutingPoliciesRejectInvalidDSL(t *testing.T) {
	for _, source := range []string{
		`ROUTING {candidate_requirements: {context: bounded}}`,
		`ROUTING {candidate_requirements: {capability: declared}}`,
		`ROUTING {candidate_requirements: false}`,
		`ROUTING {data_policy: {replay: false}}`,
		`ROUTING {strategy: priority data_policy: {replay: false}}`,
		`ROUTING {data_policy: {replay: false, unknown: 1}}`,
	} {
		if _, errs := Compile(source); len(errs) == 0 {
			t.Errorf("accepted invalid policy: %s", source)
		}
	}
}

func TestMultiFactorRuntimeMetricsRoundTrip(t *testing.T) {
	source := `ROUTE choose {
 PRIORITY 1
 MODEL "a", "b"
 ALGORITHM multi_factor {
  runtime_metrics: {type: "vllm_router", endpoint: "http://router:8000", bearer_token_env: "FLEET_TOKEN", on_error: local, timeout_millis: 250, refresh_millis: 1000, scheduling_endpoints: {a: "http://sched-a:8100"}, model_ids: {a: "served-a"}}
  weights: {quality: 0.4, latency: 0.2, cost: 0.2, load: 0.1, kv_pressure: 0.05, headroom: 0.05}
  on_no_candidates: fail
 }
}`
	cfg, errs := Compile(source)
	if len(errs) > 0 {
		t.Fatal(errs)
	}
	want := cfg.Decisions[0].Algorithm
	metrics := want.MultiFactor.RuntimeMetrics
	if metrics == nil || metrics.Type != "vllm_router" || metrics.Endpoint != "http://router:8000" ||
		metrics.BearerTokenEnv != "FLEET_TOKEN" || metrics.OnError != "local" ||
		metrics.TimeoutMillis != 250 || metrics.RefreshMillis != 1000 ||
		metrics.SchedulingEndpoints["a"] != "http://sched-a:8100" || metrics.ModelIDs["a"] != "served-a" {
		t.Fatalf("compile lost runtime_metrics: %+v", metrics)
	}
	if want.MultiFactor.Weights == nil || want.MultiFactor.Weights.KVPressure != 0.05 || want.MultiFactor.Weights.Headroom != 0.05 {
		t.Fatalf("compile lost capacity weights: %+v", want.MultiFactor.Weights)
	}
	output, err := DecompileConfig(cfg)
	if err != nil {
		t.Fatal(err)
	}
	again, errs := Compile(output)
	if len(errs) > 0 {
		t.Fatal(errs)
	}
	if !reflect.DeepEqual(want, again.Decisions[0].Algorithm) {
		t.Fatalf("algorithm changed:\n%s", output)
	}
}

func TestMultiFactorObjectiveAndQualityRoundTrip(t *testing.T) {
	source := `ROUTE choose {
 PRIORITY 1
 MODEL "a", "b"
 ALGORITHM multi_factor {
  minimum_candidates: 1
  objective: {strategy: lexicographic, priorities: [{factor: latency, tolerance: 0.05}, {factor: cost}]}
  quality: {index: "vllm-sr/general@1.0.0", on_missing: exclude, min_coverage: 0.8, min_score: 0}
  latency_metric: ttft
  latency_percentile: 90
  on_no_candidates: fail
  estimates: {mode: observe, deployment: estimator, timeout_ms: 300}
 }
}`
	cfg, errs := Compile(source)
	if len(errs) > 0 {
		t.Fatal(errs)
	}
	want := cfg.Decisions[0].Algorithm
	if estimates := want.MultiFactor.Estimates; estimates == nil || *estimates != (config.MultiFactorEstimatesConfig{Mode: "observe", Deployment: "estimator", TimeoutMs: 300}) {
		t.Fatalf("compile lost the estimates: %+v", estimates)
	}
	if want.MultiFactor.Objective == nil || want.MultiFactor.Quality.MinScore == nil || *want.MultiFactor.Quality.MinScore != 0 || want.MultiFactor.Quality.MinCoverage != 0.8 || want.MultiFactor.LatencyMetric != "ttft" {
		t.Fatal("compile lost fields")
	}
	output, err := DecompileConfig(cfg)
	if err != nil {
		t.Fatal(err)
	}
	again, errs := Compile(output)
	if len(errs) > 0 {
		t.Fatal(errs)
	}
	if !reflect.DeepEqual(want, again.Decisions[0].Algorithm) {
		t.Fatalf("algorithm changed:\n%s", output)
	}
	for _, bad := range []string{
		strings.Replace(source, "min_coverage: 0.8", "min_coverge: 0.8", 1),
		strings.Replace(source, "priorities: [{factor: latency, tolerance: 0.05}, {factor: cost}]", "priorities: false", 1),
		strings.Replace(source, "timeout_ms: 300", "timeout: 300", 1),
	} {
		if _, errs := Compile(bad); len(errs) == 0 {
			t.Fatal("invalid algorithm field was silently discarded")
		}
	}
}

// Apply mode, the utility objective and the estimated cost ceiling survive
// compile and decompile.
func TestMultiFactorAppliedEstimatesRoundTrip(t *testing.T) {
	source := `ROUTE choose {
 PRIORITY 1
 MODEL "a", "b"
 ALGORITHM multi_factor {
  objective: {strategy: utility, value_per_success: 0.01}
  slo: {max_estimated_cost: 0.002}
  estimates: {mode: apply}
 }
}`
	cfg, errs := Compile(source)
	if len(errs) > 0 {
		t.Fatal(errs)
	}
	want := cfg.Decisions[0].Algorithm
	multiFactor := want.MultiFactor
	if multiFactor.Objective.Strategy != config.MultiFactorObjectiveUtility || multiFactor.Objective.ValuePerSuccess != 0.01 ||
		multiFactor.SLO.MaxEstimatedCost != 0.002 || multiFactor.Estimates.Mode != config.MultiFactorEstimatesModeApply {
		t.Fatalf("compile lost fields: %+v", multiFactor)
	}
	output, err := DecompileConfig(cfg)
	if err != nil {
		t.Fatal(err)
	}
	again, errs := Compile(output)
	if len(errs) > 0 {
		t.Fatal(errs)
	}
	if !reflect.DeepEqual(want, again.Decisions[0].Algorithm) {
		t.Fatalf("algorithm changed:\n%s", output)
	}
}

func TestRequestParamsDefaultRoundTrip(t *testing.T) {
	source := `ROUTE bounded {
 PRIORITY 1
 MODEL "local"
 PLUGIN request_params {default_max_tokens: 4096 max_tokens_limit: 8192 reasoning_budget_tokens: 2048}
}`
	cfg, errs := Compile(source)
	if len(errs) > 0 {
		t.Fatal(errs)
	}
	output, err := DecompileConfig(cfg)
	if err != nil {
		t.Fatal(err)
	}
	again, errs := Compile(output)
	if len(errs) > 0 {
		t.Fatal(errs)
	}
	want := cfg.Decisions[0].GetRequestParamsConfig()
	if want.ReasoningBudgetTokens == nil || *want.ReasoningBudgetTokens != 2048 {
		t.Fatalf("reasoning budget missing: %s", output)
	}
	if want.DefaultMaxTokens == nil || want.DefaultMaxTokens.Value != 4096 || !reflect.DeepEqual(want, again.Decisions[0].GetRequestParamsConfig()) {
		t.Fatalf("request default lost through DSL: %s", output)
	}
	ast := DecompileRoutingToAST(cfg)
	astCfg, errs := CompileAST(ast)
	if len(errs) > 0 || !reflect.DeepEqual(want, astCfg.Decisions[0].GetRequestParamsConfig()) {
		t.Fatalf("AST roundtrip changed output default: %v", errs)
	}
	for _, value := range []string{"0", "-1", "1.5", `"4096"`} {
		if _, errs := Compile(strings.Replace(source, "default_max_tokens: 4096", "default_max_tokens: "+value, 1)); len(errs) == 0 {
			t.Errorf("accepted invalid default %s", value)
		}
	}
}

// A route that turns an inherited fast_response off keeps enabled: false
// through the DSL, which would otherwise answer every request it routes.
func TestFastResponseEnabledRoundTrip(t *testing.T) {
	source := `ROUTE open {
 PRIORITY 1
 MODEL "local"
 PLUGIN fast_response {enabled: false}
}`
	cfg, errs := Compile(source)
	if len(errs) > 0 {
		t.Fatal(errs)
	}
	output, err := DecompileConfig(cfg)
	if err != nil {
		t.Fatal(err)
	}
	again, errs := Compile(output)
	if len(errs) > 0 {
		t.Fatal(errs)
	}
	ast := DecompileRoutingToAST(cfg)
	astCfg, errs := CompileAST(ast)
	if len(errs) > 0 {
		t.Fatal(errs)
	}
	for name, decision := range map[string]config.Decision{"compiled": cfg.Decisions[0], "text": again.Decisions[0], "ast": astCfg.Decisions[0]} {
		if !decision.HasPlugin(config.DecisionPluginFastResponse) || decision.GetFastResponseConfig() != nil {
			t.Fatalf("%s: fast_response is not turned off: %s", name, output)
		}
	}
}

func TestAutomaticOutputAndForecastRoundTrip(t *testing.T) {
	source := `ROUTE capacity {
 PRIORITY 1
 MODEL "local"
 ALGORITHM multi_factor {expected_output_tokens: 4096}
 PLUGIN request_params {default_max_tokens: "auto"}
}`
	cfg, errs := Compile(source)
	if len(errs) > 0 {
		t.Fatal(errs)
	}
	text, err := DecompileConfig(cfg)
	if err != nil {
		t.Fatal(err)
	}
	parsed, errs := Compile(text)
	if len(errs) > 0 {
		t.Fatal(errs)
	}
	if !parsed.Decisions[0].GetRequestParamsConfig().DefaultMaxTokens.IsAuto() || *parsed.Decisions[0].Algorithm.MultiFactor.ExpectedOutputTokens != 4096 {
		t.Fatalf("auto/forecast lost: %s", text)
	}
	astConfig, errs := CompileAST(DecompileRoutingToAST(cfg))
	if len(errs) > 0 || !reflect.DeepEqual(cfg.Decisions[0].GetRequestParamsConfig(), astConfig.Decisions[0].GetRequestParamsConfig()) {
		t.Fatalf("AST lost automatic default: %v", errs)
	}
}

func TestReplayShadowRejectsInvalidDSL(t *testing.T) {
	for _, fields := range []string{
		`models: [1]`, `models: "a"`, `model: "a"`,
		`models: ["a"] enabled: false`,
		`models: ["a"] max_concurrency: 2`,

		`models: ["a"] sample_rate: true`,
		`models: ["a"] sample_rate: "0.5"`,

		`models: ["a"] execution: {max_queue_size: 2.5}`,
		`models: ["a"] execution: {max_concurrency: true}`,

		`models: ["a"] execution: {timeout: 30}`,
		`models: ["a"] budget: "bad"`,
		`models: ["a"] budget: {max_response_bytes: "2"}`,

		`models: ["a"] budget: {max_estimated_tokens: 0}`,
		`models: ["a"] budget: {max_estimated_tokens: 2.5}`,
		`models: ["a"] budget: {max_estimated_cost: 0}`,
		`models: ["a"] budget: {max_estimated_cost: -0.01}`,
		`models: ["a"] budget: {max_estimated_cost: "0.01"}`,
		`models: ["a"] budget: {max_tokens: 100}`,
		`models: ["a"] capture: {enabled: 1}`,

		`models: ["a"] capture: {bogus: true}`,
	} {
		t.Run(fields, func(t *testing.T) {
			// Disabled Replay still requires a well-typed plugin payload.
			source := `ROUTE invalid {PRIORITY 1 MODEL "primary" PLUGIN router_replay {enabled: false shadow: {` + fields + `}}}`
			if _, errs := Compile(source); len(errs) == 0 {
				t.Fatalf("accepted invalid shadow: %s", fields)
			}
		})
	}
}

func TestReplayShadowPartialOverrideInheritsRecipeModels(t *testing.T) {
	cfg := mustCompile(t, `
ROUTING {plugins: [{type: "router_replay", configuration: {shadow: {models: ["a", "b"]}}}]}
ROUTE r {PRIORITY 1 MODEL "primary"
  PLUGIN router_replay {enabled: false shadow: {sample_rate: 0 execution: {timeout: "1s"} capture: {enabled: true}}}
}`)
	replay := cfg.Decisions[0].GetRouterReplayConfig()
	if replay == nil || replay.Shadow == nil {
		t.Fatal("layering lost the shadow")
	}
	shadow := replay.Shadow
	if !reflect.DeepEqual(shadow.Models, []string{"a", "b"}) || shadow.SampleRate == nil || *shadow.SampleRate != 0 || shadow.Execution.Timeout != "1s" || !shadow.Capture.Enabled {
		t.Fatalf("partial override lost inherited fields: %#v", shadow)
	}
}
