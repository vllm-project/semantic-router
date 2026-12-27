package config

import (
	"fmt"
	"strings"
	"testing"

	"gopkg.in/yaml.v2"
)

func TestRequestParamsDefaultValidationAndRoundTrip(t *testing.T) {
	template := `recipes:
  - name: default
    decisions:
      - name: bounded
        plugins:
          - type: request_params
            configuration:
              %s
              max_tokens_limit: 8192
`
	for _, field := range []string{"default_max_tokens: 0", "default_max_tokens: -1", "default_max_tokens: 1.5", "default_max_token: 4096"} {
		if _, err := ParseRoutingYAMLBytes([]byte(fmt.Sprintf(template, field))); err == nil {
			t.Errorf("accepted invalid output default: %s", field)
		}
	}
	cfg, err := ParseRoutingYAMLBytes([]byte(fmt.Sprintf(template, "default_max_tokens: 4096")))
	if err != nil {
		t.Fatal(err)
	}
	params := cfg.Decisions[0].GetRequestParamsConfig()
	if params.DefaultMaxTokens == nil || params.DefaultMaxTokens.Value != 4096 || *params.MaxTokensLimit != 8192 {
		t.Fatal("typed payload lost output default")
	}
	encoded, err := yaml.Marshal(CanonicalConfigFromRouterConfig(cfg))
	if err != nil {
		t.Fatal(err)
	}
	again, err := ParseYAMLBytes(encoded)
	if err != nil {
		t.Fatal(err)
	}
	if again.Decisions[0].GetRequestParamsConfig().DefaultMaxTokens.Value != 4096 {
		t.Fatal("canonical export lost output default")
	}
	legacy, err := ParseRoutingYAMLBytes([]byte(fmt.Sprintf(template, "max_n: 1")))
	if err != nil {
		t.Fatal(err)
	}
	if legacy.Decisions[0].GetRequestParamsConfig().DefaultMaxTokens != nil {
		t.Fatal("absent default was inferred")
	}
	if err := ValidateRequestParamsPluginConfig(nil); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(encoded), "default_max_tokens: 4096") {
		t.Fatal("canonical field missing")
	}
}

// A configured limit caps the client's value, so a non-positive one would
// rewrite every request to an invalid max_tokens or n.
func TestRequestParamsRejectsNonPositiveLimits(t *testing.T) {
	template := `recipes:
  - name: default
    decisions:
      - name: bounded
        plugins:
          - type: request_params
            configuration:
              %s
`
	for _, field := range []string{
		"max_tokens_limit: 0", "max_tokens_limit: -1", "max_n: 0", "max_n: -1",
		"{max_tokens_limit: 0, default_max_tokens: 10}",
	} {
		configuration := field
		if strings.HasPrefix(field, "{") {
			configuration = strings.Trim(field, "{}")
			configuration = strings.ReplaceAll(configuration, ", ", "\n              ")
		}
		if _, err := ParseRoutingYAMLBytes([]byte(fmt.Sprintf(template, configuration))); err == nil {
			t.Errorf("accepted a non-positive limit: %s", field)
		}
	}
	for _, field := range []string{"max_tokens_limit: 8192", "max_n: 4"} {
		if _, err := ParseRoutingYAMLBytes([]byte(fmt.Sprintf(template, field))); err != nil {
			t.Errorf("rejected a positive limit %s: %v", field, err)
		}
	}
}

func TestRequestParamsRefusesToBlockStream(t *testing.T) {
	_, err := ParseRoutingYAMLBytes([]byte(`recipes:
  - name: default
    decisions:
      - name: bounded
        plugins:
          - type: request_params
            configuration:
              blocked_params: [temperature, " stream "]
`))
	if err == nil || !strings.Contains(err.Error(), "blocked_params cannot include stream") {
		t.Fatalf("blocked_params [stream] loaded: err=%v", err)
	}
}

func TestRequestParamsSamplingDefaultsValidationAndMerge(t *testing.T) {
	template := `recipes:
  - name: default
    decisions:
      - name: sampling
        plugins:
          - type: request_params
            configuration:
              %s
`
	for _, invalid := range []string{
		"temperature: -0.1",
		"temperature: 2.1",
		"top_p: -0.01",
		"top_p: 1.01",
		"top_k: -2",
		"min_p: -0.01",
		"min_p: 1.01",
		"repetition_penalty: 0",
		"repetition_penalty: -1",
		"frequency_penalty: -2.1",
		"frequency_penalty: 2.1",
		"presence_penalty: -2.1",
		"presence_penalty: 2.1",
	} {
		if _, err := ParseRoutingYAMLBytes([]byte(fmt.Sprintf(template, invalid))); err == nil {
			t.Errorf("accepted out-of-bounds sampling default: %s", invalid)
		}
	}

	cfg, err := ParseRoutingYAMLBytes([]byte(`recipes:
  - name: default
    plugins:
      - type: request_params
        configuration:
          temperature: 0.7
          top_p: 0.9
          top_k: 40
    decisions:
      - name: sampling
        modelRefs:
          - model: gemma4
            request_params:
              temperature: 1.0
              top_p: 0.95
              top_k: 64
          - model: qwen
            request_params:
              presence_penalty: 1.5
        plugins:
          - type: request_params
            configuration:
              top_p: 0.8
              min_p: 0.05
`))
	if err != nil {
		t.Fatalf("valid multi-layer request_params rejected: %v", err)
	}
	decision := cfg.Decisions[0]
	gemmaEff := decision.EffectiveRequestParams(&decision.ModelRefs[0])
	if gemmaEff == nil || gemmaEff.Temperature == nil || *gemmaEff.Temperature != 1.0 ||
		gemmaEff.TopP == nil || *gemmaEff.TopP != 0.95 ||
		gemmaEff.TopK == nil || *gemmaEff.TopK != 64 ||
		gemmaEff.MinP == nil || *gemmaEff.MinP != 0.05 {
		t.Fatalf("unexpected effective gemma4 request_params: %+v", gemmaEff)
	}
	qwenEff := decision.EffectiveRequestParams(&decision.ModelRefs[1])
	if qwenEff == nil || qwenEff.Temperature == nil || *qwenEff.Temperature != 0.7 ||
		qwenEff.TopP == nil || *qwenEff.TopP != 0.8 ||
		qwenEff.TopK == nil || *qwenEff.TopK != 40 ||
		qwenEff.PresencePenalty == nil || *qwenEff.PresencePenalty != 1.5 {
		t.Fatalf("unexpected effective qwen request_params: %+v", qwenEff)
	}

	encoded, err := yaml.Marshal(CanonicalConfigFromRouterConfig(cfg))
	if err != nil {
		t.Fatal(err)
	}
	roundTripped, err := ParseYAMLBytes(encoded)
	if err != nil {
		t.Fatalf("round-trip failed: %v", err)
	}
	rtEff := roundTripped.Decisions[0].EffectiveRequestParams(&roundTripped.Decisions[0].ModelRefs[0])
	if rtEff == nil || rtEff.Temperature == nil || *rtEff.Temperature != 1.0 || rtEff.TopK == nil || *rtEff.TopK != 64 {
		t.Fatalf("canonical round-trip lost ModelRef.RequestParams: %+v", rtEff)
	}
}

func TestModelRefRequestParamsRejectedOnCandidateIterationsAndNativeExecution(t *testing.T) {
	_, err := ParseRoutingYAMLBytes([]byte(`recipes:
  - name: default
    decisions:
      - name: iterated
        candidateIterations:
          - variable: m
            source: models
            models:
              - model: m1
                request_params:
                  temperature: 0.5
        modelRefs:
          - model: m1
`))
	if err == nil || !strings.Contains(err.Error(), "request_params belongs on decision modelRefs") {
		t.Fatalf("expected candidateIterations.models request_params rejection, got %v", err)
	}

	nativeWithRequestParams := strings.Replace(
		nativeRoutingTestYAML,
		"modelRefs: [{model: kai}, {model: strong}, {model: reviewer}]",
		"modelRefs: [{model: kai, request_params: {temperature: 0.2}}, {model: strong}, {model: reviewer}]",
		1,
	)
	_, err = ParseYAMLBytes([]byte(nativeWithRequestParams))
	if err == nil || !strings.Contains(err.Error(), "request_params") {
		t.Fatalf("expected native execution rejection for modelRefs.request_params, got %v", err)
	}
}

func TestRequestParamsEmptyBlockedParamsRoundTripPreservesClear(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte(`version: v0.5
listeners:
  - name: public
    address: 0.0.0.0
    port: 8888
providers:
  defaults:
    model: gemma4
  models:
    - name: gemma4
      backend_refs:
        - name: primary
          endpoint: 127.0.0.1:8000
          protocol: http
    - name: qwen
      backend_refs:
        - name: primary
          endpoint: 127.0.0.1:8001
          protocol: http
recipes:
  - name: default
    decisions:
      - name: route_1
        priority: 10
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: gemma4
            request_params:
              blocked_params: []
          - model: qwen
            request_params:
              temperature: 0.5
        plugins:
          - type: request_params
            configuration:
              blocked_params: [min_p, top_k]
`))
	if err != nil {
		t.Fatalf("parse YAML failed: %v", err)
	}

	encoded, err := yaml.Marshal(CanonicalConfigFromRouterConfig(cfg))
	if err != nil {
		t.Fatalf("marshal canonical YAML failed: %v", err)
	}
	if !strings.Contains(string(encoded), "blocked_params: []") {
		t.Fatalf("expected blocked_params: [] in marshaled YAML, got:\n%s", encoded)
	}

	roundTripped, err := ParseYAMLBytes(encoded)
	if err != nil {
		t.Fatalf("re-parse YAML failed: %v", err)
	}
	decision := roundTripped.Decisions[0]
	if decision.ModelRefs[0].RequestParams == nil || decision.ModelRefs[0].RequestParams.BlockedParams == nil || len(decision.ModelRefs[0].RequestParams.BlockedParams) != 0 {
		t.Fatalf("expected gemma4 ModelRef BlockedParams to stay non-nil empty slice after YAML round-trip, got %+v", decision.ModelRefs[0].RequestParams)
	}
	if decision.ModelRefs[1].RequestParams == nil || decision.ModelRefs[1].RequestParams.BlockedParams != nil {
		t.Fatalf("expected qwen ModelRef BlockedParams to remain nil (inherit) after YAML round-trip, got %+v", decision.ModelRefs[1].RequestParams)
	}
	gemmaEff := decision.EffectiveRequestParams(&decision.ModelRefs[0])
	if len(gemmaEff.BlockedParams) != 0 {
		t.Fatalf("expected gemma4 effective BlockedParams to be cleared after round-trip, got %v", gemmaEff.BlockedParams)
	}
	qwenEff := decision.EffectiveRequestParams(&decision.ModelRefs[1])
	if len(qwenEff.BlockedParams) != 2 {
		t.Fatalf("expected qwen effective BlockedParams to inherit decision blocklist after round-trip, got %v", qwenEff.BlockedParams)
	}
}
