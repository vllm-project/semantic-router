package config

import (
	"strings"
	"testing"
)

func TestRuntimeMetricsConfigValidation(t *testing.T) {
	valid := RuntimeMetricsConfig{Type: "vllm_router", Endpoint: "https://router.example/prefix", BearerTokenEnv: "ROUTER_TOKEN"}
	if err := validateDecisionMultiFactorAlgorithm("test", &MultiFactorSelectionConfig{RuntimeMetrics: &valid}); err != nil {
		t.Fatal(err)
	}
	for name, mutate := range map[string]func(*RuntimeMetricsConfig){
		"type":        func(c *RuntimeMetricsConfig) { c.Type = "unknown" },
		"scheme":      func(c *RuntimeMetricsConfig) { c.Endpoint = "file:///workers" },
		"credentials": func(c *RuntimeMetricsConfig) { c.Endpoint = "https://u:p@router.example" },
		"query":       func(c *RuntimeMetricsConfig) { c.Endpoint = "https://router.example?token=private" },
		"timeout":     func(c *RuntimeMetricsConfig) { c.TimeoutMillis = -1 },
		"refresh":     func(c *RuntimeMetricsConfig) { c.RefreshMillis = 60001 },
		"policy":      func(c *RuntimeMetricsConfig) { c.OnError = "ignore" },
		"token":       func(c *RuntimeMetricsConfig) { c.BearerTokenEnv = "literal secret" },
	} {
		t.Run(name, func(t *testing.T) {
			cfg := valid
			mutate(&cfg)
			if err := validateDecisionMultiFactorAlgorithm("test", &MultiFactorSelectionConfig{RuntimeMetrics: &cfg}); err == nil {
				t.Fatal("invalid runtime metrics accepted")
			}
		})
	}
}

func TestSchedulingOwnersAreExplicitAndBounded(t *testing.T) {
	base := RuntimeMetricsConfig{Type: "vllm_router", Endpoint: "http://router", SchedulingEndpoints: map[string]string{"m": "http://owner"}}
	if err := validateRuntimeMetrics(&base, "metrics"); err != nil {
		t.Fatal(err)
	}
	for name, change := range map[string]func(*RuntimeMetricsConfig){
		"ttl": func(c *RuntimeMetricsConfig) { c.RefreshMillis = 100 },
		"auth": func(c *RuntimeMetricsConfig) {
			c.SchedulingEndpoints = map[string]string{"m": "http://secret:password@owner"}
		},
		"ambiguous": func(c *RuntimeMetricsConfig) {
			c.SchedulingEndpoints = map[string]string{"a": "http://owner/", "b": "http://owner"}
		},
		"empty": func(c *RuntimeMetricsConfig) { c.SchedulingEndpoints = map[string]string{"": "http://owner"} },
	} {
		t.Run(name, func(t *testing.T) {
			c := base
			change(&c)
			if validateRuntimeMetrics(&c, "metrics") == nil {
				t.Fatal("invalid scheduler source accepted")
			}
		})
	}
}

func TestDynamoRuntimeMetricsConfig(t *testing.T) {
	cfg := &MultiFactorSelectionConfig{RuntimeMetrics: &RuntimeMetricsConfig{Type: "dynamo", Endpoint: "http://frontend:8000"}}
	if err := validateDecisionMultiFactorAlgorithm("test", cfg); err != nil {
		t.Fatal(err)
	}
	cfg.RuntimeMetrics.SchedulingEndpoints = map[string]string{"m": "http://owner"}
	if err := validateDecisionMultiFactorAlgorithm("test", cfg); err == nil || !strings.Contains(err.Error(), "scheduling_endpoints") {
		t.Fatalf("expected Dynamo to reject scheduling_endpoints, got %v", err)
	}
}
