package config

import "testing"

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

func TestRuntimeMetricsExtendedSurfacesValidation(t *testing.T) {
	tr := true
	valid := RuntimeMetricsConfig{
		Type:                  "vllm_router",
		Endpoint:              "https://router1.example:8080",
		AdditionalEndpoints:   []string{"https://router2.example:8080"},
		PrometheusEndpoints:   []string{"https://router1.example:9090/metrics"},
		WorkerPrometheusURLs:  map[string][]string{"qwen-72b": {"http://worker1:8000/metrics", "http://worker2:8000/metrics"}},
		ModelIDs:              map[string]string{"qwen": "qwen-72b"},
		RouterPolicy:          "cache_aware",
		ScrapeLoads:           &tr,
		ScrapePrometheus:      &tr,
		ScrapeWorkerMetrics:   true,
		FeedbackEnabled:       &tr,
		EmitAffinityHeaders:   &tr,
		SessionAffinityHeader: "x-session-id",
		PrefixHashHeader:      "x-prefix-hash",
		TimeoutMillis:         250,
		RefreshMillis:         1000,
	}
	if err := validateRuntimeMetrics(&valid, "metrics"); err != nil {
		t.Fatalf("expected valid extended RuntimeMetricsConfig, got: %v", err)
	}

	for name, mutate := range map[string]func(*RuntimeMetricsConfig){
		"duplicate_additional_endpoint": func(c *RuntimeMetricsConfig) {
			c.AdditionalEndpoints = []string{"https://router1.example:8080/"}
		},
		"invalid_prometheus_endpoint": func(c *RuntimeMetricsConfig) {
			c.PrometheusEndpoints = []string{"http://user:pass@router1.example:9090/metrics"}
		},
		"empty_worker_prometheus_list": func(c *RuntimeMetricsConfig) {
			c.WorkerPrometheusURLs = map[string][]string{"qwen-72b": {}}
		},
		"invalid_router_policy": func(c *RuntimeMetricsConfig) {
			c.RouterPolicy = "pin_specific_worker"
		},
		"invalid_session_header": func(c *RuntimeMetricsConfig) {
			c.SessionAffinityHeader = "bad header:name"
		},
		"invalid_prefix_header": func(c *RuntimeMetricsConfig) {
			c.PrefixHashHeader = "bad\nheader"
		},
		"refresh_too_short_for_aux_scrapes": func(c *RuntimeMetricsConfig) {
			c.TimeoutMillis = 400
			c.RefreshMillis = 500
		},
	} {
		t.Run(name, func(t *testing.T) {
			cp := valid
			mutate(&cp)
			if err := validateRuntimeMetrics(&cp, "metrics"); err == nil {
				t.Fatalf("expected validation failure for %s", name)
			}
		})
	}
}
