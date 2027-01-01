package config

import (
	"fmt"
	"net/url"
	"regexp"
	"strings"
)

var (
	runtimeMetricsEnvName    = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*$`)
	runtimeMetricsHeaderName = regexp.MustCompile(`^[A-Za-z0-9-]+$`)
)

func validateRuntimeMetrics(cfg *RuntimeMetricsConfig, path string) error {
	if cfg == nil {
		return nil
	}
	if len(cfg.SchedulingEndpoints) > 16 {
		return fmt.Errorf("%s: at most 16 scheduling endpoints", path)
	}
	if len(cfg.AdditionalEndpoints) > 15 {
		return fmt.Errorf("%s: at most 15 additional_endpoints", path)
	}
	if len(cfg.PrometheusEndpoints) > 16 {
		return fmt.Errorf("%s: at most 16 prometheus_endpoints", path)
	}
	timeout, refresh := cfg.TimeoutMillis, cfg.RefreshMillis
	if timeout == 0 {
		timeout = 250
	}
	if refresh == 0 {
		refresh = 1000
	}
	hasAuxiliaryScrapes := len(cfg.SchedulingEndpoints) > 0 ||
		len(cfg.AdditionalEndpoints) > 0 ||
		len(cfg.PrometheusEndpoints) > 0 ||
		len(cfg.WorkerPrometheusURLs) > 0 ||
		(cfg.ScrapeLoads != nil && *cfg.ScrapeLoads) ||
		(cfg.ScrapePrometheus != nil && *cfg.ScrapePrometheus) ||
		cfg.ScrapeWorkerMetrics
	if hasAuxiliaryScrapes && refresh < 2*timeout {
		return fmt.Errorf("%s: auxiliary runtime metrics scrapes require refresh_millis >= 2 * timeout_millis", path)
	}
	seen := map[string]bool{}
	for model, endpoint := range cfg.SchedulingEndpoints {
		if strings.TrimSpace(model) == "" || model != strings.TrimSpace(model) || !isValidCleanHTTPURL(endpoint) || seen[strings.TrimRight(endpoint, "/")] {
			return fmt.Errorf("%s.scheduling_endpoints must identify distinct HTTP(S) owners for explicit model IDs", path)
		}
		seen[strings.TrimRight(endpoint, "/")] = true
	}
	seenRouters := map[string]bool{strings.TrimRight(cfg.Endpoint, "/"): true}
	for _, endpoint := range cfg.AdditionalEndpoints {
		norm := strings.TrimRight(endpoint, "/")
		if !isValidCleanHTTPURL(endpoint) || seenRouters[norm] {
			return fmt.Errorf("%s.additional_endpoints must identify distinct HTTP(S) base URLs without credentials, query or fragment", path)
		}
		seenRouters[norm] = true
	}
	seenProm := map[string]bool{}
	for _, endpoint := range cfg.PrometheusEndpoints {
		norm := strings.TrimRight(endpoint, "/")
		if !isValidCleanHTTPURL(endpoint) || seenProm[norm] {
			return fmt.Errorf("%s.prometheus_endpoints must identify distinct HTTP(S) URLs without credentials, query or fragment", path)
		}
		seenProm[norm] = true
	}
	workerTotal := 0
	for model, urls := range cfg.WorkerPrometheusURLs {
		if strings.TrimSpace(model) == "" || model != strings.TrimSpace(model) || len(urls) == 0 {
			return fmt.Errorf("%s.worker_prometheus_urls must map explicit model IDs to non-empty HTTP(S) URL lists", path)
		}
		for _, endpoint := range urls {
			workerTotal++
			if workerTotal > 64 || !isValidCleanHTTPURL(endpoint) {
				return fmt.Errorf("%s.worker_prometheus_urls must contain at most 64 valid HTTP(S) URLs without credentials, query or fragment", path)
			}
		}
	}
	for alias, id := range cfg.ModelIDs {
		if strings.TrimSpace(alias) == "" || alias != strings.TrimSpace(alias) || strings.TrimSpace(id) == "" || id != strings.TrimSpace(id) {
			return fmt.Errorf("%s.model_ids must map nonempty aliases to exact served model IDs", path)
		}
	}
	if cfg.Type != "vllm_router" {
		return fmt.Errorf("%s.type must be vllm_router", path)
	}
	if !isValidCleanHTTPURL(cfg.Endpoint) {
		return fmt.Errorf("%s.endpoint must be an HTTP(S) base URL without credentials, query or fragment", path)
	}
	if cfg.TimeoutMillis < 0 || cfg.TimeoutMillis > 60000 || cfg.RefreshMillis < 0 || cfg.RefreshMillis > 60000 {
		return fmt.Errorf("%s timeouts must be within [1, 60000] milliseconds when declared", path)
	}
	if cfg.OnError != "" && cfg.OnError != "fail" && cfg.OnError != "local" {
		return fmt.Errorf("%s.on_error must be fail or local", path)
	}
	if cfg.RouterPolicy != "" {
		switch strings.ToLower(strings.TrimSpace(cfg.RouterPolicy)) {
		case "round_robin", "round-robin", "random", "power_of_two", "power-of-two", "cache_aware", "cache-aware", "consistent_hash", "consistent-hash", "bucket":
		default:
			return fmt.Errorf("%s.router_policy must be round_robin, random, power_of_two, cache_aware, consistent_hash, or bucket", path)
		}
	}
	if cfg.SessionAffinityHeader != "" && !runtimeMetricsHeaderName.MatchString(cfg.SessionAffinityHeader) {
		return fmt.Errorf("%s.session_affinity_header must be a valid HTTP header name", path)
	}
	if cfg.PrefixHashHeader != "" && !runtimeMetricsHeaderName.MatchString(cfg.PrefixHashHeader) {
		return fmt.Errorf("%s.prefix_hash_header must be a valid HTTP header name", path)
	}
	if cfg.BearerTokenEnv != "" && !runtimeMetricsEnvName.MatchString(cfg.BearerTokenEnv) {
		return fmt.Errorf("%s.bearer_token_env must name an environment variable", path)
	}
	return nil
}

func isValidCleanHTTPURL(raw string) bool {
	u, err := url.Parse(raw)
	if err != nil || u.Hostname() == "" || (u.Scheme != "http" && u.Scheme != "https") || u.User != nil || u.RawQuery != "" || u.Fragment != "" {
		return false
	}
	return true
}
