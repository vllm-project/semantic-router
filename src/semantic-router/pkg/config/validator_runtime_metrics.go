package config

import (
	"fmt"
	"net/url"
	"regexp"
	"strings"
)

var runtimeMetricsEnvName = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*$`)

func validateRuntimeMetrics(cfg *RuntimeMetricsConfig, path string) error {
	if cfg == nil {
		return nil
	}
	if cfg.Type != "vllm_router" && cfg.Type != "dynamo" {
		return fmt.Errorf("%s.type must be vllm_router or dynamo", path)
	}
	if len(cfg.SchedulingEndpoints) > 0 && cfg.Type != "vllm_router" {
		return fmt.Errorf("%s.scheduling_endpoints requires type vllm_router", path)
	}
	if len(cfg.SchedulingEndpoints) > 16 {
		return fmt.Errorf("%s: at most 16 scheduling endpoints", path)
	}
	timeout, refresh := cfg.TimeoutMillis, cfg.RefreshMillis
	if timeout == 0 {
		timeout = 250
	}
	if refresh == 0 {
		refresh = 1000
	}
	if len(cfg.SchedulingEndpoints) > 0 && refresh < 2*timeout {
		return fmt.Errorf("%s: scheduling observations require refresh_millis >= 2 * timeout_millis", path)
	}
	seen := map[string]bool{}
	for model, endpoint := range cfg.SchedulingEndpoints {
		u, err := url.Parse(endpoint)
		if strings.TrimSpace(model) == "" || model != strings.TrimSpace(model) || err != nil || u.Hostname() == "" || (u.Scheme != "http" && u.Scheme != "https") || u.User != nil || u.RawQuery != "" || u.Fragment != "" || seen[strings.TrimRight(endpoint, "/")] {
			return fmt.Errorf("%s.scheduling_endpoints must identify distinct HTTP(S) owners for explicit model IDs", path)
		}
		seen[strings.TrimRight(endpoint, "/")] = true
	}
	for alias, id := range cfg.ModelIDs {
		if strings.TrimSpace(alias) == "" || alias != strings.TrimSpace(alias) || strings.TrimSpace(id) == "" || id != strings.TrimSpace(id) {
			return fmt.Errorf("%s.model_ids must map nonempty aliases to exact served model IDs", path)
		}
	}
	u, err := url.Parse(cfg.Endpoint)
	if err != nil || u.Hostname() == "" || (u.Scheme != "http" && u.Scheme != "https") || u.User != nil || u.RawQuery != "" || u.Fragment != "" {
		return fmt.Errorf("%s.endpoint must be an HTTP(S) base URL without credentials, query or fragment", path)
	}
	if cfg.TimeoutMillis < 0 || cfg.TimeoutMillis > 60000 || cfg.RefreshMillis < 0 || cfg.RefreshMillis > 60000 {
		return fmt.Errorf("%s timeouts must be within [1, 60000] milliseconds when declared", path)
	}
	if cfg.OnError != "" && cfg.OnError != "fail" && cfg.OnError != "local" {
		return fmt.Errorf("%s.on_error must be fail or local", path)
	}
	if cfg.BearerTokenEnv != "" && !runtimeMetricsEnvName.MatchString(cfg.BearerTokenEnv) {
		return fmt.Errorf("%s.bearer_token_env must name an environment variable", path)
	}
	return nil
}
