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
	for alias, id := range cfg.ModelIDs {
		if strings.TrimSpace(alias) == "" || alias != strings.TrimSpace(alias) || strings.TrimSpace(id) == "" || id != strings.TrimSpace(id) {
			return fmt.Errorf("%s.model_ids must map nonempty aliases to exact served model IDs", path)
		}
	}
	if cfg.Type != "vllm_router" {
		return fmt.Errorf("%s.type must be vllm_router", path)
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
