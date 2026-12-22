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
	cfg, err := ParseRoutingYAMLBytes([]byte(fmt.Sprintf(template, "default_max_tokens: 4096\n              reasoning_budget_tokens: 2048")))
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
	if budget := again.Decisions[0].GetRequestParamsConfig().ReasoningBudgetTokens; budget == nil || *budget != 2048 {
		t.Fatal("canonical export lost reasoning budget")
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
		"reasoning_budget_tokens: -1", "reasoning_budget_tokens: 0", "reasoning_budget_tokens: 1.5",
		"{reasoning_budget_tokens: 10, max_tokens_limit: 10}",
		"{reasoning_budget_tokens: 10, max_tokens_limit: 9}",
		"{reasoning_budget_tokens: 10, blocked_params: [reasoning_budget_tokens]}",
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
