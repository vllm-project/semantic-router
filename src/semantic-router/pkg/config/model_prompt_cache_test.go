package config

import (
	"fmt"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

// promptCacheDoc is a one-model configuration whose model is reached over
// apiFormat and holds the given prompt_cache lines.
const promptCacheDoc = `
version: v0.5
providers:
  models:
    - name: claude
      provider_model_id: claude-sonnet
      api_format: %s
      %s
      backend_refs:
        - name: claude-backend
          endpoint: 127.0.0.1:18001
          protocol: http
          provider: vllm
recipes:
  - name: default
`

func TestModelPromptCacheSurvivesTheExport(t *testing.T) {
	for block, want := range map[string]ModelPromptCache{
		"":                                {},
		"prompt_cache: {automatic: true}": {Automatic: true},
		"prompt_cache: {automatic: true, ttl: 1h}": {Automatic: true, TTL: "1h"},
	} {
		parsed, err := ParseYAMLBytes([]byte(fmt.Sprintf(promptCacheDoc, "messages", block)))
		if err != nil {
			t.Fatalf("%q: ParseYAMLBytes: %v", block, err)
		}
		exported, err := yaml.Marshal(CanonicalConfigFromRouterConfig(parsed))
		if err != nil {
			t.Fatal(err)
		}
		if want == (ModelPromptCache{}) && strings.Contains(string(exported), "prompt_cache") {
			t.Fatalf("%q: the export wrote an unset prompt_cache:\n%s", block, exported)
		}
		reparsed, err := ParseYAMLBytes(exported)
		if err != nil {
			t.Fatalf("%q: re-import: %v", block, err)
		}
		for stage, cfg := range map[string]*RouterConfig{"parsed": parsed, "exported": reparsed} {
			if got := cfg.ModelConfig["claude"].PromptCache; got != want {
				t.Errorf("%q %s: prompt_cache = %+v, want %+v", block, stage, got, want)
			}
		}
	}
}

func TestModelPromptCacheTTLDefaultsToFiveMinutes(t *testing.T) {
	if got := (ModelPromptCache{Automatic: true}).EffectiveTTL(); got != "5m" {
		t.Fatalf("default ttl = %q, want 5m", got)
	}
	if got := (ModelPromptCache{Automatic: true, TTL: "1h"}).EffectiveTTL(); got != "1h" {
		t.Fatalf("ttl = %q, want 1h", got)
	}
}

func TestModelPromptCacheRejectsAnotherTTL(t *testing.T) {
	for _, ttl := range []string{"10m", "24h", "5"} {
		_, err := ParseYAMLBytes([]byte(fmt.Sprintf(promptCacheDoc, "messages", "prompt_cache: {automatic: true, ttl: "+ttl+"}")))
		if err == nil || !strings.Contains(err.Error(), "prompt_cache.ttl must be 5m or 1h") {
			t.Fatalf("ttl %s: error = %v", ttl, err)
		}
	}
}

// Breakpoints go only into Messages requests, so the switch on a model
// reached over another API says so when the configuration loads.
func TestAutomaticPromptCacheOffMessagesWarns(t *testing.T) {
	for _, check := range []struct {
		apiFormat, block string
		warns            bool
	}{
		{"messages", "prompt_cache: {automatic: true}", false},
		{"anthropic", "prompt_cache: {automatic: true}", false},
		{"openai", "prompt_cache: {automatic: true}", true},
		{"responses", "prompt_cache: {automatic: true}", true},
		{"openai", "prompt_cache: {ttl: 1h}", false},
	} {
		cfg, err := ParseYAMLBytes([]byte(fmt.Sprintf(promptCacheDoc, check.apiFormat, check.block)))
		if err != nil {
			t.Fatalf("%s %q: ParseYAMLBytes: %v", check.apiFormat, check.block, err)
		}
		if got := warningCodes(cfg)[CodePromptCacheNotMessages] > 0; got != check.warns {
			t.Errorf("%s %q: %s warning = %v, want %v: %+v", check.apiFormat, check.block,
				CodePromptCacheNotMessages, got, check.warns, Warnings(cfg))
		}
	}
}
