package handlers

import (
	"strings"
	"testing"

	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// newerRouterConfig is a config a newer Router wrote: two of its fields, on
// the provider defaults and on a model ref, are unknown to this build.
const newerRouterConfig = `version: v0.5
providers:
  defaults:
    model: private-model
    newer_default_policy: when_client_unset
  models:
    - name: private-model
      backend_refs: [{endpoint: 127.0.0.1:8000, provider: vllm}]
global:
  model_catalog:
    deployments:
      remote-decider:
        provider: systemone
        endpoint: https://decisions.example.test/v1/systemone
        model: synthetic-decider
recipes:
  - name: default
    decisions:
      - name: everything
        priority: 100
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: private-model, newer_step_hint: next}]
`

// knownRouterConfig is newerRouterConfig without its two newer fields.
func knownRouterConfig() string {
	known := strings.ReplaceAll(newerRouterConfig, "    newer_default_policy: when_client_unset\n", "")
	return strings.ReplaceAll(known, ", newer_step_hint: next", "")
}

func assertNamesTheNewerFields(t *testing.T, where string, unknown []string) {
	t.Helper()
	named := strings.Join(unknown, " ")
	if len(unknown) != 2 || !strings.Contains(named, "newer_default_policy") || !strings.Contains(named, "newer_step_hint") {
		t.Errorf("%s names unknown fields %q", where, unknown)
	}
}

// A newer Router's config reads without the fields this build does not know,
// each named; a config this build knows comes back as it was.
func TestReadableRouterConfigLeavesOutTheNewerFields(t *testing.T) {
	if _, err := routerconfig.ParseYAMLBytesWithoutEnvExpansion([]byte(newerRouterConfig)); err == nil {
		t.Fatal("the strict parse reads the newer config, so this test no longer covers unknown fields")
	}
	readable, unknown := readableRouterConfig([]byte(newerRouterConfig))
	assertNamesTheNewerFields(t, "the readable config", unknown)
	if _, err := routerconfig.ParseYAMLBytesWithoutEnvExpansion(readable); err != nil {
		t.Errorf("the readable config does not parse: %v", err)
	}

	known := knownRouterConfig()
	if readable, unknown := readableRouterConfig([]byte(known)); len(unknown) != 0 || string(readable) != known {
		t.Errorf("a known config came back changed, naming %q", unknown)
	}
}
