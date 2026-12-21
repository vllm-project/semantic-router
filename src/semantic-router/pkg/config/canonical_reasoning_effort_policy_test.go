package config

import (
	"fmt"
	"strings"
	"testing"

	"gopkg.in/yaml.v2"

	modelcatalog "github.com/vllm-project/semantic-router/src/semantic-router/pkg/catalog"
)

func reasoningEffortGatewayYAML(defaults, transport, entrypointPolicy string) []byte {
	return []byte(fmt.Sprintf(`
version: v0.5
providers:
  defaults:
    model: gateway-model
%s  models:
    - name: gateway-model
      reasoning:
        family: gpt-6-astra
      backend_refs:
        - name: gateway
          endpoint: https://gateway.example.com/v1
          provider: openai-compatible
%s    - name: model-server
      reasoning:
        family: gpt-6-astra
      backend_refs:
        - name: local
          endpoint: 127.0.0.1:8000
          provider: openai-compatible
entrypoints:
  - model_names: [own-effort]
    recipe: default
%srecipes:
  - name: default
`, defaults, transport, entrypointPolicy))
}

func gatewayProfile(t *testing.T, cfg *RouterConfig, model string) ProviderProfile {
	t.Helper()
	_, endpoint, found, err := cfg.ResolvePrimaryBackendForModel(model)
	if err != nil || !found {
		t.Fatalf("ResolvePrimaryBackendForModel(%q) = %v, %t", model, err, found)
	}
	return cfg.ProviderProfiles[endpoint]
}

func ownEffortEntrypoint(t *testing.T, cfg *RouterConfig) *EntrypointMapping {
	t.Helper()
	entrypoint, ok := cfg.ResolveEntrypoint(ChatAPI, "own-effort")
	if !ok {
		t.Fatalf("entrypoint own-effort not found in %+v", cfg.Entrypoints)
	}
	return &entrypoint
}

// Both reasoning_effort_policy settings and a backend's reasoning_transport
// reach the runtime config and survive an export, an entrypoint's policy
// replaces the providers.defaults one, and a backend that names no transport
// keeps its provider's and exports none.
func TestReasoningEffortPolicyAndTransportRoundTrip(t *testing.T) {
	cfg, err := ParseYAMLBytes(reasoningEffortGatewayYAML("    reasoning_effort_policy: when_client_unset\n",
		"          reasoning_transport: top_level_effort\n", "    reasoning_effort_policy: always\n"))
	if err != nil {
		t.Fatalf("ParseYAMLBytes() error = %v", err)
	}
	checkPolicies := func(cfg *RouterConfig, when string) {
		t.Helper()
		if got := cfg.ReasoningEffortPolicyFor(nil); got != ReasoningEffortWhenClientUnset {
			t.Fatalf("%s: providers.defaults reasoning_effort_policy = %q", when, got)
		}
		if got := cfg.ReasoningEffortPolicyFor(ownEffortEntrypoint(t, cfg)); got != ReasoningEffortAlways {
			t.Fatalf("%s: entrypoint reasoning_effort_policy = %q", when, got)
		}
	}
	checkPolicies(cfg, "parsed")
	if profile := gatewayProfile(t, cfg, "gateway-model"); profile.ReasoningTransport != modelcatalog.ReasoningTransportTopLevelEffort {
		t.Fatalf("gateway transport = %q", profile.ReasoningTransport)
	}
	server := gatewayProfile(t, cfg, "model-server")
	if transport, resolveErr := server.ResolveReasoningTransport(); resolveErr != nil || transport != modelcatalog.ReasoningTransportChatTemplate {
		t.Fatalf("model server transport = %q, %v", transport, resolveErr)
	}
	encoded, err := yaml.Marshal(CanonicalConfigFromRouterConfig(cfg))
	if err != nil {
		t.Fatalf("yaml.Marshal() error = %v", err)
	}
	if strings.Count(string(encoded), "reasoning_transport:") != 1 {
		t.Fatalf("the export names a transport other than the authored one:\n%s", encoded)
	}
	replayed, err := ParseYAMLBytes(encoded)
	if err != nil {
		t.Fatalf("reparse exported config: %v\n%s", err, encoded)
	}
	checkPolicies(replayed, "exported")
	if gatewayProfile(t, replayed, "gateway-model").ReasoningTransport != modelcatalog.ReasoningTransportTopLevelEffort {
		t.Fatalf("the export lost the transport:\n%s", encoded)
	}
}

// Without either setting a request's entrypoint follows the default, always.
func TestReasoningEffortPolicyDefaultsToAlways(t *testing.T) {
	cfg, err := ParseYAMLBytes(reasoningEffortGatewayYAML("", "", ""))
	if err != nil {
		t.Fatalf("ParseYAMLBytes() error = %v", err)
	}
	if got := cfg.ReasoningEffortPolicyFor(ownEffortEntrypoint(t, cfg)); got != "" {
		t.Fatalf("unset reasoning_effort_policy = %q, want empty for always", got)
	}
}

func TestReasoningEffortPolicyAndTransportAreValidated(t *testing.T) {
	for name, tc := range map[string]struct {
		defaults, transport, entrypoint, want string
	}{
		"policy":            {"    reasoning_effort_policy: sometimes\n", "", "", "providers.defaults.reasoning_effort_policy must be always, when_client_unset or never"},
		"entrypoint policy": {"", "", "    reasoning_effort_policy: sometimes\n", "entrypoints[0].reasoning_effort_policy must be always, when_client_unset or never"},
		"transport":         {"", "          reasoning_transport: carrier_pigeon\n", "", `backend_refs[0]: provider profile reasoning_transport "carrier_pigeon" is unsupported`},
	} {
		if _, err := ParseYAMLBytes(reasoningEffortGatewayYAML(tc.defaults, tc.transport, tc.entrypoint)); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: ParseYAMLBytes() error = %v, want %q", name, err, tc.want)
		}
	}
}
