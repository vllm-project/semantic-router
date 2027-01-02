package dsl

import (
	"reflect"
	"testing"

	"gopkg.in/yaml.v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// A decision's plugin merges field by field into the one it inherits, so a
// round trip must bring its configuration back as written. An enabled: false
// that nobody wrote turns the inherited plugin off, and a false, "" or [] that
// goes missing brings the inherited value back.
func TestPluginConfigurationsSurviveRoundTripAsWritten(t *testing.T) {
	for _, plugin := range []struct{ pluginType, configuration string }{
		{"masking", `{signal: contact, entity_types: []}`},
		{"response_guard", `{on_unknown: block, hold_stream: false}`},
		{"response_cache", `{ttl_seconds: 5, request_controls: {enabled: false}}`},
		{"context", `{budget: {max_tokens: 1000}, compress: {recovery: {enabled: false}}}`},
		{"prompt_cache", `{ttl: 1h}`},
		{"fast_response", `{block: false}`},
		{"system_prompt", `{system_prompt: "", mode: replace}`},
		{"request_params", `{blocked_params: [], max_n: 2}`},
		{"header_mutation", `{add: [], delete: [x-internal]}`},
		{"router_replay", `{capture_request_body: false, max_body_bytes: 0}`},
		{"tools", `{enabled: false, policy: {allow_tools: []}}`},
		{"context", `{}`},
		// The Router loads these and ignores the note, so a deploy must take them.
		{"fast_response", `{message: Closed, note: until Monday}`},
		{"system_prompt", `{system_prompt: Be brief, note: until Monday}`},
		{"header_mutation", `{delete: [x-internal], note: until Monday}`},
	} {
		t.Run(plugin.pluginType, func(t *testing.T) {
			written := &config.StructuredPayload{}
			if err := yaml.Unmarshal([]byte(plugin.configuration), written); err != nil {
				t.Fatal(err)
			}
			source := mustDecompileRoutingPluginConfigTest(t, &config.RouterConfig{IntelligentRouting: config.IntelligentRouting{
				Decisions: []config.Decision{{
					Name:      "overrides",
					ModelRefs: []config.ModelRef{{Model: "model-a"}},
					Plugins:   []config.DecisionPlugin{{Type: plugin.pluginType, Configuration: written}},
				}},
			}})
			compiled := mustCompileRoutingPluginConfigTest(t, source)
			got := pluginConfigMapForTest(t, findDecisionPluginForTest(t, compiled.Decisions[0], plugin.pluginType))
			want := pluginConfigMapForTest(t, config.DecisionPlugin{Type: plugin.pluginType, Configuration: written})
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("configuration = %v, want %v as written; DSL:\n%s", got, want, source)
			}
		})
	}
}
