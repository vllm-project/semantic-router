package extproc

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func inkling2MiniConfig(endpoint, controls string) []byte {
	return []byte(fmt.Sprintf(`version: v0.5
providers:
  models:
    - name: routed
      catalog: thinking-machines/inkling-2-mini
      backend_refs:
        - name: primary
          provider: deepinfra
          endpoint: %s/v1/openai
          api_key: deepinfra-fixture-key
recipes:
  - name: default
    decisions:
      - name: dispatch
        priority: 1
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - {model: routed, %s}
`, endpoint, controls))
}

// Check the final Chat request, including image and JSON output controls on
// streams and required tool choice on text requests. Even "none" is an effort.
func TestInkling2MiniDeepInfraDispatch(t *testing.T) {
	const vision = `{
		"model":"routed","messages":[{"role":"user","content":[
			{"type":"text","text":"Describe the image in JSON."},
			{"type":"image_url","image_url":{"url":"https://example.com/image.png"}}
		]}],"response_format":{"type":"json_object"},"stream":true
	}`
	const tools = `{
		"model":"routed","messages":[{"role":"user","content":"Check the forecast."}],
		"tools":[{"type":"function","function":{"name":"forecast","parameters":{"type":"object","properties":{}}}}],
		"tool_choice":"required"
	}`
	for _, test := range []struct {
		name, effort, want, body string
	}{
		{"default", "", "high", vision},
		{"none", "none", "none", tools},
		{"low", "low", "low", vision},
		{"medium", "medium", "medium", tools},
		{"high", "high", "high", vision},
		{"xhigh", "xhigh", "xhigh", tools},
	} {
		t.Run(test.name, func(t *testing.T) {
			fixture, received := newProviderFixture(t)
			controls := "use_reasoning: true"
			if test.effort != "" {
				controls += ", reasoning_effort: " + test.effort
			}
			cfg, err := config.ParseYAMLBytes(inkling2MiniConfig(fixture.URL, controls))
			require.NoError(t, err)
			replayProviderDispatch(t, cfg, fixture, test.body, test.effort)

			observed := <-received
			assert.Equal(t, "/v1/openai/chat/completions", observed.path)
			assert.Equal(t, "Bearer deepinfra-fixture-key", observed.authorization)
			wire := unmarshalReasoningRequest(t, observed.body)
			assert.Equal(t, "thinkingmachines/Inkling-2-Mini", wire["model"])
			assert.Equal(t, map[string]interface{}{"reasoning_effort": test.want}, providerReasoningControls(wire))
			input := unmarshalReasoningRequest(t, []byte(test.body))
			for _, key := range []string{"messages", "response_format", "stream", "tools", "tool_choice"} {
				if value, ok := input[key]; ok {
					assert.Equalf(t, value, wire[key], "forwarded field %s", key)
				}
			}
		})
	}
}

func TestInkling2MiniRejectsUnsupportedReasoning(t *testing.T) {
	for _, test := range []struct {
		controls, wantErr string
	}{
		{"use_reasoning: false", "always-on reasoning family"},
		{"use_reasoning: true, reasoning_mode: adaptive", `reasoning_mode "adaptive" is not supported`},
		{"use_reasoning: true, reasoning_effort: minimal", `reasoning_effort "minimal" is not supported`},
		{"use_reasoning: true, reasoning_effort: max", `reasoning_effort "max" is not supported`},
	} {
		t.Run(test.controls, func(t *testing.T) {
			_, err := config.ParseYAMLBytes(inkling2MiniConfig("http://127.0.0.1:8000", test.controls))
			require.ErrorContains(t, err, test.wantErr)
		})
	}
}
