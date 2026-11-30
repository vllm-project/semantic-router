package extproc

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/authz"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/utils/entropy"
)

func mistralLarge4CatalogConfig(control string) []byte {
	return []byte(fmt.Sprintf(`version: v0.5
providers:
  models:
    - name: routed
      catalog: mistral/mistral-large-4
      api_format: %s
      backend_refs: [{name: primary, provider: mistral, api_key: fixture-key}]
recipes:
  - name: default
    decisions:
      - name: route
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: routed, %s}]
`, config.APIFormatChatCompletions, control))
}

func TestMistralLarge4CatalogRequest(t *testing.T) {
	for _, level := range []string{"default", "low", "medium", "high"} {
		t.Run(level, func(t *testing.T) {
			control := "use_reasoning: true"
			wantLevel := level
			if level == "default" {
				wantLevel = "high"
			} else {
				control += ", reasoning_effort: " + level
			}
			cfg, err := config.ParseYAMLBytes(mistralLarge4CatalogConfig(control))
			require.NoError(t, err)
			decision := cfg.GetDecisionByName("route")
			require.NotNil(t, decision)
			router := &OpenAIRouter{
				Config:             cfg,
				CredentialResolver: authz.NewCredentialResolver(authz.NewStaticConfigProvider(cfg)),
			}
			ctx := routingTestContext(llmprotocol.OpenAIChatV1, nil)
			ctx.VSRSelectedDecision = decision
			request, immediate := router.prepareProtocolRequest([]byte(`{"model":"routed","messages":[{"role":"user","content":"Hello"}]}`), ctx)
			require.Nil(t, immediate)
			response, err := router.handleEntrypointModelRouting(request, "routed", decision.Name,
				entropy.ReasoningDecision{UseReasoning: true}, "routed", ctx)
			require.NoError(t, err)
			require.Nil(t, response.GetImmediateResponse())
			outbound := response.GetRequestBody().GetResponse()
			require.NotNil(t, outbound)
			headers := headerValuesByName(outbound.GetHeaderMutation().GetSetHeaders())
			body := unmarshalReasoningRequest(t, outbound.GetBodyMutation().GetBody())
			require.Equal(t, "mistral-large-4-0", body["model"])
			require.Equal(t, "Bearer fixture-key", headers["Authorization"])
			require.Equal(t, "/v1/chat/completions", headers[":path"])
			require.Equal(t, map[string]any{"reasoning_effort": wantLevel}, providerReasoningControls(body))
		})
	}
}

func TestMistralLarge4CatalogRejectsUnsupportedReasoning(t *testing.T) {
	for _, tc := range []struct{ control, wantErr string }{
		{"use_reasoning: false", "always-on reasoning family"},
		{"use_reasoning: true, reasoning_effort: none", `reasoning_effort "none" is not supported`},
		{"use_reasoning: true, reasoning_effort: minimal", `reasoning_effort "minimal" is not supported`},
		{"use_reasoning: true, reasoning_effort: xhigh", `reasoning_effort "xhigh" is not supported`},
		{"use_reasoning: true, reasoning_effort: max", `reasoning_effort "max" is not supported`},
	} {
		t.Run(tc.control, func(t *testing.T) {
			_, err := config.ParseYAMLBytes(mistralLarge4CatalogConfig(tc.control))
			require.ErrorContains(t, err, tc.wantErr)
		})
	}
}
