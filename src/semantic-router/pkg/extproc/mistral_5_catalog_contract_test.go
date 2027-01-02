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

// Mistral 5 always reasons and accepts low, high (default) and max.
var mistral5NativeIDs = map[string]string{
	"mistral/mistral-5-nano":  "mistral-5-0-nano",
	"mistral/mistral-5-flash": "mistral-5-0-flash",
}

func mistral5CatalogConfig(catalogID, control string) []byte {
	return []byte(fmt.Sprintf(`version: v0.5
providers:
  models:
    - name: routed
      catalog: %s
      api_format: %s
      backend_refs: [{name: primary, provider: mistral, api_key: fixture-key}]
recipes:
  - name: default
    decisions:
      - name: route
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: routed, %s}]
`, catalogID, config.APIFormatChatCompletions, control))
}

func TestMistral5CatalogRequest(t *testing.T) {
	for catalogID, nativeID := range mistral5NativeIDs {
		for _, level := range []string{"default", "low", "high", "max"} {
			t.Run(nativeID+"/"+level, func(t *testing.T) {
				control, wantLevel := "use_reasoning: true", level
				if level == "default" {
					wantLevel = "high"
				} else {
					control += ", reasoning_effort: " + level
				}
				cfg, err := config.ParseYAMLBytes(mistral5CatalogConfig(catalogID, control))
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
				require.Equal(t, nativeID, body["model"])
				require.Equal(t, "Bearer fixture-key", headers["Authorization"])
				require.Equal(t, "/v1/chat/completions", headers[":path"])
				require.Equal(t, map[string]any{"reasoning_effort": wantLevel}, providerReasoningControls(body))
			})
		}
	}
}

func TestMistral5CatalogRejectsUnsupportedReasoning(t *testing.T) {
	for catalogID, nativeID := range mistral5NativeIDs {
		t.Run(nativeID+"/disabled", func(t *testing.T) {
			_, err := config.ParseYAMLBytes(mistral5CatalogConfig(catalogID, "use_reasoning: false"))
			require.ErrorContains(t, err, "always-on reasoning family")
		})
		for _, level := range []string{"none", "minimal", "medium", "xhigh"} {
			t.Run(nativeID+"/"+level, func(t *testing.T) {
				_, err := config.ParseYAMLBytes(mistral5CatalogConfig(catalogID, "use_reasoning: true, reasoning_effort: "+level))
				require.ErrorContains(t, err, fmt.Sprintf("reasoning_effort %q is not supported", level))
			})
		}
	}
}
