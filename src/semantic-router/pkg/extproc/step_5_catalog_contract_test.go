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

const step5CatalogID = "stepfun/step-5"

func TestStep5CatalogRequest(t *testing.T) {
	for _, effort := range []string{"", "low", "medium", "high", "xhigh", "max"} {
		name := effort
		if name == "" {
			name = "default"
		}
		t.Run(name, func(t *testing.T) {
			control := "use_reasoning: true"
			wantEffort := effort
			if effort == "" {
				wantEffort = "medium"
			} else {
				control += ", reasoning_effort: " + effort
			}

			cfg, err := config.ParseYAMLBytes(step5CatalogConfig(control))
			require.NoError(t, err)
			decision := cfg.GetDecisionByName("step5_default")
			require.NotNil(t, decision)
			router := &OpenAIRouter{
				Config:             cfg,
				CredentialResolver: authz.NewCredentialResolver(authz.NewStaticConfigProvider(cfg)),
			}
			ctx := routingTestContext(llmprotocol.OpenAIChatV1, nil)
			ctx.VSRSelectedDecision = decision
			request, immediate := router.prepareProtocolRequest(
				[]byte(`{"model":"routed","messages":[{"role":"user","content":"Hello"}]}`), ctx,
			)
			require.Nil(t, immediate)
			response, err := router.handleEntrypointModelRouting(
				request, "routed", decision.Name,
				entropy.ReasoningDecision{UseReasoning: true}, "routed", ctx,
			)
			require.NoError(t, err)
			require.Nil(t, response.GetImmediateResponse())

			outbound := response.GetRequestBody().GetResponse()
			require.NotNil(t, outbound)
			headers := headerValuesByName(outbound.GetHeaderMutation().GetSetHeaders())
			body := unmarshalReasoningRequest(t, outbound.GetBodyMutation().GetBody())
			require.Equal(t, "step-5", body["model"])
			require.Equal(t, "Bearer stepfun-fixture-key", headers["Authorization"])
			require.Equal(t, "/v1/chat/completions", headers[":path"])
			require.Equal(t, map[string]any{"reasoning_effort": wantEffort}, providerReasoningControls(body))
		})
	}
}

func TestStep5CatalogRejectsUnsupportedReasoning(t *testing.T) {
	for _, test := range []struct {
		name    string
		control string
		wantErr string
	}{
		{"disabled", "use_reasoning: false", "always-on reasoning family"},
		{"none effort", "use_reasoning: true, reasoning_effort: none", `reasoning_effort "none" is not supported`},
		{"minimal effort", "use_reasoning: true, reasoning_effort: minimal", `reasoning_effort "minimal" is not supported`},
		{"adaptive mode", "use_reasoning: true, reasoning_mode: adaptive", `reasoning_mode "adaptive" is not supported`},
		{"disabled mode", "use_reasoning: true, reasoning_mode: disabled", `reasoning_mode "disabled" is not supported`},
	} {
		t.Run(test.name, func(t *testing.T) {
			_, err := config.ParseYAMLBytes(step5CatalogConfig(test.control))
			require.ErrorContains(t, err, test.wantErr)
		})
	}
}

func step5CatalogConfig(control string) []byte {
	return []byte(fmt.Sprintf(`version: v0.5
providers:
  models:
    - name: routed
      catalog: %s
      backend_refs:
        - name: primary
          provider: stepfun
          api_key: stepfun-fixture-key
recipes:
  - name: default
    decisions:
      - name: step5_default
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: routed, %s}]
`, step5CatalogID, control))
}
