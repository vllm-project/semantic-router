package extproc

import (
	"bytes"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/authz"
	modelcatalog "github.com/vllm-project/semantic-router/src/semantic-router/pkg/catalog"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/utils/entropy"
)

const glm54CatalogID = "zai/glm-5.4"

// Z.ai Chat Completions maps zai/glm-5.4 to glm-5.4 using thinking_object_effort
// with enabled-only thinking.type and top-level reasoning_effort (low, high, max,
// defaulting to max).
func TestGLM54ProviderFixtureAndDeclaredEfforts(t *testing.T) {
	for _, effort := range []string{"", "low", "high", "max"} {
		name, selected := effort, effort
		if effort == "" {
			name, selected = "default", "max"
		}
		t.Run(name, func(t *testing.T) {
			runCatalogReasoningWireCases(t, []catalogReasoningWireCase{{
				name: name, catalog: glm54CatalogID, provider: "zai",
				enabled: true, mode: config.ReasoningModeEnabled, effort: effort,
				wantTransport: modelcatalog.ReasoningTransportThinkingEffort,
				wantControls: map[string]interface{}{
					"thinking":         map[string]interface{}{"type": "enabled"},
					"reasoning_effort": selected,
				},
			}})

			control := "use_reasoning: true"
			if effort != "" {
				control += "\n            reasoning_effort: " + effort
			}
			wire := dispatchGLM54(t, control)
			assert.Equal(t, map[string]interface{}{
				"thinking":         map[string]interface{}{"type": "enabled"},
				"reasoning_effort": selected,
			}, providerReasoningControls(wire))
		})
	}
}

func TestGLM54RejectsUnsupportedReasoningControls(t *testing.T) {
	for _, test := range []struct {
		name    string
		control string
		wantErr string
	}{
		{name: "disabled switch", control: "use_reasoning: false", wantErr: "always-on reasoning family"},
		{
			name:    "disabled mode",
			control: "use_reasoning: true\n            reasoning_mode: " + config.ReasoningModeDisabled,
			wantErr: fmt.Sprintf("reasoning_mode %q", config.ReasoningModeDisabled),
		},
		{
			name:    "adaptive mode",
			control: "use_reasoning: true\n            reasoning_mode: " + config.ReasoningModeAdaptive,
			wantErr: fmt.Sprintf("reasoning_mode %q is not supported", config.ReasoningModeAdaptive),
		},
		{
			name:    "none effort",
			control: "use_reasoning: true\n            reasoning_effort: none",
			wantErr: `reasoning_effort "none" is not supported`,
		},
		{
			name:    "minimal effort",
			control: "use_reasoning: true\n            reasoning_effort: minimal",
			wantErr: `reasoning_effort "minimal" is not supported`,
		},
		{
			name:    "medium effort",
			control: "use_reasoning: true\n            reasoning_effort: medium",
			wantErr: `reasoning_effort "medium" is not supported`,
		},
		{
			name:    "xhigh effort",
			control: "use_reasoning: true\n            reasoning_effort: xhigh",
			wantErr: `reasoning_effort "xhigh" is not supported`,
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			_, err := config.ParseYAMLBytes(glm54Config("http://127.0.0.1:8000/api/paas/v4", test.control))
			require.ErrorContains(t, err, test.wantErr)
		})
	}
}

func dispatchGLM54(t *testing.T, control string) map[string]interface{} {
	t.Helper()
	type observation struct {
		method        string
		path          string
		authorization string
		body          []byte
	}
	received := make(chan observation, 1)
	fixture := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		received <- observation{
			method: r.Method, path: r.URL.Path,
			authorization: r.Header.Get("Authorization"), body: body,
		}
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(fixture.Close)

	endpoint := fixture.URL + "/api/paas/v4"
	cfg, err := config.ParseYAMLBytes(glm54Config(endpoint, control))
	require.NoError(t, err)
	decision := cfg.GetDecisionByName("glm54_default")
	require.NotNil(t, decision)
	router := &OpenAIRouter{
		Config:             cfg,
		CredentialResolver: authz.NewCredentialResolver(authz.NewStaticConfigProvider(cfg)),
	}
	ctx := routingTestContext(llmprotocol.OpenAIChatV1, nil)
	ctx.VSRSelectedDecision = decision
	request, immediate := router.prepareProtocolRequest(
		[]byte(`{"model":"routed","messages":[{"role":"user","content":"hello"}]}`), ctx)
	require.Nil(t, immediate)
	response, err := router.handleEntrypointModelRouting(request, "routed", decision.Name,
		entropy.ReasoningDecision{UseReasoning: true}, "routed", ctx)
	require.NoError(t, err)
	require.Nil(t, response.GetImmediateResponse())
	common := response.GetRequestBody().GetResponse()
	require.NotNil(t, common)
	emitted := headerValuesByName(common.GetHeaderMutation().GetSetHeaders())
	dispatch, err := router.resolveProviderDispatch("routed", decision.Name, true)
	require.NoError(t, err)
	baseURL := providerEndpointScheme(cfg, dispatch.backendName, dispatch.profile) + "://" + dispatch.backendAddress
	require.Equal(t, fixture.URL, baseURL)

	outbound, err := http.NewRequest(
		http.MethodPost, baseURL+emitted[":path"], bytes.NewReader(common.GetBodyMutation().GetBody()),
	)
	require.NoError(t, err)
	for headerName, value := range emitted {
		if !strings.HasPrefix(headerName, ":") {
			outbound.Header.Set(headerName, value)
		}
	}
	result, err := fixture.Client().Do(outbound)
	require.NoError(t, err)
	require.NoError(t, result.Body.Close())
	require.Equal(t, http.StatusOK, result.StatusCode)

	select {
	case observed := <-received:
		assert.Equal(t, http.MethodPost, observed.method)
		assert.Equal(t, "/api/paas/v4/chat/completions", observed.path)
		assert.Equal(t, "Bearer zai-fixture-key", observed.authorization)
		wire := unmarshalReasoningRequest(t, observed.body)
		assert.Equal(t, "glm-5.4", wire["model"])
		return wire
	default:
		t.Fatal("Z.ai backend did not receive the request")
		return nil
	}
}

func glm54Config(endpoint, control string) []byte {
	return []byte(fmt.Sprintf(`version: v0.5
providers:
  models:
    - name: routed
      catalog: %s
      backend_refs:
        - name: primary
          provider: zai
          endpoint: %s
          api_key: zai-fixture-key
recipes:
  - name: default
    decisions:
      - name: glm54_default
        priority: 1
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: routed
            %s
`, glm54CatalogID, endpoint, control))
}
