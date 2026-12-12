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

func basetenProviderDefinition(t *testing.T) modelcatalog.ProviderDefinition {
	t.Helper()
	registry, err := modelcatalog.BuiltIn()
	require.NoError(t, err)
	provider, ok := registry.Provider("baseten")
	require.True(t, ok, "baseten provider is missing")
	return provider
}

// Baseten projects reasoning through the top-level reasoning_effort field. Every
// effort the authored mappings accept must reach the request unchanged, and a
// request without an effort must use the family default the mapping promises.
func TestBasetenReasoningWireContracts(t *testing.T) {
	registry, err := modelcatalog.BuiltIn()
	require.NoError(t, err)
	provider := basetenProviderDefinition(t)

	var tests []catalogReasoningWireCase
	for _, binding := range provider.Models {
		require.NotEmpty(t, binding.ReasoningEfforts, "%s has no reasoning efforts", binding.Catalog)
		card, ok := registry.Model(binding.Catalog)
		require.True(t, ok, "%s does not resolve to a Model Card", binding.Catalog)
		family, ok := registry.ReasoningFamily(card.ReasoningFamily)
		require.True(t, ok, "%s has no reasoning family", card.ReasoningFamily)

		for _, effort := range binding.ReasoningEfforts {
			tests = append(tests, catalogReasoningWireCase{
				name: fmt.Sprintf("%s %s", binding.Catalog, effort), catalog: binding.Catalog,
				provider: "baseten", enabled: true, mode: config.ReasoningModeEnabled, effort: effort,
				wantTransport: modelcatalog.ReasoningTransportTopLevelEffort,
				wantControls:  map[string]interface{}{"reasoning_effort": effort},
			})
		}
		if family.Default != "" {
			tests = append(tests, catalogReasoningWireCase{
				name: fmt.Sprintf("%s default", binding.Catalog), catalog: binding.Catalog,
				provider: "baseten", enabled: true, mode: config.ReasoningModeEnabled,
				wantTransport: modelcatalog.ReasoningTransportTopLevelEffort,
				wantControls:  map[string]interface{}{"reasoning_effort": family.Default},
			})
		}
	}
	runCatalogReasoningWireCases(t, tests)
}

// Exercise every Baseten mapping through routing and the final HTTP hop. The
// encoded request must carry the catalog-native model ID, the provider bearer
// credential, the Chat Completions path and the selected reasoning effort.
func TestBasetenProviderDispatch(t *testing.T) {
	provider := basetenProviderDefinition(t)
	for _, binding := range provider.Models {
		for _, effort := range binding.ReasoningEfforts {
			t.Run(binding.Catalog+"/"+effort, func(t *testing.T) {
				type observation struct {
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
					received <- observation{r.URL.Path, r.Header.Get("Authorization"), body}
					w.WriteHeader(http.StatusOK)
				}))
				t.Cleanup(fixture.Close)

				cfg, err := config.ParseYAMLBytes(basetenConfig(fixture.URL+"/v1", binding.Catalog, effort))
				require.NoError(t, err)
				decision := cfg.GetDecisionByName("baseten_default")
				require.NotNil(t, decision)
				router := &OpenAIRouter{
					Config:             cfg,
					CredentialResolver: authz.NewCredentialResolver(authz.NewStaticConfigProvider(cfg)),
				}
				ctx := routingTestContext(llmprotocol.OpenAIChatV1, nil)
				ctx.VSRSelectedDecision = decision
				input := []byte(`{"model":"routed","messages":[{"role":"user","content":"Hello!"}]}`)
				request, immediate := router.prepareProtocolRequest(input, ctx)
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
				outbound, err := http.NewRequest(http.MethodPost, baseURL+emitted[":path"], bytes.NewReader(common.GetBodyMutation().GetBody()))
				require.NoError(t, err)
				for name, value := range emitted {
					if !strings.HasPrefix(name, ":") {
						outbound.Header.Set(name, value)
					}
				}
				result, err := fixture.Client().Do(outbound)
				require.NoError(t, err)
				t.Cleanup(func() { require.NoError(t, result.Body.Close()) })
				require.Equal(t, http.StatusOK, result.StatusCode)

				observed := <-received
				assert.Equal(t, "/v1/chat/completions", observed.path)
				assert.Equal(t, "Bearer baseten-fixture-key", observed.authorization)
				wire := unmarshalReasoningRequest(t, observed.body)
				assert.Equal(t, binding.ID, wire["model"])
				assert.Equal(t, map[string]interface{}{"reasoning_effort": effort}, providerReasoningControls(wire))
			})
		}
	}
}

func TestBasetenProviderDefaultBaseURL(t *testing.T) {
	cfg, err := config.ParseYAMLBytes([]byte(`
version: v0.5
providers:
  models:
    - name: routed
      catalog: openai/gpt-oss-120b
      backend_refs:
        - name: primary
          provider: baseten
          auth:
            api_key_env: BASETEN_API_KEY
recipes:
  - name: default
`))
	require.NoError(t, err)
	params := cfg.ModelConfig["routed"]
	require.Len(t, params.PreferredEndpoints, 1)
	profile, ok := cfg.ProviderProfiles[params.PreferredEndpoints[0]]
	require.True(t, ok)
	assert.Equal(t, "https://inference.baseten.co/v1", profile.BaseURL)
}

func TestBasetenRejectsUnsupportedReasoning(t *testing.T) {
	for _, test := range []struct {
		name    string
		catalog string
		control string
		wantErr string
	}{
		{
			name: "Nemotron medium effort", catalog: "nvidia/nemotron-3-ultra",
			control: "use_reasoning: true\n            reasoning_effort: medium",
			wantErr: `reasoning_effort "medium" is not supported by provider "baseten"`,
		},
		{
			name: "GLM 5.2 disabled", catalog: "zai/glm-5.2",
			control: "use_reasoning: false",
			wantErr: `cannot project the model's independent disabled switch`,
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			_, err := config.ParseYAMLBytes(basetenControlConfig(test.catalog, test.control))
			require.ErrorContains(t, err, test.wantErr)
		})
	}
}

func basetenControlConfig(catalogID, control string) []byte {
	return []byte(fmt.Sprintf(`version: v0.5
providers:
  models:
    - name: routed
      catalog: %s
      backend_refs:
        - name: primary
          provider: baseten
          endpoint: https://inference.baseten.co/v1
          api_key: baseten-fixture-key
recipes:
  - name: default
    decisions:
      - name: baseten_default
        priority: 1
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: routed
            %s
`, catalogID, control))
}

func basetenConfig(endpoint, catalogID, effort string) []byte {
	return []byte(fmt.Sprintf(`version: v0.5
providers:
  models:
    - name: routed
      catalog: %s
      backend_refs:
        - name: primary
          provider: baseten
          endpoint: %s
          api_key: baseten-fixture-key
recipes:
  - name: default
    decisions:
      - name: baseten_default
        priority: 1
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: routed
            use_reasoning: true
            reasoning_effort: %s
`, catalogID, endpoint, effort))
}
