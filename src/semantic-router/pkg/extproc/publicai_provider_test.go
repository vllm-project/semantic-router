package extproc

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestPublicAIProviderDispatch(t *testing.T) {
	fixture, received := newProviderFixture(t)
	cfg, err := config.ParseYAMLBytes([]byte(fmt.Sprintf(`
version: v0.5
providers:
  models:
    - name: routed
      provider_model_id: swiss-ai/apertus-v1.5-8b
      backend_refs:
        - name: primary
          provider: publicai
          endpoint: %s/v1
          api_key: publicai-fixture-key
recipes:
  - name: default
`, fixture.URL)))
	require.NoError(t, err)
	replayProviderDispatch(t, cfg, fixture,
		`{"model":"routed","messages":[{"role":"user","content":"hello"}]}`, "")

	observed := <-received
	assert.Equal(t, "/v1/chat/completions", observed.path)
	assert.Empty(t, observed.apiKey)
	assert.Equal(t, "Bearer publicai-fixture-key", observed.authorization)
	wire := unmarshalReasoningRequest(t, observed.body)
	assert.Equal(t, "swiss-ai/apertus-v1.5-8b", wire["model"])
	assert.Empty(t, providerReasoningControls(wire))
}

func TestPublicAIProviderDefaultBaseURL(t *testing.T) {
	cfg, err := config.ParseYAMLBytes([]byte(`
version: v0.5
providers:
  models:
    - name: routed
      provider_model_id: swiss-ai/apertus-v1.5-8b
      backend_refs:
        - name: primary
          provider: publicai
          auth:
            api_key_env: PUBLICAI_API_KEY
recipes:
  - name: default
`))
	require.NoError(t, err)
	params := cfg.ModelConfig["routed"]
	require.Len(t, params.PreferredEndpoints, 1)
	profile, ok := cfg.ProviderProfiles[params.PreferredEndpoints[0]]
	require.True(t, ok)
	assert.Equal(t, "https://api.publicai.co/v1", profile.BaseURL)
}
