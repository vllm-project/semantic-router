package protocolcodec

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// gatewayEnvelope wraps a provider's error as AMD's gateway does: its own
// timing, service, deployment, status and message beside the provider's
// error, an object or a JSON string, in response.
func gatewayEnvelope(t *testing.T, provider string, asString bool) []byte {
	t.Helper()
	response := json.RawMessage(provider)
	if asString {
		encoded, err := json.Marshal(provider)
		require.NoError(t, err)
		response = encoded
	}
	body, err := json.Marshal(map[string]any{
		"elapsed": 812, "llmService": "anthropic", "deploymentInfo": map[string]any{"name": "eastus2-01"},
		"statusCode": 400, "response": response, "message": "Request failed with status code 400",
	})
	require.NoError(t, err)
	return body
}

// A provider's error that a gateway wraps in its envelope reaches the client
// as the provider's own, in the client's protocol, from an Anthropic or an
// OpenAI backend; a body that is neither stays unreadable.
func TestAGatewayWrappedProviderErrorReachesTheClient(t *testing.T) {
	const claudeMessage = "messages.20: role 'system' must follow a 'user' message or an 'assistant' message ending in a server tool result"
	anthropic := `{"type":"error","error":{"type":"invalid_request_error","message":"` + claudeMessage + `"},"request_id":"req_011"}`
	openAI := `{"error":{"message":"Invalid value for 'input'.","type":"invalid_request_error","param":"input","code":"invalid_value"}}`
	engine := NewBuiltinEngine()
	for _, test := range []struct {
		backend  llmprotocol.WireFormat
		provider string
		message  string
	}{
		{llmprotocol.AnthropicMessagesV1, anthropic, claudeMessage},
		{llmprotocol.OpenAIChatV1, openAI, "Invalid value for 'input'."},
		{llmprotocol.OpenAIResponsesV1, openAI, "Invalid value for 'input'."},
	} {
		for _, asString := range []bool{false, true} {
			body := gatewayEnvelope(t, test.provider, asString)
			translated, err := engine.TranslateTransportError(test.backend, llmprotocol.OpenAIResponsesV1, body, nil)
			require.NoError(t, err, "%s string=%t", test.backend, asString)
			require.Equal(t, llmprotocol.ErrorInvalidRequest, translated.TransportError.Error.Category)
			require.Equal(t, test.message, translated.TransportError.Error.Message)
			require.Contains(t, string(translated.Body), `"type":"invalid_request_error"`)
			require.NotContains(t, string(translated.Body), "eastus2-01")

			decoded, _, err := engine.DecodeTransportError(test.backend, body)
			require.NoError(t, err)
			require.Equal(t, test.message, decoded.Error.Message)
		}
	}
	for _, body := range []string{
		`{"statusCode":400,"response":"Bad Request","message":"Request failed"}`,
		`{"statusCode":400,"message":"Request failed"}`,
		`{"response":` + anthropic + `}`,
	} {
		_, err := engine.TranslateTransportError(llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIResponsesV1, []byte(body), nil)
		require.Error(t, err, body)
	}
}
