package extproc

import (
	"testing"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// A Gemini error is a google.rpc.Status in a one-element JSON array. The
// client keeps the provider's message and an error type that matches it.
func TestGeminiErrorBodyKeepsTheProviderMessage(t *testing.T) {
	body := "[{\n  \"error\": {\n    \"code\": 400,\n    \"message\": \"Please pass a valid API key\",\n    \"status\": \"INVALID_ARGUMENT\"\n  }\n}\n]"
	router := &OpenAIRouter{}
	ctx := looperTransportContext(llmprotocol.OpenAIChatV1, false)
	ctx.LooperRequest = false
	_, err := router.handleResponseHeaders(looperTransportHeaders(400, "application/json; charset=UTF-8"), ctx)
	require.NoError(t, err)
	response, err := router.handleResponseBody(&ext_proc.ProcessingRequest_ResponseBody{
		ResponseBody: &ext_proc.HttpBody{Body: []byte(body), EndOfStream: true},
	}, ctx)
	require.NoError(t, err)
	require.JSONEq(t,
		`{"error":{"type":"invalid_request_error","code":"invalid_request","message":"Please pass a valid API key","param":null}}`,
		string(response.GetResponseBody().GetResponse().GetBodyMutation().GetBody()))
}
