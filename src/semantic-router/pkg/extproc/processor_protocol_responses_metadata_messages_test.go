package extproc

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// dispatchMetadataRequest runs a request with metadata through ingress and
// model input preparation, then encodes it for the target backend.
func dispatchMetadataRequest(t *testing.T, source, target llmprotocol.WireFormat, body string) (*RequestContext, []byte, error) {
	t.Helper()
	ctx := &RequestContext{
		SourceFormat: source, TargetFormat: target,
		RequestModel: "public-model", RequestID: "responses-metadata", TraceContext: t.Context(),
	}
	r := &OpenAIRouter{}
	request, immediate := r.prepareProtocolRequest([]byte(body), ctx)
	require.Nil(t, immediate)
	require.NotNil(t, request)
	_, err := r.prepareModelInput(request, ctx)
	require.NoError(t, err)
	encoded, err := r.encodeDispatchRequest(ctx)
	return ctx, encoded, err
}

func droppedMetadataDiagnostics(ctx *RequestContext) int {
	count := 0
	for _, diagnostic := range ctx.ProtocolDiagnostics {
		if diagnostic.Field == "metadata" && diagnostic.Action == llmprotocol.DiagnosticDropped {
			count++
		}
	}
	return count
}

// A Responses request's metadata is Router-owned: a Messages backend receives
// the request without it, reported once as dropped, and the response object
// still repeats it. Chat and Responses backends keep receiving it.
func TestResponsesMetadataReachesMessagesBackendAsDropped(t *testing.T) {
	const body = `{"model":"public-model","input":"hello","max_output_tokens":64,"metadata":{"conversation":"c-1"}}`

	ctx, encoded, err := dispatchMetadataRequest(t, llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1, body)
	require.NoError(t, err)
	require.NotContains(t, string(encoded), "metadata")
	require.NotContains(t, string(encoded), "c-1")
	require.Equal(t, 1, droppedMetadataDiagnostics(ctx), "diagnostics: %+v", ctx.ProtocolDiagnostics)
	require.NotNil(t, ctx.ResponseObjectState)
	require.Equal(t, map[string]string{"conversation": "c-1"}, ctx.ResponseObjectState.Metadata)

	for _, target := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1} {
		ctx, encoded, err := dispatchMetadataRequest(t, llmprotocol.OpenAIResponsesV1, target, body)
		require.NoError(t, err, target)
		require.Contains(t, string(encoded), `"metadata":{"conversation":"c-1"}`, target)
		require.Zero(t, droppedMetadataDiagnostics(ctx), target)
	}
}

// A Chat Completions request has no Router-owned response object, so a
// Messages backend still refuses its metadata.
func TestChatMetadataToMessagesBackendStaysRefused(t *testing.T) {
	_, _, err := dispatchMetadataRequest(t, llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1,
		`{"model":"public-model","messages":[{"role":"user","content":"hello"}],"metadata":{"conversation":"c-1"}}`)
	require.Error(t, err)
	require.True(t, strings.Contains(err.Error(), "request_metadata"), err.Error())
}
