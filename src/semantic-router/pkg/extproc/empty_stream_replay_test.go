package extproc

import (
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// filteredModels are Chat models whose streamed answers a gateway ends with
// finish_reason content_filter: filtered-model before any content,
// filtered-late-model after some. Unstreamed, both answer in full.
const filteredModels = `    - name: filtered-model
      provider_model_id: filtered-model
      api_format: openai
      backend_refs: [{name: fake-filtered, endpoint: BACKEND, protocol: http, provider: vllm}]
    - name: filtered-late-model
      provider_model_id: filtered-late-model
      api_format: openai
      backend_refs: [{name: fake-filtered-late, endpoint: BACKEND, protocol: http, provider: vllm}]
`

const filteredSignals = `        - {name: filtered, operator: OR, keywords: ["FILTEREDSTREAM"], case_sensitive: true}
        - {name: latefilter, operator: OR, keywords: ["LATEFILTER"], case_sensitive: true}
`

const filteredDecisions = `      - name: filtered
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: filtered}]}
        modelRefs: [{model: filtered-model}]
      - name: latefilter
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: latefilter}]}
        modelRefs: [{model: filtered-late-model}]
`

func withFilteredModels(cfg string) string {
	cfg = strings.Replace(cfg, "entrypoints:\n", strings.ReplaceAll(filteredModels, "BACKEND", servedBackendAddress(cfg))+"entrypoints:\n", 1)
	return strings.Replace(cfg, "    decisions:\n      - name: block\n", filteredSignals+"    decisions:\n"+filteredDecisions+"      - name: block\n", 1)
}

// writeFilteredChatStream streams as the gateway does for a whole model
// family: one event that ends the answer content_filter, then [DONE], each
// flushed on its own. With content, a text delta comes first.
func writeFilteredChatStream(w http.ResponseWriter, model string, content bool) {
	w.Header().Set("Content-Type", "text/event-stream")
	event := func(data string) {
		_, _ = fmt.Fprintf(w, "data: %s\n\n", data)
		w.(http.Flusher).Flush()
	}
	chunk := `{"id":"chat-1","object":"chat.completion.chunk","created":1,"model":%q,"choices":[{"index":0,"delta":%s,"finish_reason":%s}]}`
	if content {
		event(fmt.Sprintf(chunk, model, `{"role":"assistant","content":"partial"}`, "null"))
	}
	event(fmt.Sprintf(chunk, model, `{}`, `"content_filter"`))
	event(fmt.Sprintf(`{"id":"chat-1","object":"chat.completion.chunk","created":1,"model":%q,"choices":[],"usage":{"prompt_tokens":20,"completion_tokens":0,"total_tokens":20}}`, model))
	event("[DONE]")
}

// A streamed answer that ends content_filter before any content reached the
// client is asked of the same model again, unstreamed, and the client, a
// Chat, Messages or Responses one, reads that answer as its stream: nothing
// of the filtered stream reaches it. A Chat client that asked for usage
// reads both calls'.
func TestAStreamFilteredBeforeAnyContentIsAskedAgainUnstreamed(t *testing.T) {
	for _, tc := range []struct{ path, question, finish string }{
		{"/v1/chat/completions", `{"model":"vllm-sr/auto","max_tokens":50,"stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"FILTEREDSTREAM plan the change"}]}`, `"prompt_tokens":2020`},
		{"/v1/messages", streamedQuestion("FILTEREDSTREAM plan the change"), `"stop_reason":"end_turn"`},
		{"/v1/responses", `{"model":"vllm-sr/auto","stream":true,"store":false,"input":"FILTEREDSTREAM plan the change"}`, `"type":"response.completed"`},
	} {
		t.Run(tc.path, func(t *testing.T) {
			h := newServedModelHarness(t, withFilteredModels)
			answer := h.send(t, tc.path, tc.question)
			require.Equal(t, http.StatusOK, answer.status)
			require.Equal(t, []string{"filtered-model", "filtered-model"}, answer.called, "the stream, then the same model unstreamed")
			streamed, unstreamed := answer.bodies[0], answer.bodies[1]
			require.Equal(t, true, streamed["stream"])
			delete(streamed, "stream")
			delete(streamed, "stream_options")
			require.Equal(t, streamed, unstreamed, "the second call is the first without its stream")
			require.Contains(t, string(answer.body), "ok from filtered-model")
			require.Contains(t, string(answer.body), tc.finish)
			require.NotContains(t, string(answer.body), "content_filter", "the filtered stream reached the client")
			require.NotContains(t, string(answer.body), `"status":"incomplete"`, "the filtered stream reached the client")
			require.Equal(t, "filtered-model", answer.record.SelectedModel)
		})
	}
}

// A stream whose content reached the client is never asked again, even when
// it ends content_filter.
func TestAStreamFilteredAfterItsContentIsNotAskedAgain(t *testing.T) {
	h := newServedModelHarness(t, withFilteredModels)
	answer := h.send(t, "/v1/chat/completions", streamedQuestion("LATEFILTER plan the change"))
	require.Equal(t, http.StatusOK, answer.status)
	require.Equal(t, []string{"filtered-late-model"}, answer.called)
	require.Contains(t, string(answer.body), "partial")
	require.Contains(t, string(answer.body), `"finish_reason":"content_filter"`)
}

// The frames a stream sends before the model's first content wait for it:
// they reach the client with that content, or with the stream's end.
func TestAStreamsFramesWaitForItsFirstContent(t *testing.T) {
	ctx := &RequestContext{SemanticStreamState: &semanticResponseStreamState{}}
	hold := &contentHold{}
	part := func(frames string, end bool) []byte {
		return clientStreamBytes(hold.pass(ctx, heldStreamPart([]byte(frames)), nil, end), nil)
	}
	require.Empty(t, part("role ", false))
	require.Empty(t, part("keepalive ", false))
	ctx.SemanticStreamState.sawContent = true
	require.Equal(t, "role keepalive text ", string(part("text ", false)))
	require.Equal(t, "more ", string(part("more ", false)), "a released stream passes each part as it comes")

	ctx.SemanticStreamState.sawContent = false
	hold = &contentHold{}
	require.Empty(t, part("role ", false))
	require.Equal(t, "role finish ", string(part("finish ", true)), "a stream with no content gets its frames at its end")

	hold = &contentHold{}
	require.Empty(t, part("role ", false))
	ctx.StreamingAborted = true
	require.Equal(t, "role error ", string(part("error ", false)), "a failed stream gets its frames at once")
}

// Only a client's stream from a Chat Completions backend, whose candidate
// the Router can ask again, waits for its first content.
func TestOnlyAChatStreamWithACandidateWaitsForContent(t *testing.T) {
	stream := func(edit func(*RequestContext)) bool {
		ctx := &RequestContext{
			IsStreamingResponse: true, TargetFormat: llmprotocol.OpenAIChatV1,
			SemanticRequest: &llmprotocol.Request{Stream: true}, VSRSelectedCandidate: &config.ModelRef{Model: "filtered-model"},
		}
		edit(ctx)
		return holdsBeforeContent(ctx)
	}
	require.True(t, stream(func(*RequestContext) {}))
	require.False(t, stream(func(ctx *RequestContext) { ctx.TargetFormat = llmprotocol.OpenAIResponsesV1 }))
	require.False(t, stream(func(ctx *RequestContext) { ctx.SemanticRequest = &llmprotocol.Request{} }))
	require.False(t, stream(func(ctx *RequestContext) { ctx.VSRSelectedCandidate = nil }))
	require.False(t, stream(func(ctx *RequestContext) { ctx.LooperRequest = true }))
	require.False(t, stream(func(ctx *RequestContext) { ctx.UpstreamResponseGzip = true }))
}
