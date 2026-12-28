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
// filtered-late-model after some, and filtered-thinking-model after only its
// reasoning. Unstreamed, all three answer in full.
const filteredModels = `    - name: filtered-model
      provider_model_id: filtered-model
      api_format: openai
      backend_refs: [{name: fake-filtered, endpoint: BACKEND, protocol: http, provider: vllm}]
    - name: filtered-late-model
      provider_model_id: filtered-late-model
      api_format: openai
      backend_refs: [{name: fake-filtered-late, endpoint: BACKEND, protocol: http, provider: vllm}]
    - name: filtered-thinking-model
      provider_model_id: filtered-thinking-model
      api_format: openai
      backend_refs: [{name: fake-filtered-thinking, endpoint: BACKEND, protocol: http, provider: vllm}]
`

const filteredSignals = `        - {name: filtered, operator: OR, keywords: ["FILTEREDSTREAM"], case_sensitive: true}
        - {name: latefilter, operator: OR, keywords: ["LATEFILTER"], case_sensitive: true}
        - {name: thinkfilter, operator: OR, keywords: ["THINKFILTER"], case_sensitive: true}
`

const filteredDecisions = `      - name: filtered
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: filtered}]}
        modelRefs: [{model: filtered-model}]
      - name: latefilter
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: latefilter}]}
        modelRefs: [{model: filtered-late-model}]
      - name: thinkfilter
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: thinkfilter}]}
        modelRefs: [{model: filtered-thinking-model}]
`

// filteredOpenings are the deltas each filtered model streams before the
// event that ends it content_filter.
var filteredOpenings = map[string][]string{
	"filtered-late-model": {`{"role":"assistant","content":"partial"}`},
	"filtered-thinking-model": {
		`{"role":"assistant","reasoning_content":"Weighing the plan. "}`,
		`{"reasoning_content":"Its second step needs care."}`,
	},
}

func withFilteredModels(cfg string) string {
	cfg = strings.Replace(cfg, "entrypoints:\n", strings.ReplaceAll(filteredModels, "BACKEND", servedBackendAddress(cfg))+"entrypoints:\n", 1)
	return strings.Replace(cfg, "    decisions:\n      - name: block\n", filteredSignals+"    decisions:\n"+filteredDecisions+"      - name: block\n", 1)
}

// writeFilteredChatStream streams as the gateway does for a whole model
// family: the opening deltas, one event that ends the answer content_filter,
// then [DONE], each flushed on its own.
func writeFilteredChatStream(w http.ResponseWriter, model string, opening []string) {
	w.Header().Set("Content-Type", "text/event-stream")
	event := func(data string) {
		_, _ = fmt.Fprintf(w, "data: %s\n\n", data)
		w.(http.Flusher).Flush()
	}
	chunk := `{"id":"chat-1","object":"chat.completion.chunk","created":1,"model":%q,"choices":[{"index":0,"delta":%s,"finish_reason":%s}]}`
	for _, delta := range opening {
		event(fmt.Sprintf(chunk, model, delta, "null"))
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
			compared := promptCountRatios(t, "filtered-model").GetSampleCount()
			answer := h.send(t, tc.path, tc.question)
			require.Equal(t, http.StatusOK, answer.status)
			require.Equal(t, compared, promptCountRatios(t, "filtered-model").GetSampleCount(), "a prompt compared with the usage of both calls")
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

// A stream that ends content_filter after only its reasoning has no answer:
// it is asked again as an empty one is, and the client, whatever its API,
// reads the second call's answer and none of the reasoning held.
func TestAStreamFilteredAfterOnlyItsReasoningIsAskedAgain(t *testing.T) {
	for _, tc := range []struct{ path, question string }{
		{"/v1/chat/completions", streamedQuestion("THINKFILTER plan the change")},
		{"/v1/messages", streamedQuestion("THINKFILTER plan the change")},
		{"/v1/responses", `{"model":"vllm-sr/auto","stream":true,"store":false,"input":"THINKFILTER plan the change"}`},
	} {
		t.Run(tc.path, func(t *testing.T) {
			h := newServedModelHarness(t, withFilteredModels)
			answer := h.send(t, tc.path, tc.question)
			require.Equal(t, http.StatusOK, answer.status)
			require.Equal(t, []string{"filtered-thinking-model", "filtered-thinking-model"}, answer.called, "the stream, then the same model unstreamed")
			require.Contains(t, string(answer.body), "ok from filtered-thinking-model")
			require.NotContains(t, string(answer.body), "Weighing the plan", "the filtered stream's reasoning reached the client")
			require.NotContains(t, string(answer.body), "content_filter", "the filtered stream reached the client")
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

// The frames a stream sends before the model's first answer, its reasoning
// included, wait for it: they reach the client with that answer, or with the
// stream's end.
func TestAStreamsFramesWaitForItsFirstAnswer(t *testing.T) {
	ctx := &RequestContext{SemanticStreamState: &semanticResponseStreamState{}}
	hold := &contentHold{}
	part := func(frames string, end bool) []byte {
		return clientStreamBytes(hold.pass(ctx, heldStreamPart([]byte(frames)), nil, end), nil)
	}
	require.Empty(t, part("role ", false))
	require.Empty(t, part("keepalive ", false))
	ctx.SemanticStreamState.sawContent = true
	require.Empty(t, part("reasoning ", false), "reasoning is no answer")
	ctx.SemanticStreamState.sawAnswer = true
	require.Equal(t, "role keepalive reasoning text ", string(part("text ", false)))
	require.Equal(t, "more ", string(part("more ", false)), "a released stream passes each part as it comes")

	ctx.SemanticStreamState.sawContent, ctx.SemanticStreamState.sawAnswer = false, false
	hold = &contentHold{}
	require.Empty(t, part("role ", false))
	require.Equal(t, "role finish ", string(part("finish ", true)), "a stream with no content gets its frames at its end")

	hold = &contentHold{}
	require.Empty(t, part("role ", false))
	ctx.StreamingAborted = true
	require.Equal(t, "role error ", string(part("error ", false)), "a failed stream gets its frames at once")
}

// A held stream sends its client an SSE comment each time it has been quiet
// for holdKeepaliveInterval, while its model reasons. The comments are not
// held: the answer releases only the stream's own frames. A client whose
// stream is not SSE gets none.
func TestAHeldStreamKeepsItsClient(t *testing.T) {
	ctx := &RequestContext{SourceFormat: llmprotocol.AnthropicMessagesV1, SemanticStreamState: &semanticResponseStreamState{sawContent: true}}
	hold := &contentHold{}
	part := func(frames string) string {
		return string(clientStreamBytes(hold.pass(ctx, heldStreamPart([]byte(frames)), nil, false), nil))
	}
	require.Empty(t, part("start "))
	require.Empty(t, part("thinking "))
	hold.quiet = hold.quiet.Add(-holdKeepaliveInterval)
	require.Equal(t, ": keep-alive\n\n", part("thinking "))
	require.Empty(t, part("thinking "), "the comment starts a new quiet interval")
	ctx.SemanticStreamState.sawAnswer = true
	require.Equal(t, "start thinking thinking thinking text ", part("text "))

	ctx = &RequestContext{SemanticStreamState: &semanticResponseStreamState{sawContent: true}}
	hold = &contentHold{}
	require.Empty(t, part("start "))
	hold.quiet = hold.quiet.Add(-holdKeepaliveInterval)
	require.Empty(t, part("thinking "), "an unknown client format may not be SSE")
}

// Text, a refusal, a tool call or an image answers; reasoning, however long,
// does not.
func TestReasoningIsContentButNoAnswer(t *testing.T) {
	for name, tc := range map[string]struct {
		event   llmprotocol.Event
		content bool
		answer  bool
	}{
		"reasoning delta": {llmprotocol.Event{Type: llmprotocol.EventReasoningDelta, Delta: "Weighing the plan."}, true, false},
		"reasoning block": {llmprotocol.Event{Type: llmprotocol.EventOutputItemStarted, Content: &llmprotocol.Content{Kind: llmprotocol.ContentReasoning, Text: "Weighing"}}, true, false},
		"text delta":      {llmprotocol.Event{Type: llmprotocol.EventOutputTextDelta, Delta: "The plan"}, true, true},
		"refusal block":   {llmprotocol.Event{Type: llmprotocol.EventOutputItemStarted, Content: &llmprotocol.Content{Kind: llmprotocol.ContentRefusal, Text: "No."}}, true, true},
		"tool call":       {llmprotocol.Event{Type: llmprotocol.EventToolCallDelta, ToolCall: &llmprotocol.ToolCall{ID: "call_1", Name: "read"}}, true, true},
		"empty reasoning": {llmprotocol.Event{Type: llmprotocol.EventOutputItemStarted, Content: &llmprotocol.Content{Kind: llmprotocol.ContentReasoning}}, false, false},
	} {
		t.Run(name, func(t *testing.T) {
			require.Equal(t, tc.content, streamEventCarriesContent(tc.event))
			require.Equal(t, tc.answer, streamEventCarriesAnswer(tc.event))
		})
	}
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
