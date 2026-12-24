package extproc

import (
	"bytes"
	"encoding/json"
	"os"
	"testing"
	"time"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// One model per backend kind: Ollama serving its own model, OpenRouter
// choosing the model and provider that answer, and a gateway that says
// nothing about who is behind it, and an Ollama model with two backends.
const replayUpstreamConfig = `
version: v0.5
providers:
  models:
    - name: local-qwen
      provider_model_id: qwen3:8b
      api_format: openai
      backend_refs:
        - name: ollama
          provider: ollama
          endpoint: http://127.0.0.1:11434/v1
    - name: routed-nano
      provider_model_id: openrouter/auto
      api_format: openai
      backend_refs:
        - name: openrouter
          provider: openrouter
          endpoint: https://openrouter.ai/api/v1
    - name: gpt-via-relay
      provider_model_id: example-gpt
      api_format: openai
      backend_refs:
        - name: relay
          provider: openai-compatible
          endpoint: https://relay.example.com/v1
    - name: pooled-qwen
      provider_model_id: qwen3:8b
      api_format: openai
      backend_refs:
        - name: ollama-a
          provider: ollama
          endpoint: http://127.0.0.1:11434/v1
        - name: ollama-b
          provider: ollama
          endpoint: http://127.0.0.2:11434/v1
recipes:
  - name: default
`

// ollamaReply is Ollama's Chat answer, which names its model and no provider.
const ollamaReply = `{"id":"chatcmpl-1","object":"chat.completion","created":100,"model":"qwen3:8b","system_fingerprint":"fp_ollama",
	"choices":[{"index":0,"message":{"role":"assistant","content":"Hello from Ollama."},"finish_reason":"stop"}],
	"usage":{"prompt_tokens":9,"completion_tokens":4,"total_tokens":13}}`

// replayUpstreamCall dispatches a Chat request the client sent for auto, which
// routing sent to model, with a Replay record for it.
func replayUpstreamCall(t *testing.T, model string, stream bool) (*OpenAIRouter, *RequestContext, *routerreplay.Recorder) {
	t.Helper()
	cfg, err := config.ParseYAMLBytes([]byte(replayUpstreamConfig))
	require.NoError(t, err)
	router := &OpenAIRouter{Config: cfg, CredentialResolver: newTestCredentialResolver(cfg)}
	recorder := routerreplay.NewRecorder(store.NewMemoryStore(10, 0))
	t.Cleanup(func() { _ = recorder.Close() })
	request := testNeutralRequest(model, "hello")
	request.Stream = stream
	ctx := routingTestContext(llmprotocol.OpenAIChatV1, request)
	ctx.ExpectStreamingResponse = stream
	_, err = router.prepareProviderDispatch(request, model, "", false, ctx)
	require.NoError(t, err)
	ctx.RouterReplayID, err = recorder.AddRecord(routerreplay.RoutingRecord{OriginalModel: "auto", SelectedModel: model})
	require.NoError(t, err)
	ctx.RouterReplayRecorder = recorder
	ctx.UpstreamStatusCode = 200
	return router, ctx, recorder
}

// replayUpstreamOf is the record's upstream block as JSON, which shows what
// the record says was not reported.
func replayUpstreamOf(t *testing.T, recorder *routerreplay.Recorder, ctx *RequestContext) (routerreplay.RoutingRecord, string) {
	t.Helper()
	record, ok := recorder.GetRecord(ctx.RouterReplayID)
	require.True(t, ok)
	require.NotNil(t, record.RouteDiagnostics)
	require.NotNil(t, record.RouteDiagnostics.Upstream, "the record names no upstream")
	encoded, err := json.Marshal(record.RouteDiagnostics.Upstream)
	require.NoError(t, err)
	return record, string(encoded)
}

func openRouterContract(t *testing.T, name string) []byte {
	t.Helper()
	body, err := os.ReadFile("../protocolcodec/testdata/contracts/" + name)
	require.NoError(t, err)
	return body
}

// openRouterStream is the OpenRouter stream contract as the SSE body it
// stands for.
func openRouterStream(t *testing.T) []byte {
	t.Helper()
	var fixture struct {
		Chunks []json.RawMessage `json:"chunks"`
	}
	require.NoError(t, json.Unmarshal(openRouterContract(t, "openrouter-chat-stream-in.json"), &fixture))
	var body bytes.Buffer
	for _, chunk := range fixture.Chunks {
		var compact bytes.Buffer
		require.NoError(t, json.Compact(&compact, chunk))
		body.WriteString("data: " + compact.String() + "\n\n")
	}
	body.WriteString("data: [DONE]\n\n")
	return body.Bytes()
}

// A direct Ollama call, an OpenRouter call and a call through an opaque
// gateway each keep apart in Replay the model the client requested, the model
// the Router selected, the backend it called with the model it asked for, and
// the model and provider the reply says answered. What a reply does not name
// is left out, read as not reported, whether the reply was buffered or
// streamed. The client's reply carries none of it.
func TestReplayKeepsRequestedSelectedAndReportedModelsApart(t *testing.T) {
	for _, call := range []struct {
		name, model      string
		buffered, stream []byte
		upstream         string
	}{
		{
			name: "direct Ollama", model: "local-qwen",
			buffered: []byte(ollamaReply),
			stream: []byte("data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":100,\"model\":\"qwen3:8b\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hello from Ollama.\"},\"finish_reason\":\"stop\"}]}\n\n" +
				"data: [DONE]\n\n"),
			upstream: `{"backend":"local-qwen_ollama","provider":"ollama","model":"qwen3:8b","reported":{"model":"qwen3:8b"}}`,
		},
		{
			name: "OpenRouter", model: "routed-nano",
			buffered: openRouterContract(t, "openrouter-chat-response-in.json"),
			stream:   openRouterStream(t),
			upstream: `{"backend":"routed-nano_openrouter","provider":"openrouter","model":"openrouter/auto","reported":{"model":"openai/gpt-4.1-nano","provider":"OpenAI"}}`,
		},
		{
			name: "opaque gateway", model: "gpt-via-relay",
			buffered: []byte(`{"id":"relay-1","object":"chat.completion","created":100,"model":"example-gpt-2026-01",
				"choices":[{"index":0,"message":{"role":"assistant","content":"Hello from the relay."},"finish_reason":"stop"}],
				"usage":{"prompt_tokens":9,"completion_tokens":5,"total_tokens":14}}`),
			stream: []byte("data: {\"id\":\"relay-1\",\"object\":\"chat.completion.chunk\",\"created\":100,\"model\":\"example-gpt-2026-01\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hello from the relay.\"},\"finish_reason\":\"stop\"}]}\n\n" +
				"data: [DONE]\n\n"),
			upstream: `{"backend":"gpt-via-relay_relay","provider":"openai-compatible","model":"example-gpt","reported":{"model":"example-gpt-2026-01"}}`,
		},
	} {
		t.Run(call.name, func(t *testing.T) {
			router, ctx, recorder := replayUpstreamCall(t, call.model, false)
			client := call.buffered
			if mutation := router.handleNonStreamingResponseBody(call.buffered, ctx, 0, false).
				GetResponseBody().GetResponse().GetBodyMutation(); mutation != nil {
				client = mutation.GetBody()
			}
			record, upstream := replayUpstreamOf(t, recorder, ctx)
			require.JSONEq(t, call.upstream, upstream)
			require.Equal(t, "auto", record.OriginalModel)
			require.Equal(t, call.model, record.SelectedModel)
			require.NotContains(t, string(client), `"provider"`)

			router, ctx, recorder = replayUpstreamCall(t, call.model, true)
			client = call.stream
			if mutation := router.handleSemanticStreamingResponseBody(call.stream, true, ctx).
				GetResponseBody().GetResponse().GetBodyMutation(); mutation != nil {
				client = mutation.GetBody()
			}
			_, upstream = replayUpstreamOf(t, recorder, ctx)
			require.JSONEq(t, call.upstream, upstream, "streamed")
			require.NotContains(t, string(client), `"provider"`)
		})
	}
}

// After a fallback, Replay names the candidate's backend, whose reply
// answered, and what that reply said. The failed primary stays in the
// fallback outcome's attempts.
func TestReplayNamesTheFallbackBackendThatAnswered(t *testing.T) {
	recorder := routerreplay.NewRecorder(store.NewMemoryStore(10, 0))
	t.Cleanup(func() { _ = recorder.Close() })
	ctx := answerThroughFallback(t, false, recorder)
	record, upstream := replayUpstreamOf(t, recorder, ctx)
	require.Equal(t, "model-fallback-1", record.SelectedModel)
	require.JSONEq(t, `{"backend":"backend-fallback-1","provider":"openai","model":"model-fallback-1","reported":{"model":"model-fallback-1"}}`, upstream)
}

// A model whose two backends Envoy balances between records the provider and
// model they share, and no backend: the Router does not know which answered.
func TestReplayNamesNoBackendForAModelWithSeveralBackends(t *testing.T) {
	router, ctx, recorder := replayUpstreamCall(t, "pooled-qwen", false)
	router.handleNonStreamingResponseBody([]byte(ollamaReply), ctx, 0, false)
	_, upstream := replayUpstreamOf(t, recorder, ctx)
	require.JSONEq(t, `{"provider":"ollama","model":"qwen3:8b","reported":{"model":"qwen3:8b"}}`, upstream)
}

// When the structured-output pass replaces an answer with its second call's,
// Replay names what the second reply says answered, streamed or buffered,
// not what the replaced first reply said.
func TestReplayNamesWhoAnsweredTheSecondCallThatReplacedTheAnswer(t *testing.T) {
	for _, stream := range []bool{false, true} {
		backend, server := newUmbrellaBackend(t, llmprotocol.OpenAIChatV1)
		backend.providers = []string{"First Provider", "Second Provider"}
		router, model := umbrellaRouter(t, llmprotocol.OpenAIChatV1, server)
		recorder := routerreplay.NewRecorder(store.NewMemoryStore(10, 0))
		t.Cleanup(func() { _ = recorder.Close() })
		router.ReplayRecorder = recorder
		replayConfig := config.DefaultRouterReplayPluginConfig()
		replayConfig.Enabled = true
		ctx := &RequestContext{
			Headers: map[string]string{}, RequestID: "umbrella-upstream", SourceFormat: llmprotocol.OpenAIChatV1,
			TraceContext: t.Context(), StartTime: time.Now(), RouterReplayPluginConfig: &replayConfig,
		}
		response, err := router.HandleRequestBody(&ext_proc.ProcessingRequest_RequestBody{RequestBody: &ext_proc.HttpBody{
			Body: umbrellaBody(t, umbrellaRequest(llmprotocol.OpenAIChatV1, model, true, stream)),
		}}, ctx)
		require.NoError(t, err)
		reply, contentType := backend.reply(backend.decode(response.GetRequestBody().GetResponse().GetBodyMutation().GetBody()))
		require.Contains(t, string(reply), "First Provider")
		answerHeaders(t, router, ctx, contentType)
		answer, _ := answerBody(t, router, ctx, [][]byte{reply})
		require.JSONEq(t, umbrellaAdvice, answerText(clientAnswer(t, llmprotocol.OpenAIChatV1, answer, stream)))
		require.Len(t, backend.ownCalls(), 1, "the second call")

		_, upstream := replayUpstreamOf(t, recorder, ctx)
		require.JSONEq(t, `{"backend":"backend","provider":"openai","model":"provider-model",
			"reported":{"model":"provider-model","provider":"Second Provider"}}`, upstream, "stream=%v", stream)
		require.NotContains(t, answer, "Provider")
	}
}

// A Looper hop is one call with a record of its own, which names the backend
// that answered the hop. The Looper's answer spans its hops and names none.
func TestReplayNamesTheBackendThatAnsweredALooperHop(t *testing.T) {
	cfg, err := config.ParseYAMLBytes([]byte(replayUpstreamConfig))
	require.NoError(t, err)
	recorder := routerreplay.NewRecorder(store.NewMemoryStore(10, 0))
	t.Cleanup(func() { _ = recorder.Close() })
	router := &OpenAIRouter{Config: cfg, CredentialResolver: newTestCredentialResolver(cfg), ReplayRecorder: recorder}
	client := routingTestContext(llmprotocol.OpenAIChatV1, nil)
	hop := router.newRoutingSession(routing.WithHop(router.withReplayRunParent(t.Context(), client), routing.Hop{Decision: "all"}), nil).ctx
	hop.SourceFormat, hop.RequestID = llmprotocol.OpenAIChatV1, "hop-request"
	_, immediate := router.prepareProtocolRequest([]byte(`{"model":"local-qwen","messages":[{"role":"user","content":"hello"}]}`), hop)
	require.Nil(t, immediate)
	_, err = router.prepareProviderDispatch(hop.SemanticRequest, "local-qwen", "", false, hop)
	require.NoError(t, err)
	hop.RouterReplayPluginConfig = &config.RouterReplayPluginConfig{Enabled: true}
	router.startLooperInternalReplay(hop, "local-qwen", "all")
	hop.UpstreamStatusCode = 200
	router.handleNonStreamingResponseBody([]byte(ollamaReply), hop, 0, false)

	record, upstream := replayUpstreamOf(t, recorder, hop)
	require.Equal(t, client.RequestID, record.ParentRequestID)
	require.JSONEq(t, `{"backend":"local-qwen_ollama","provider":"ollama","model":"qwen3:8b","reported":{"model":"qwen3:8b"}}`, upstream)
}

// A stream that fails part way is no answer, so its record names no upstream,
// even though the gateway named its provider before failing.
func TestReplayNamesNoUpstreamForAStreamThatFails(t *testing.T) {
	router, ctx, recorder := replayUpstreamCall(t, "routed-nano", true)
	failing := []byte("data: {\"id\":\"gen-openrouter-1\",\"object\":\"chat.completion.chunk\",\"created\":100,\"model\":\"openai/gpt-4.1-nano\",\"provider\":\"OpenAI\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello\"},\"finish_reason\":null}]}\n\n" +
		"data: {\"error\":{\"message\":\"Provider returned error\",\"code\":502}}\n\n")
	router.handleSemanticStreamingResponseBody(failing, true, ctx)
	require.NotNil(t, ctx.SemanticStreamState)
	require.NotNil(t, ctx.SemanticStreamState.failed, "the stream did not fail")
	record, ok := recorder.GetRecord(ctx.RouterReplayID)
	require.True(t, ok)
	require.Nil(t, record.RouteDiagnostics, "a failed stream named an upstream")
}

// A buffered reply that carries a provider error is no answer, so its record
// names no upstream, just as a stream that fails names none.
func TestReplayNamesNoUpstreamForAReplyThatCarriesAnError(t *testing.T) {
	router, ctx, recorder := replayUpstreamCall(t, "routed-nano", false)
	failed := []byte(`{"id":"gen-openrouter-1","object":"chat.completion","created":100,"model":"openai/gpt-4.1-nano","provider":"OpenAI",
		"error":{"message":"Provider returned error","code":502}}`)
	router.handleNonStreamingResponseBody(failed, ctx, 0, false)
	require.NotNil(t, ctx.SemanticResponse)
	require.NotNil(t, ctx.SemanticResponse.Error, "the reply did not decode as an error")
	record, ok := recorder.GetRecord(ctx.RouterReplayID)
	require.True(t, ok)
	require.Nil(t, record.RouteDiagnostics, "an error reply named an upstream")
}
