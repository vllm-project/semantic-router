package extproc

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	typev3 "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"github.com/prometheus/client_golang/prometheus/testutil"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
)

var extProcChatProviderFinishReasons = []struct {
	reason string
	stop   llmprotocol.StopReason
}{
	{reason: "abort", stop: llmprotocol.StopCanceled},
	{reason: "repetition", stop: llmprotocol.StopUnknown},
	{reason: "error", stop: llmprotocol.StopUnknown},
	{reason: "model_length", stop: llmprotocol.StopContextWindow},
	{reason: "insufficient_system_resource", stop: llmprotocol.StopUnknown},
}

func TestSameFormatChatBufferedAcceptsProviderFinishReasons(t *testing.T) {
	for _, tc := range extProcChatProviderFinishReasons {
		t.Run("plain/"+tc.reason, func(t *testing.T) {
			body := []byte(fmt.Sprintf(
				`{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"m",`+
					`"choices":[{"index":0,"message":{"role":"assistant","content":"partial"},"finish_reason":%q}],`+
					`"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`,
				tc.reason,
			))
			ctx := &RequestContext{
				SourceFormat: llmprotocol.OpenAIChatV1,
				TargetFormat: llmprotocol.OpenAIChatV1,
				TraceContext: t.Context(),
			}
			response := (&OpenAIRouter{}).handleNonStreamingResponseBody(body, ctx, 0, false)
			if response.GetImmediateResponse() != nil {
				t.Fatalf("buffered reply with finish_reason=%q returned immediate error: %+v", tc.reason, response.GetImmediateResponse())
			}
			if response.GetResponseBody() == nil {
				t.Fatalf("expected ResponseBody continue for finish_reason=%q", tc.reason)
			}
			if ctx.SemanticResponse == nil || ctx.SemanticResponse.StopReason != tc.stop || ctx.SemanticResponse.SourceStopReason != tc.reason {
				t.Fatalf("semantic stop = %+v, want (%q, source=%q)", ctx.SemanticResponse, tc.stop, tc.reason)
			}
		})

		t.Run("reencoded_deepseek_decorations/"+tc.reason, func(t *testing.T) {
			body := []byte(fmt.Sprintf(
				`{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"deepseek-chat",`+
					`"choices":[{"index":0,"message":{"role":"assistant","content":"partial"},"finish_reason":%q}],`+
					`"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6,"prompt_cache_hit_tokens":2,"prompt_cache_miss_tokens":3}}`,
				tc.reason,
			))
			ctx := &RequestContext{
				SourceFormat: llmprotocol.OpenAIChatV1,
				TargetFormat: llmprotocol.OpenAIChatV1,
				TraceContext: t.Context(),
			}
			response := (&OpenAIRouter{}).handleNonStreamingResponseBody(body, ctx, 0, false)
			if response.GetImmediateResponse() != nil {
				t.Fatalf("re-encoded reply with finish_reason=%q returned immediate error: %+v", tc.reason, response.GetImmediateResponse())
			}
			mutation := response.GetResponseBody().GetResponse().GetBodyMutation()
			if mutation == nil {
				t.Fatalf("expected BodyMutation to strip DeepSeek decorations for finish_reason=%q", tc.reason)
			}
			publicBody := mutation.GetBody()
			if bytes.Contains(publicBody, []byte(`"prompt_cache_hit_tokens"`)) || bytes.Contains(publicBody, []byte(`"prompt_cache_miss_tokens"`)) {
				t.Fatalf("re-encoded public body leaked DeepSeek decorations: %s", publicBody)
			}
			var parsed struct {
				Choices []struct {
					FinishReason string `json:"finish_reason"`
				} `json:"choices"`
			}
			if err := json.Unmarshal(publicBody, &parsed); err != nil {
				t.Fatalf("unmarshal re-encoded public body: %v\nbody=%s", err, publicBody)
			}
			if len(parsed.Choices) != 1 || parsed.Choices[0].FinishReason != tc.reason {
				t.Fatalf("re-encoded finish_reason = %+v, want %q\nbody=%s", parsed.Choices, tc.reason, publicBody)
			}
		})

		t.Run("null_content/"+tc.reason, func(t *testing.T) {
			body := []byte(fmt.Sprintf(
				`{"id":"chatcmpl-null","object":"chat.completion","created":1,"model":"m",`+
					`"choices":[{"index":0,"message":{"role":"assistant","content":null},"finish_reason":%q}],`+
					`"usage":{"prompt_tokens":1,"completion_tokens":0,"total_tokens":1}}`,
				tc.reason,
			))
			ctx := &RequestContext{
				SourceFormat: llmprotocol.OpenAIChatV1,
				TargetFormat: llmprotocol.OpenAIChatV1,
				TraceContext: t.Context(),
			}
			response := (&OpenAIRouter{}).handleNonStreamingResponseBody(body, ctx, 0, false)
			if response.GetImmediateResponse() != nil {
				t.Fatalf("null-content buffered reply with finish_reason=%q returned immediate error: %+v", tc.reason, response.GetImmediateResponse())
			}
			if response.GetResponseBody() == nil {
				t.Fatalf("expected ResponseBody continue for null-content finish_reason=%q", tc.reason)
			}
			if ctx.SemanticResponse == nil || ctx.SemanticResponse.StopReason != tc.stop || ctx.SemanticResponse.SourceStopReason != tc.reason {
				t.Fatalf("null-content semantic stop = %+v, want (%q, source=%q)", ctx.SemanticResponse, tc.stop, tc.reason)
			}
		})
	}

	t.Run("undocumented_finish_reason_still_502", func(t *testing.T) {
		body := []byte(`{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"partial"},"finish_reason":"future_reason"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`)
		ctx := &RequestContext{
			SourceFormat: llmprotocol.OpenAIChatV1,
			TargetFormat: llmprotocol.OpenAIChatV1,
			TraceContext: t.Context(),
		}
		response := (&OpenAIRouter{}).handleNonStreamingResponseBody(body, ctx, 0, false)
		immediate := response.GetImmediateResponse()
		if immediate == nil || immediate.GetStatus().GetCode() != typev3.StatusCode_BadGateway {
			t.Fatalf("expected 502 ImmediateResponse for undocumented finish_reason, got %+v", response)
		}
	})
}

func assertSameFormatChatProviderFinishStream(
	t *testing.T,
	payload []byte,
	reason string,
	wantStop llmprotocol.StopReason,
	held bool,
	wantEmptyText bool,
	chunkMod int,
) {
	t.Helper()
	includeUsage := true
	ctx := &RequestContext{
		SourceFormat:         llmprotocol.OpenAIChatV1,
		TargetFormat:         llmprotocol.OpenAIChatV1,
		RequestModel:         "public-model",
		UpstreamBodyStreamed: true,
		TraceContext:         t.Context(),
		SemanticRequest: &llmprotocol.Request{
			Generation:    1,
			Model:         "public-model",
			Stream:        true,
			StreamOptions: llmprotocol.StreamOptions{IncludeUsage: &includeUsage},
		},
	}
	if held {
		ctx.ResponseGuardHold = &responseGuardHold{guarded: true}
	}
	var public bytes.Buffer
	for offset := 0; offset < len(payload); {
		end := min(offset+1+offset%chunkMod, len(payload))
		endOfStream := end == len(payload)
		response := (&OpenAIRouter{}).handleSemanticStreamingResponseBody(payload[offset:end], endOfStream, ctx)
		if response.GetImmediateResponse() != nil || response.GetResponseBody() == nil {
			t.Fatalf("streaming reply with finish_reason=%q failed: %+v", reason, response)
		}
		mutation := response.GetResponseBody().GetResponse().GetBodyMutation()
		if held && !endOfStream {
			if mutation == nil || len(mutation.GetBody()) > 0 {
				t.Fatalf("held stream emitted bytes before end_of_stream for finish_reason=%q: mutation=%+v", reason, mutation)
			}
		}
		if mutation != nil {
			public.Write(mutation.GetBody())
		}
		offset = end
	}
	if ctx.StreamingAborted || !ctx.StreamingComplete {
		t.Fatalf("stream with finish_reason=%q did not complete cleanly: aborted=%t complete=%t", reason, ctx.StreamingAborted, ctx.StreamingComplete)
	}
	if held {
		if ctx.ResponseGuardHold.outcome != "passed" {
			t.Fatalf("held stream with finish_reason=%q outcome = %q, want %q", reason, ctx.ResponseGuardHold.outcome, "passed")
		}
		if bytes.Contains(public.Bytes(), []byte("stream_incomplete")) {
			t.Fatalf("held stream with finish_reason=%q turned into stream_incomplete:\n%s", reason, public.String())
		}
	}
	wantFinish := fmt.Sprintf(`"finish_reason":%q`, reason)
	if !bytes.Contains(public.Bytes(), []byte(wantFinish)) || !bytes.Contains(public.Bytes(), []byte("data: [DONE]")) {
		t.Fatalf("public stream lost finish_reason %q or [DONE]:\n%s", reason, public.String())
	}
	if ctx.SemanticResponse == nil || ctx.SemanticResponse.StopReason != wantStop || ctx.SemanticResponse.SourceStopReason != reason {
		t.Fatalf("reconstructed stream stop = %+v, want (%q, source=%q)", ctx.SemanticResponse, wantStop, reason)
	}
	if wantEmptyText {
		if len(ctx.SemanticResponse.Output) != 1 || len(ctx.SemanticResponse.Output[0].Content) != 1 ||
			ctx.SemanticResponse.Output[0].Content[0].Kind != llmprotocol.ContentText || ctx.SemanticResponse.Output[0].Content[0].Text != "" {
			t.Fatalf("reconstructed empty stream output = %+v, want single empty ContentText", ctx.SemanticResponse.Output)
		}
	}
	// Verify the reconstructed response also re-encodes cleanly for Router Replay.
	replayed, err := (&OpenAIRouter{}).encodeClientResponse(*ctx.SemanticResponse, ctx)
	if err != nil {
		t.Fatalf("encodeClientResponse(reconstructed %q) error = %v", reason, err)
	}
	if !bytes.Contains(replayed, []byte(wantFinish)) {
		t.Fatalf("re-encoded replay body lost finish_reason %q: %s", reason, replayed)
	}
}

func TestSameFormatChatStreamAcceptsProviderFinishReasons(t *testing.T) {
	for _, tc := range extProcChatProviderFinishReasons {
		t.Run(tc.reason, func(t *testing.T) {
			payload := []byte(strings.Join([]string{
				`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{"role":"assistant","content":"partial"},"finish_reason":null}]}` + "\n\n",
				fmt.Sprintf(`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{},"finish_reason":%q}],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}`+"\n\n", tc.reason),
				"data: [DONE]\n\n",
			}, ""))
			assertSameFormatChatProviderFinishStream(t, payload, tc.reason, tc.stop, false, false, 19)
		})

		t.Run("empty/"+tc.reason, func(t *testing.T) {
			payload := []byte(strings.Join([]string{
				`data: {"id":"chatcmpl-empty","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}` + "\n\n",
				fmt.Sprintf(`data: {"id":"chatcmpl-empty","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{},"finish_reason":%q}],"usage":{"prompt_tokens":5,"completion_tokens":0,"total_tokens":5}}`+"\n\n", tc.reason),
				"data: [DONE]\n\n",
			}, ""))
			assertSameFormatChatProviderFinishStream(t, payload, tc.reason, tc.stop, false, true, 19)
		})

		t.Run("empty_held/"+tc.reason, func(t *testing.T) {
			payload := []byte(strings.Join([]string{
				fmt.Sprintf(`data: {"id":"chatcmpl-empty-held","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{"role":"assistant","content":null},"finish_reason":%q}],"usage":{"prompt_tokens":5,"completion_tokens":0,"total_tokens":5}}`+"\n\n", tc.reason),
				"data: [DONE]\n\n",
			}, ""))
			assertSameFormatChatProviderFinishStream(t, payload, tc.reason, tc.stop, true, true, 23)
		})
	}

	t.Run("undocumented_stream_finish_reason_aborts", func(t *testing.T) {
		payload := []byte(strings.Join([]string{
			`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{"role":"assistant","content":"partial"},"finish_reason":null}]}` + "\n\n",
			`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{},"finish_reason":"future_reason"}]}` + "\n\n",
			"data: [DONE]\n\n",
		}, ""))
		ctx := &RequestContext{
			SourceFormat:         llmprotocol.OpenAIChatV1,
			TargetFormat:         llmprotocol.OpenAIChatV1,
			RequestModel:         "public-model",
			UpstreamBodyStreamed: true,
			TraceContext:         t.Context(),
		}
		response := (&OpenAIRouter{}).handleSemanticStreamingResponseBody(payload, true, ctx)
		if !ctx.StreamingAborted {
			t.Fatalf("expected undocumented stream finish_reason to abort stream")
		}
		mutation := response.GetResponseBody().GetResponse().GetBodyMutation()
		if mutation == nil || !bytes.Contains(mutation.GetBody(), []byte(`"code":"invalid_chat_finish_reason"`)) {
			t.Fatalf("expected invalid_chat_finish_reason error frame, got: %+v", response)
		}
	})
}

func TestSemanticResponseStreamStatePreservesStartedEmptyTextItem(t *testing.T) {
	t.Run("started_empty_content_text_preserved", func(t *testing.T) {
		state := &semanticResponseStreamState{
			usage: llmprotocol.Usage{State: llmprotocol.UsageUnavailable},
			items: make(map[int]*semanticStreamItem),
		}
		state.observe([]llmprotocol.Event{
			{
				Type:       llmprotocol.EventOutputItemStarted,
				ResponseID: "chatcmpl-empty",
				Model:      "m",
				ItemIndex:  0,
				Role:       llmprotocol.RoleAssistant,
				Content:    &llmprotocol.Content{Kind: llmprotocol.ContentText},
			},
			{
				Type:       llmprotocol.EventOutputItemCompleted,
				ItemIndex:  0,
				StopReason: llmprotocol.StopContextWindow,
				Content:    &llmprotocol.Content{Kind: llmprotocol.ContentText},
			},
			{
				Type:             llmprotocol.EventResponseCompleted,
				StopReason:       llmprotocol.StopContextWindow,
				SourceStopReason: "model_length",
			},
		})
		resp, err := state.response()
		if err != nil {
			t.Fatalf("response() returned unexpected error: %v", err)
		}
		if len(resp.Output) != 1 || len(resp.Output[0].Content) != 1 ||
			resp.Output[0].Content[0].Kind != llmprotocol.ContentText || resp.Output[0].Content[0].Text != "" {
			t.Fatalf("response output = %+v, want single empty ContentText", resp.Output)
		}
		if resp.StopReason != llmprotocol.StopContextWindow || resp.SourceStopReason != "model_length" {
			t.Fatalf("response stop = (%q, %q), want (%q, %q)", resp.StopReason, resp.SourceStopReason, llmprotocol.StopContextWindow, "model_length")
		}
	})

	t.Run("started_empty_content_text_preserves_start_citations", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			raw  json.RawMessage
		}{
			{name: "empty_array", raw: json.RawMessage(`[]`)},
			{name: "populated_array", raw: json.RawMessage(`[{"type":"web_search_result_location","url":"https://go.dev"}]`)},
		} {
			t.Run(tc.name, func(t *testing.T) {
				state := &semanticResponseStreamState{
					usage: llmprotocol.Usage{State: llmprotocol.UsageUnavailable},
					items: make(map[int]*semanticStreamItem),
				}
				state.observe([]llmprotocol.Event{
					{
						Type:       llmprotocol.EventOutputItemStarted,
						ResponseID: "msg_empty_citations",
						Model:      "m",
						ItemIndex:  0,
						Role:       llmprotocol.RoleAssistant,
						Content:    &llmprotocol.Content{Kind: llmprotocol.ContentText, Raw: tc.raw},
					},
					{
						Type:       llmprotocol.EventOutputItemCompleted,
						ItemIndex:  0,
						StopReason: llmprotocol.StopEndTurn,
					},
					{
						Type:       llmprotocol.EventResponseCompleted,
						StopReason: llmprotocol.StopEndTurn,
					},
				})
				resp, err := state.response()
				if err != nil {
					t.Fatalf("response() returned unexpected error: %v", err)
				}
				if len(resp.Output) != 1 || len(resp.Output[0].Content) != 1 ||
					resp.Output[0].Content[0].Kind != llmprotocol.ContentText || resp.Output[0].Content[0].Text != "" {
					t.Fatalf("response output = %+v, want single empty ContentText", resp.Output)
				}
				if string(resp.Output[0].Content[0].Raw) != string(tc.raw) {
					t.Fatalf("response content raw = %s, want %s", resp.Output[0].Content[0].Raw, tc.raw)
				}
			})
		}
	})

	t.Run("untyped_empty_item_still_rejected", func(t *testing.T) {
		state := &semanticResponseStreamState{
			usage: llmprotocol.Usage{State: llmprotocol.UsageUnavailable},
			items: make(map[int]*semanticStreamItem),
		}
		state.observe([]llmprotocol.Event{
			{
				Type:       llmprotocol.EventOutputItemStarted,
				ResponseID: "chatcmpl-bad",
				Model:      "m",
				ItemIndex:  0,
				Role:       llmprotocol.RoleAssistant,
			},
			{
				Type:       llmprotocol.EventOutputItemCompleted,
				ItemIndex:  0,
				StopReason: llmprotocol.StopEndTurn,
			},
			{
				Type:       llmprotocol.EventResponseCompleted,
				StopReason: llmprotocol.StopEndTurn,
			},
		})
		if _, err := state.response(); err == nil || !strings.Contains(err.Error(), "semantic stream output item is empty") {
			t.Fatalf("response() error = %v, want semantic stream output item is empty", err)
		}
	})
}

func TestExtProcChatModelLengthCrossProtocolTranslation(t *testing.T) {
	body := []byte(`{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"mistral-large","choices":[{"index":0,"message":{"role":"assistant","content":"partial"},"finish_reason":"model_length"}],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}`)

	for _, tc := range []struct {
		name   string
		client llmprotocol.WireFormat
		want   string
	}{
		{name: "responses", client: llmprotocol.OpenAIResponsesV1, want: `"reason":"max_output_tokens"`},
		{name: "anthropic", client: llmprotocol.AnthropicMessagesV1, want: `"stop_reason":"model_context_window_exceeded"`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := &RequestContext{
				SourceFormat: tc.client,
				TargetFormat: llmprotocol.OpenAIChatV1,
				RequestModel: "public-model",
				TraceContext: t.Context(),
			}
			response := (&OpenAIRouter{}).handleNonStreamingResponseBody(body, ctx, 0, false)
			if response.GetImmediateResponse() != nil {
				t.Fatalf("%s client got immediate error for Chat model_length: %+v", tc.name, response.GetImmediateResponse())
			}
			got := response.GetResponseBody().GetResponse().GetBodyMutation().GetBody()
			if !bytes.Contains(got, []byte(tc.want)) {
				t.Fatalf("%s client body missing %s: %s", tc.name, tc.want, got)
			}
		})
	}
}

func exactAndSemanticCacheRouter() (*mockStreamingCache, *OpenAIRouter, *config.Decision) {
	return cacheRouterForDecision(config.Decision{
		Name:      "chat-finish-cache-decision",
		ModelRefs: []config.ModelRef{{Model: "test-model"}},
		Plugins: []config.DecisionPlugin{{
			Type: config.DecisionPluginResponseCache,
			Configuration: config.MustStructuredPayload(map[string]interface{}{
				"enabled": true,
				"mode":    config.ResponseCacheModeExactThenSemantic,
			}),
		}},
	})
}

func TestUpdateResponseCacheSkipsNonCacheableStopReasons(t *testing.T) {
	baseOutput := []llmprotocol.OutputItem{{
		Role:    llmprotocol.RoleAssistant,
		Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "partial"}},
	}}
	for _, tc := range []struct {
		name     string
		response *llmprotocol.Response
		cached   bool
	}{
		{
			name:     "abort",
			response: &llmprotocol.Response{StopReason: llmprotocol.StopCanceled, SourceStopReason: "abort", Output: baseOutput},
		},
		{
			name:     "error",
			response: &llmprotocol.Response{StopReason: llmprotocol.StopUnknown, SourceStopReason: "error", Output: baseOutput},
		},
		{
			name:     "insufficient_system_resource",
			response: &llmprotocol.Response{StopReason: llmprotocol.StopUnknown, SourceStopReason: "insufficient_system_resource", Output: baseOutput},
		},
		{
			name:     "repetition",
			response: &llmprotocol.Response{StopReason: llmprotocol.StopUnknown, SourceStopReason: "repetition", Output: baseOutput},
		},
		{
			name:     "responses_cancelled",
			response: &llmprotocol.Response{StopReason: llmprotocol.StopCanceled, SourceStopReason: "cancelled", Output: baseOutput},
		},
		{
			name:     "canceled_without_source",
			response: &llmprotocol.Response{StopReason: llmprotocol.StopCanceled, Output: baseOutput},
		},
		{
			name:     "stop_error",
			response: &llmprotocol.Response{StopReason: llmprotocol.StopError},
		},
		{
			name: "alternative_error_stop",
			response: &llmprotocol.Response{
				StopReason:                   llmprotocol.StopEndTurn,
				SourceStopReason:             "stop",
				Output:                       baseOutput,
				Alternatives:                 [][]llmprotocol.OutputItem{baseOutput},
				AlternativeStopReasons:       []llmprotocol.StopReason{llmprotocol.StopUnknown},
				AlternativeSourceStopReasons: []string{"error"},
			},
		},
		{
			name: "alternative_abort_stop",
			response: &llmprotocol.Response{
				StopReason:                   llmprotocol.StopEndTurn,
				SourceStopReason:             "stop",
				Output:                       baseOutput,
				Alternatives:                 [][]llmprotocol.OutputItem{baseOutput},
				AlternativeStopReasons:       []llmprotocol.StopReason{llmprotocol.StopCanceled},
				AlternativeSourceStopReasons: []string{"abort"},
			},
		},
		{
			name:     "stop_end_turn",
			response: &llmprotocol.Response{StopReason: llmprotocol.StopEndTurn, SourceStopReason: "stop", Output: baseOutput},
			cached:   true,
		},
		{
			name:     "length",
			response: &llmprotocol.Response{StopReason: llmprotocol.StopMaxTokens, SourceStopReason: "length", Output: baseOutput},
			cached:   true,
		},
		{
			name:     "model_length",
			response: &llmprotocol.Response{StopReason: llmprotocol.StopContextWindow, SourceStopReason: "model_length", Output: baseOutput},
		},
		{
			name: "model_length_empty_text",
			response: &llmprotocol.Response{
				StopReason:       llmprotocol.StopContextWindow,
				SourceStopReason: "model_length",
				Output: []llmprotocol.OutputItem{{
					Role:    llmprotocol.RoleAssistant,
					Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: ""}},
				}},
			},
		},
		{
			name:     "context_window_without_source",
			response: &llmprotocol.Response{StopReason: llmprotocol.StopContextWindow, Output: baseOutput},
		},
		{
			name: "alternative_model_length_stop",
			response: &llmprotocol.Response{
				StopReason:                   llmprotocol.StopEndTurn,
				SourceStopReason:             "stop",
				Output:                       baseOutput,
				Alternatives:                 [][]llmprotocol.OutputItem{baseOutput},
				AlternativeStopReasons:       []llmprotocol.StopReason{llmprotocol.StopContextWindow},
				AlternativeSourceStopReasons: []string{"model_length"},
			},
		},
		{
			name:     "unknown_without_source_stop",
			response: &llmprotocol.Response{StopReason: llmprotocol.StopUnknown, Output: baseOutput},
			cached:   true,
		},
		{
			name: "alternatives_stop_and_length",
			response: &llmprotocol.Response{
				StopReason:                   llmprotocol.StopEndTurn,
				SourceStopReason:             "stop",
				Output:                       baseOutput,
				Alternatives:                 [][]llmprotocol.OutputItem{baseOutput},
				AlternativeStopReasons:       []llmprotocol.StopReason{llmprotocol.StopMaxTokens},
				AlternativeSourceStopReasons: []string{"length"},
			},
			cached: true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			mockCache, router, decision := exactAndSemanticCacheRouter()
			ctx := withSelectedDecision(&RequestContext{
				RequestID:                     "req-stop-" + tc.name,
				UpstreamStatusCode:            200,
				RequestModel:                  "test",
				RequestQuery:                  "hello",
				CacheRequestModel:             "test",
				CacheSelectedModel:            "test-model",
				CacheExactFingerprint:         "fingerprint-" + tc.name,
				CacheCompatibilityFingerprint: "compatibility",
				CacheSemanticSafe:             true,
				CacheQuery:                    "hello",
				SemanticRequest:               testNeutralRequest("test", "hello"),
				SemanticResponse:              tc.response,
				TraceContext:                  t.Context(),
			}, decision)
			skipped := metrics.CacheWriteSkipped.WithLabelValues(nonCacheableStopReasonLabel)
			before := testutil.ToFloat64(skipped)

			router.updateResponseCache(ctx, []byte(`{"choices":[]}`))

			if mockCache.addEntryCalled != tc.cached || mockCache.exactAdded != tc.cached {
				t.Fatalf("cache written = (semantic=%v, exact=%v), want %v", mockCache.addEntryCalled, mockCache.exactAdded, tc.cached)
			}
			wantSkipDelta := 0.0
			if !tc.cached {
				wantSkipDelta = 1.0
			}
			if got := testutil.ToFloat64(skipped) - before; got != wantSkipDelta {
				t.Fatalf("non_cacheable_stop skip metric delta = %v, want %v", got, wantSkipDelta)
			}
		})
	}
}

func TestSameFormatChatBufferedSkipsCacheForAbnormalProviderStops(t *testing.T) {
	for _, tc := range []struct {
		name   string
		body   string
		cached bool
	}{
		{
			name:   "abort_partial",
			body:   `{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"partial"},"finish_reason":"abort"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`,
			cached: false,
		},
		{
			name:   "error_null_content",
			body:   `{"id":"chatcmpl-2","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":null},"finish_reason":"error"}],"usage":{"prompt_tokens":1,"completion_tokens":0,"total_tokens":1}}`,
			cached: false,
		},
		{
			name:   "insufficient_system_resource_null_content",
			body:   `{"id":"chatcmpl-3","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":null},"finish_reason":"insufficient_system_resource"}],"usage":{"prompt_tokens":1,"completion_tokens":0,"total_tokens":1}}`,
			cached: false,
		},
		{
			name:   "repetition_partial",
			body:   `{"id":"chatcmpl-4","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"repeat"},"finish_reason":"repetition"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`,
			cached: false,
		},
		{
			name:   "alternative_error_choice",
			body:   `{"id":"chatcmpl-5","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"},{"index":1,"message":{"role":"assistant","content":null},"finish_reason":"error"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`,
			cached: false,
		},
		{
			name:   "model_length_partial",
			body:   `{"id":"chatcmpl-6","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"partial"},"finish_reason":"model_length"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`,
			cached: false,
		},
		{
			name:   "model_length_null_content",
			body:   `{"id":"chatcmpl-6b","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":null},"finish_reason":"model_length"}],"usage":{"prompt_tokens":1,"completion_tokens":0,"total_tokens":1}}`,
			cached: false,
		},
		{
			name:   "length_cached",
			body:   `{"id":"chatcmpl-6c","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"truncated"},"finish_reason":"length"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`,
			cached: true,
		},
		{
			name:   "stop_cached",
			body:   `{"id":"chatcmpl-7","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"done"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`,
			cached: true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			mockCache, router, decision := exactAndSemanticCacheRouter()
			ctx := withSelectedDecision(&RequestContext{
				RequestID:                     "req-buf-" + tc.name,
				UpstreamStatusCode:            200,
				RequestModel:                  "m",
				RequestQuery:                  "hello",
				CacheRequestModel:             "m",
				CacheSelectedModel:            "test-model",
				CacheExactFingerprint:         "fingerprint-buf-" + tc.name,
				CacheCompatibilityFingerprint: "compatibility",
				CacheSemanticSafe:             true,
				CacheQuery:                    "hello",
				SourceFormat:                  llmprotocol.OpenAIChatV1,
				TargetFormat:                  llmprotocol.OpenAIChatV1,
				SemanticRequest:               testNeutralRequest("m", "hello"),
				TraceContext:                  t.Context(),
			}, decision)
			skipped := metrics.CacheWriteSkipped.WithLabelValues(nonCacheableStopReasonLabel)
			before := testutil.ToFloat64(skipped)

			response := router.handleNonStreamingResponseBody([]byte(tc.body), ctx, 0, false)
			if response.GetImmediateResponse() != nil || response.GetResponseBody() == nil {
				t.Fatalf("expected 200 continue response for %s, got %+v", tc.name, response)
			}
			if mockCache.addEntryCalled != tc.cached || mockCache.exactAdded != tc.cached {
				t.Fatalf("%s cache written = (semantic=%v, exact=%v), want %v", tc.name, mockCache.addEntryCalled, mockCache.exactAdded, tc.cached)
			}
			wantSkipDelta := 0.0
			if !tc.cached {
				wantSkipDelta = 1.0
			}
			if got := testutil.ToFloat64(skipped) - before; got != wantSkipDelta {
				t.Fatalf("%s non_cacheable_stop skip metric delta = %v, want %v", tc.name, got, wantSkipDelta)
			}
		})
	}
}

func TestSameFormatChatStreamSkipsCacheForAbnormalProviderStops(t *testing.T) {
	for _, tc := range []struct {
		name   string
		reason string
		empty  bool
		cached bool
	}{
		{name: "abort", reason: "abort", cached: false},
		{name: "abort_empty", reason: "abort", empty: true, cached: false},
		{name: "error", reason: "error", cached: false},
		{name: "error_empty", reason: "error", empty: true, cached: false},
		{name: "insufficient_system_resource", reason: "insufficient_system_resource", cached: false},
		{name: "insufficient_system_resource_empty", reason: "insufficient_system_resource", empty: true, cached: false},
		{name: "repetition", reason: "repetition", cached: false},
		{name: "repetition_empty", reason: "repetition", empty: true, cached: false},
		{name: "model_length", reason: "model_length", cached: false},
		{name: "model_length_empty", reason: "model_length", empty: true, cached: false},
		{name: "stop", reason: "stop", cached: true},
		{name: "stop_empty", reason: "stop", empty: true, cached: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var payload []byte
			if tc.empty {
				payload = []byte(strings.Join([]string{
					fmt.Sprintf(`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{"role":"assistant","content":null},"finish_reason":%q}],"usage":{"prompt_tokens":5,"completion_tokens":0,"total_tokens":5}}`+"\n\n", tc.reason),
					"data: [DONE]\n\n",
				}, ""))
			} else {
				payload = []byte(strings.Join([]string{
					`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{"role":"assistant","content":"partial"},"finish_reason":null}]}` + "\n\n",
					fmt.Sprintf(`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{},"finish_reason":%q}],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}`+"\n\n", tc.reason),
					"data: [DONE]\n\n",
				}, ""))
			}

			mockCache, router, decision := exactAndSemanticCacheRouter()
			req := testNeutralRequest("public-model", "hello")
			req.Stream = true
			ctx := withSelectedDecision(&RequestContext{
				RequestID:                     "req-stream-" + tc.name,
				UpstreamStatusCode:            200,
				RequestModel:                  "public-model",
				RequestQuery:                  "hello",
				CacheRequestModel:             "public-model",
				CacheSelectedModel:            "test-model",
				CacheExactFingerprint:         "fingerprint-stream-" + tc.name,
				CacheCompatibilityFingerprint: "compatibility",
				CacheSemanticSafe:             true,
				CacheQuery:                    "hello",
				SourceFormat:                  llmprotocol.OpenAIChatV1,
				TargetFormat:                  llmprotocol.OpenAIChatV1,
				ExpectStreamingResponse:       true,
				UpstreamBodyStreamed:          true,
				SemanticRequest:               req,
				TraceContext:                  t.Context(),
			}, decision)
			skipped := metrics.CacheWriteSkipped.WithLabelValues(nonCacheableStopReasonLabel)
			before := testutil.ToFloat64(skipped)

			response := router.handleSemanticStreamingResponseBody(payload, true, ctx)
			if response.GetImmediateResponse() != nil || response.GetResponseBody() == nil {
				t.Fatalf("stream %q failed: %+v", tc.name, response)
			}
			if ctx.StreamingAborted || !ctx.StreamingComplete {
				t.Fatalf("stream %q did not complete cleanly: aborted=%t complete=%t", tc.name, ctx.StreamingAborted, ctx.StreamingComplete)
			}
			if mockCache.addEntryCalled != tc.cached || mockCache.exactAdded != tc.cached {
				t.Fatalf("stream %q cache written = (semantic=%v, exact=%v), want %v", tc.name, mockCache.addEntryCalled, mockCache.exactAdded, tc.cached)
			}
			wantSkipDelta := 0.0
			if !tc.cached {
				wantSkipDelta = 1.0
			}
			if got := testutil.ToFloat64(skipped) - before; got != wantSkipDelta {
				t.Fatalf("stream %q non_cacheable_stop skip metric delta = %v, want %v", tc.name, got, wantSkipDelta)
			}
			if tc.cached && tc.empty {
				if len(mockCache.addEntryResponse) == 0 || !bytes.Equal(mockCache.addEntryResponse, mockCache.exactResponseAdded) {
					t.Fatalf("cached empty response mismatch: semantic=%q exact=%q", mockCache.addEntryResponse, mockCache.exactResponseAdded)
				}
				hitCtx := &RequestContext{
					RequestID:               "req-stream-hit-" + tc.name,
					RequestModel:            "public-model",
					SourceFormat:            llmprotocol.OpenAIChatV1,
					TargetFormat:            llmprotocol.OpenAIChatV1,
					ExpectStreamingResponse: true,
					SemanticRequest:         req,
					TraceContext:            t.Context(),
				}
				hitResp := router.createCacheHitResponse(hitCtx, mockCache.addEntryResponse)
				immediate := hitResp.GetImmediateResponse()
				if immediate == nil || immediate.GetStatus().GetCode() != typev3.StatusCode_OK {
					t.Fatalf("createCacheHitResponse(%q) = %+v, want 200 OK", tc.name, hitResp)
				}
				replayed := immediate.GetBody()
				wantFinish := fmt.Sprintf(`"finish_reason":%q`, tc.reason)
				if !bytes.Contains(replayed, []byte(wantFinish)) || !bytes.Contains(replayed, []byte("data: [DONE]")) {
					t.Fatalf("cached empty stream replay lost %s or [DONE]:\n%s", wantFinish, replayed)
				}
			}
		})
	}
}
