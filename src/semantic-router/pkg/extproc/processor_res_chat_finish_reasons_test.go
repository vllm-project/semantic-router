package extproc

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	typev3 "github.com/envoyproxy/go-control-plane/envoy/type/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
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

func TestSameFormatChatStreamAcceptsProviderFinishReasons(t *testing.T) {
	for _, tc := range extProcChatProviderFinishReasons {
		t.Run(tc.reason, func(t *testing.T) {
			payload := []byte(strings.Join([]string{
				`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{"role":"assistant","content":"partial"},"finish_reason":null}]}` + "\n\n",
				fmt.Sprintf(`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{},"finish_reason":%q}],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}`+"\n\n", tc.reason),
				"data: [DONE]\n\n",
			}, ""))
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
			var public bytes.Buffer
			for offset := 0; offset < len(payload); {
				end := min(offset+1+offset%19, len(payload))
				response := (&OpenAIRouter{}).handleSemanticStreamingResponseBody(payload[offset:end], end == len(payload), ctx)
				if response.GetImmediateResponse() != nil || response.GetResponseBody() == nil {
					t.Fatalf("streaming reply with finish_reason=%q failed: %+v", tc.reason, response)
				}
				if mutation := response.GetResponseBody().GetResponse().GetBodyMutation(); mutation != nil {
					public.Write(mutation.GetBody())
				}
				offset = end
			}
			if ctx.StreamingAborted || !ctx.StreamingComplete {
				t.Fatalf("stream with finish_reason=%q did not complete cleanly: aborted=%t complete=%t", tc.reason, ctx.StreamingAborted, ctx.StreamingComplete)
			}
			wantFinish := fmt.Sprintf(`"finish_reason":%q`, tc.reason)
			if !bytes.Contains(public.Bytes(), []byte(wantFinish)) || !bytes.Contains(public.Bytes(), []byte("data: [DONE]")) {
				t.Fatalf("public stream lost finish_reason %q or [DONE]:\n%s", tc.reason, public.String())
			}
			if ctx.SemanticResponse == nil || ctx.SemanticResponse.StopReason != tc.stop || ctx.SemanticResponse.SourceStopReason != tc.reason {
				t.Fatalf("reconstructed stream stop = %+v, want (%q, source=%q)", ctx.SemanticResponse, tc.stop, tc.reason)
			}
			// Verify the reconstructed response also re-encodes cleanly for cache/replay.
			replayed, err := (&OpenAIRouter{}).encodeClientResponse(*ctx.SemanticResponse, ctx)
			if err != nil {
				t.Fatalf("encodeClientResponse(reconstructed %q) error = %v", tc.reason, err)
			}
			if !bytes.Contains(replayed, []byte(wantFinish)) {
				t.Fatalf("re-encoded replay body lost finish_reason %q: %s", tc.reason, replayed)
			}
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
