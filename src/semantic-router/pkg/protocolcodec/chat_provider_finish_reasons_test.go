package protocolcodec

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

type chatProviderFinishReasonCase struct {
	reason string
	stop   llmprotocol.StopReason
}

var documentedChatProviderFinishReasons = []chatProviderFinishReasonCase{
	{reason: "abort", stop: llmprotocol.StopCanceled},
	{reason: "repetition", stop: llmprotocol.StopUnknown},
	{reason: "error", stop: llmprotocol.StopUnknown},
	{reason: "model_length", stop: llmprotocol.StopContextWindow},
	{reason: "insufficient_system_resource", stop: llmprotocol.StopUnknown},
}

func chatProviderFinishReply(reason, extraUsage string) []byte {
	return []byte(fmt.Sprintf(
		`{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"provider-model",`+
			`"choices":[{"index":0,"message":{"role":"assistant","content":"partial"},"finish_reason":%q}],`+
			`"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8%s}}`,
		reason, extraUsage,
	))
}

func chatProviderFinishStream(reason string, withContent bool) []byte {
	var chunks []string
	if withContent {
		chunks = append(chunks,
			`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{"role":"assistant","content":"partial"},"finish_reason":null}]}`+"\n\n",
			fmt.Sprintf(`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{},"finish_reason":%q}],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}}`+"\n\n", reason),
		)
	} else {
		chunks = append(chunks,
			fmt.Sprintf(`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{"content":""},"finish_reason":%q}],"usage":{"prompt_tokens":5,"completion_tokens":0,"total_tokens":5}}`+"\n\n", reason),
		)
	}
	chunks = append(chunks, "data: [DONE]\n\n")
	return []byte(strings.Join(chunks, ""))
}

func decodeChatFinishReasonFromBody(t *testing.T, body []byte) (string, string) {
	t.Helper()
	var wire chatResponseWire
	if err := json.Unmarshal(body, &wire); err != nil {
		t.Fatalf("unmarshal Chat response: %v\nbody=%s", err, body)
	}
	if len(wire.Choices) != 1 || wire.Choices[0].FinishReason == nil {
		t.Fatalf("expected one choice with finish_reason, got %+v\nbody=%s", wire.Choices, body)
	}
	return wire.Model, *wire.Choices[0].FinishReason
}

func decodeChatFinishReasonFromSSE(t *testing.T, stream []byte) string {
	t.Helper()
	var found string
	for _, block := range bytes.Split(stream, []byte("\n\n")) {
		trimmed := bytes.TrimSpace(block)
		if len(trimmed) == 0 || !bytes.HasPrefix(trimmed, []byte("data:")) {
			continue
		}
		payload := bytes.TrimSpace(bytes.TrimPrefix(trimmed, []byte("data:")))
		if bytes.Equal(payload, []byte("[DONE]")) {
			continue
		}
		var chunk chatChunkWire
		if err := json.Unmarshal(payload, &chunk); err != nil {
			t.Fatalf("unmarshal Chat SSE chunk: %v\npayload=%s", err, payload)
		}
		for _, choice := range chunk.Choices {
			if choice.FinishReason != nil {
				found = *choice.FinishReason
			}
		}
	}
	return found
}

func assertNoStopReasonDiagnostic(t *testing.T, diagnostics llmprotocol.Diagnostics) {
	t.Helper()
	for _, diagnostic := range diagnostics {
		if diagnostic.Field == "response.stop_reason" {
			t.Fatalf("unexpected response.stop_reason diagnostic: %+v", diagnostic)
		}
	}
}

func TestChatProviderFinishReasonsBufferedDecodeAndSameFormatReencode(t *testing.T) {
	engine := NewBuiltinEngine()
	for _, tc := range documentedChatProviderFinishReasons {
		t.Run(tc.reason, func(t *testing.T) {
			plain := chatProviderFinishReply(tc.reason, "")
			decoded, _, _, err := engine.DecodeResponse(llmprotocol.OpenAIChatV1, plain)
			if err != nil {
				t.Fatalf("DecodeResponse(%q) error = %v", tc.reason, err)
			}
			if decoded.StopReason != tc.stop || decoded.SourceStopReason != tc.reason {
				t.Fatalf("decoded stop = (%q, source=%q), want (%q, %q)", decoded.StopReason, decoded.SourceStopReason, tc.stop, tc.reason)
			}

			// Plain same-format passthrough replay.
			replayed, err := engine.TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, plain, nil)
			if err != nil {
				t.Fatalf("TranslateResponse(plain, %q) error = %v", tc.reason, err)
			}
			assertNoStopReasonDiagnostic(t, replayed.Diagnostics)
			if _, gotFinish := decodeChatFinishReasonFromBody(t, replayed.Body); gotFinish != tc.reason {
				t.Fatalf("plain replay finish_reason = %q, want %q", gotFinish, tc.reason)
			}

			// DeepSeek cache decorations force same-format re-encoding under LossyReject.
			decorated := chatProviderFinishReply(tc.reason, `,"prompt_cache_hit_tokens":2,"prompt_cache_miss_tokens":3`)
			reencoded, err := engine.TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, decorated, nil)
			if err != nil {
				t.Fatalf("TranslateResponse(decorated, %q) error = %v", tc.reason, err)
			}
			assertNoStopReasonDiagnostic(t, reencoded.Diagnostics)
			if bytes.Contains(reencoded.Body, []byte(`"prompt_cache_hit_tokens"`)) || bytes.Contains(reencoded.Body, []byte(`"prompt_cache_miss_tokens"`)) {
				t.Fatalf("re-encoded body leaked DeepSeek decorations: %s", reencoded.Body)
			}
			if _, gotFinish := decodeChatFinishReasonFromBody(t, reencoded.Body); gotFinish != tc.reason {
				t.Fatalf("decorated re-encode finish_reason = %q, want %q", gotFinish, tc.reason)
			}

			// Model rewrite mutation also forces re-encoding under LossyReject.
			mutated, err := engine.TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, plain, func(response *llmprotocol.Response) error {
				response.Model = "public-model"
				return nil
			})
			if err != nil {
				t.Fatalf("TranslateResponse(mutated, %q) error = %v", tc.reason, err)
			}
			assertNoStopReasonDiagnostic(t, mutated.Diagnostics)
			gotModel, gotFinish := decodeChatFinishReasonFromBody(t, mutated.Body)
			if gotModel != "public-model" || gotFinish != tc.reason {
				t.Fatalf("mutated re-encode = (model=%q, finish_reason=%q), want (public-model, %q)", gotModel, gotFinish, tc.reason)
			}

			// Null content (terminated before emitting any token) is accepted for all five provider stops.
			nullContent := []byte(fmt.Sprintf(
				`{"id":"chatcmpl-null","object":"chat.completion","created":1,"model":"provider-model",`+
					`"choices":[{"index":0,"message":{"role":"assistant","content":null},"finish_reason":%q}],`+
					`"usage":{"prompt_tokens":5,"completion_tokens":0,"total_tokens":5,"prompt_cache_hit_tokens":2}}`,
				tc.reason,
			))
			nullReencoded, err := engine.TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, nullContent, nil)
			if err != nil {
				t.Fatalf("TranslateResponse(null content, %q) error = %v", tc.reason, err)
			}
			assertNoStopReasonDiagnostic(t, nullReencoded.Diagnostics)
			if nullReencoded.Response.StopReason != tc.stop || nullReencoded.Response.SourceStopReason != tc.reason {
				t.Fatalf("null content stop = (%q, source=%q), want (%q, %q)", nullReencoded.Response.StopReason, nullReencoded.Response.SourceStopReason, tc.stop, tc.reason)
			}
			if _, nullFinish := decodeChatFinishReasonFromBody(t, nullReencoded.Body); nullFinish != tc.reason {
				t.Fatalf("null content re-encode finish_reason = %q, want %q", nullFinish, tc.reason)
			}
		})
	}
}

func TestChatProviderFinishReasonsStreamSameFormatAndRoundTrip(t *testing.T) {
	engine := NewBuiltinEngine()
	for _, tc := range documentedChatProviderFinishReasons {
		for _, withContent := range []bool{true, false} {
			name := fmt.Sprintf("%s/content=%t", tc.reason, withContent)
			t.Run(name, func(t *testing.T) {
				payload := chatProviderFinishStream(tc.reason, withContent)
				stream, err := engine.NewStream(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, llmprotocol.StreamContext{
					Context:     context.Background(),
					PublicModel: "public-model",
				})
				if err != nil {
					t.Fatalf("NewStream() error = %v", err)
				}
				frames, events, diagnostics, err := stream.Push(payload)
				if err != nil {
					t.Fatalf("stream.Push(%q) error = %v", tc.reason, err)
				}
				finalFrames, finalEvents, finalDiagnostics, err := stream.Finalize(nil)
				if err != nil {
					t.Fatalf("stream.Finalize(%q) error = %v", tc.reason, err)
				}
				assertNoStopReasonDiagnostic(t, diagnostics)
				assertNoStopReasonDiagnostic(t, finalDiagnostics)

				var completed *llmprotocol.Event
				for _, event := range append(events, finalEvents...) {
					if event.Type == llmprotocol.EventResponseCompleted {
						copyEvent := event
						completed = &copyEvent
					}
				}
				if completed == nil {
					t.Fatalf("missing EventResponseCompleted")
				}
				if completed.StopReason != tc.stop || completed.SourceStopReason != tc.reason {
					t.Fatalf("completed event stop = (%q, source=%q), want (%q, %q)", completed.StopReason, completed.SourceStopReason, tc.stop, tc.reason)
				}

				var encoded bytes.Buffer
				for _, frame := range append(frames, finalFrames...) {
					encoded.Write(frame)
				}
				if gotFinish := decodeChatFinishReasonFromSSE(t, encoded.Bytes()); gotFinish != tc.reason {
					t.Fatalf("streamed finish_reason = %q, want %q\nstream=%s", gotFinish, tc.reason, encoded.String())
				}

				if !withContent {
					return
				}
				// DecodeResponseStream -> EncodeResponseStream round-trip preserves SourceStopReason.
				decoded, _, err := engine.DecodeResponseStream(llmprotocol.OpenAIChatV1, payload, llmprotocol.StreamContext{
					Context:     context.Background(),
					PublicModel: "public-model",
				})
				if err != nil {
					t.Fatalf("DecodeResponseStream(%q) error = %v", tc.reason, err)
				}
				if decoded.StopReason != tc.stop || decoded.SourceStopReason != tc.reason {
					t.Fatalf("DecodeResponseStream stop = (%q, source=%q), want (%q, %q)", decoded.StopReason, decoded.SourceStopReason, tc.stop, tc.reason)
				}
				reencodedStream, streamDiagnostics, err := engine.EncodeResponseStream(llmprotocol.OpenAIChatV1, decoded, llmprotocol.StreamContext{
					Context:     context.Background(),
					Source:      llmprotocol.OpenAIChatV1,
					Target:      llmprotocol.OpenAIChatV1,
					PublicModel: "public-model",
				})
				if err != nil {
					t.Fatalf("EncodeResponseStream(%q) error = %v", tc.reason, err)
				}
				assertNoStopReasonDiagnostic(t, streamDiagnostics)
				if gotFinish := decodeChatFinishReasonFromSSE(t, reencodedStream); gotFinish != tc.reason {
					t.Fatalf("EncodeResponseStream finish_reason = %q, want %q\nstream=%s", gotFinish, tc.reason, reencodedStream)
				}
			})
		}
	}
}

func TestChatProviderFinishReasonStreamRepeatAndChangeValidation(t *testing.T) {
	engine := NewBuiltinEngine()

	// Repeating the same provider finish reason on a trailing usage chunk is accepted.
	repeated := strings.Join([]string{
		`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{"role":"assistant","content":"partial"},"finish_reason":null}]}` + "\n\n",
		`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{},"finish_reason":"repetition"}]}` + "\n\n",
		`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{},"finish_reason":"repetition"}],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}}` + "\n\n",
		"data: [DONE]\n\n",
	}, "")
	stream, err := engine.NewStream(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, llmprotocol.StreamContext{Context: context.Background()})
	if err != nil {
		t.Fatal(err)
	}
	if _, _, _, err = stream.Push([]byte(repeated)); err != nil {
		t.Fatalf("repeated provider finish_reason failed: %v", err)
	}
	if _, _, _, err = stream.Finalize(nil); err != nil {
		t.Fatalf("Finalize(repeated) failed: %v", err)
	}

	// Changing between two provider finish reasons that both map to StopUnknown is still rejected.
	changed := strings.Join([]string{
		`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{"role":"assistant","content":"partial"},"finish_reason":null}]}` + "\n\n",
		`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{},"finish_reason":"repetition"}]}` + "\n\n",
		`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{},"finish_reason":"error"}]}` + "\n\n",
		"data: [DONE]\n\n",
	}, "")
	stream, err = engine.NewStream(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, llmprotocol.StreamContext{Context: context.Background()})
	if err != nil {
		t.Fatal(err)
	}
	_, _, _, err = stream.Push([]byte(changed))
	assertProtocolError(t, err, llmprotocol.ErrorUpstreamUnavailable, "stream_finish_reason_changed")

	// Canonical tool-call aliases ("function_call" followed by "tool_calls" on a trailing
	// usage chunk) still agree on StopToolCall and remain accepted.
	canonicalToolAlias := strings.Join([]string{
		`data: {"id":"chatcmpl-tool","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]},"finish_reason":null}]}` + "\n\n",
		`data: {"id":"chatcmpl-tool","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{},"finish_reason":"function_call"}]}` + "\n\n",
		`data: {"id":"chatcmpl-tool","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}}` + "\n\n",
		"data: [DONE]\n\n",
	}, "")
	stream, err = engine.NewStream(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, llmprotocol.StreamContext{Context: context.Background()})
	if err != nil {
		t.Fatal(err)
	}
	if _, _, _, err = stream.Push([]byte(canonicalToolAlias)); err != nil {
		t.Fatalf("canonical function_call/tool_calls repeat failed: %v", err)
	}
	if _, _, _, err = stream.Finalize(nil); err != nil {
		t.Fatalf("Finalize(canonical tool alias repeat) failed: %v", err)
	}
}

func TestChatProviderFinishReasonsCrossProtocolStrictness(t *testing.T) {
	engine := NewBuiltinEngine()

	// model_length maps to StopContextWindow and translates cleanly to Responses and Anthropic.
	t.Run("model_length_cross_protocol", func(t *testing.T) {
		body := chatProviderFinishReply("model_length", "")

		responsesResult, err := engine.TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, body, nil)
		if err != nil {
			t.Fatalf("Chat(model_length) -> Responses buffered failed: %v", err)
		}
		var respWire responsesResponseWire
		if err = json.Unmarshal(responsesResult.Body, &respWire); err != nil {
			t.Fatal(err)
		}
		if respWire.Status != "incomplete" || respWire.IncompleteDetails == nil || respWire.IncompleteDetails.Reason != "max_output_tokens" {
			t.Fatalf("Responses terminal = (status=%q, incomplete=%+v), want incomplete/max_output_tokens", respWire.Status, respWire.IncompleteDetails)
		}

		anthropicResult, err := engine.TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1, body, nil)
		if err != nil {
			t.Fatalf("Chat(model_length) -> Anthropic buffered failed: %v", err)
		}
		var anthWire anthropicResponseWire
		if err = json.Unmarshal(anthropicResult.Body, &anthWire); err != nil {
			t.Fatal(err)
		}
		if anthWire.StopReason == nil || *anthWire.StopReason != "model_context_window_exceeded" {
			t.Fatalf("Anthropic stop_reason = %v, want model_context_window_exceeded", anthWire.StopReason)
		}
	})

	// Unrepresentable provider finish reasons stay rejected when crossing Chat -> Responses.
	for _, reason := range []string{"abort", "repetition", "error", "insufficient_system_resource"} {
		t.Run(reason+"_to_responses_rejected", func(t *testing.T) {
			_, err := engine.TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, chatProviderFinishReply(reason, ""), nil)
			assertProtocolError(t, err, llmprotocol.ErrorUnsupportedFeature, "lossy_translation")

			stream, err := engine.NewStream(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, llmprotocol.StreamContext{Context: context.Background()})
			if err != nil {
				t.Fatal(err)
			}
			_, _, _, pushErr := stream.Push(chatProviderFinishStream(reason, true))
			_, _, _, finErr := stream.Finalize(nil)
			if pushErr != nil {
				assertProtocolError(t, pushErr, llmprotocol.ErrorUnsupportedFeature, "lossy_translation")
			} else {
				assertProtocolError(t, finErr, llmprotocol.ErrorUnsupportedFeature, "lossy_translation")
			}
		})
	}

	// Cross-protocol Responses cancelled -> Chat and Anthropic pause_turn -> Chat stay rejected.
	t.Run("non_chat_sources_to_chat_stay_strict", func(t *testing.T) {
		cancelledResponses := []byte(`{"id":"resp_1","object":"response","model":"m","status":"cancelled","output":[{"type":"message","id":"msg_1","role":"assistant","status":"incomplete","content":[{"type":"output_text","text":"partial"}]}]}`)
		_, err := engine.TranslateResponse(llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIChatV1, cancelledResponses, nil)
		assertProtocolError(t, err, llmprotocol.ErrorUnsupportedFeature, "lossy_translation")

		pausedAnthropic := []byte(`{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"partial"}],"stop_reason":"pause_turn","stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":1}}`)
		_, err = engine.TranslateResponse(llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIChatV1, pausedAnthropic, nil)
		assertProtocolError(t, err, llmprotocol.ErrorUnsupportedFeature, "lossy_translation")

		contextAnthropic := []byte(`{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"partial"}],"stop_reason":"model_context_window_exceeded","stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":1}}`)
		projected, err := engine.TranslateResponse(llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIChatV1, contextAnthropic, nil)
		if err != nil {
			t.Fatalf("Anthropic(model_context_window_exceeded) -> Chat failed: %v", err)
		}
		if _, gotFinish := decodeChatFinishReasonFromBody(t, projected.Body); gotFinish != "length" {
			t.Fatalf("Anthropic context-window finish_reason = %q, want length", gotFinish)
		}
	})

	// Unvalidated or mismatched SourceStopReason does not bypass strict Chat encoding.
	t.Run("unvalidated_or_mismatched_source_stop_not_preserved", func(t *testing.T) {
		base := llmprotocol.Response{
			Generation: 1, ID: "chatcmpl-1", Model: "m",
			Output: []llmprotocol.OutputItem{{ID: "item_1", Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "partial"}}}},
			Usage:  llmprotocol.Usage{State: llmprotocol.UsageUnavailable},
		}
		for _, bad := range []struct {
			stop   llmprotocol.StopReason
			source string
		}{
			{stop: llmprotocol.StopCanceled, source: ""},
			{stop: llmprotocol.StopCanceled, source: "cancelled"},
			{stop: llmprotocol.StopUnknown, source: "future_reason"},
			{stop: llmprotocol.StopUnknown, source: "stop"},
		} {
			resp := base
			resp.StopReason = bad.stop
			resp.SourceStopReason = bad.source
			_, err := engine.EncodeResponse(llmprotocol.OpenAIChatV1, resp, llmprotocol.Envelope{Format: llmprotocol.OpenAIChatV1})
			assertProtocolError(t, err, llmprotocol.ErrorUnsupportedFeature, "lossy_translation")
		}

		// ToolCallStopAtOutputLimit overrides StopReason to StopMaxTokens while keeping SourceStopReason "tool_calls";
		// Chat re-encode must still emit "length", not "tool_calls".
		override := base
		override.StopReason = llmprotocol.StopMaxTokens
		override.SourceStopReason = "tool_calls"
		encoded, err := engine.EncodeResponse(llmprotocol.OpenAIChatV1, override, llmprotocol.Envelope{Format: llmprotocol.OpenAIChatV1})
		if err != nil {
			t.Fatalf("EncodeResponse(StopMaxTokens with tool_calls provenance) error = %v", err)
		}
		if _, gotFinish := decodeChatFinishReasonFromBody(t, encoded.Body); gotFinish != "length" {
			t.Fatalf("overridden stop finish_reason = %q, want length", gotFinish)
		}

		// Legacy finish_reason "function_call" is not a provider extension: when re-encoding
		// a modern tool_calls reply (e.g. after model rewrite or streaming), it must still
		// normalize to "tool_calls".
		legacyToolReply := []byte(`{"id":"chatcmpl-legacy","object":"chat.completion","created":1,"model":"provider-model","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]},"finish_reason":"function_call"}],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}}`)
		rewritten, err := engine.TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, legacyToolReply, func(response *llmprotocol.Response) error {
			response.Model = "public-model"
			return nil
		})
		if err != nil {
			t.Fatalf("TranslateResponse(legacy function_call model rewrite) error = %v", err)
		}
		if _, gotFinish := decodeChatFinishReasonFromBody(t, rewritten.Body); gotFinish != "tool_calls" {
			t.Fatalf("rewritten legacy function_call finish_reason = %q, want tool_calls", gotFinish)
		}

		legacyToolStream := []byte(strings.Join([]string{
			`data: {"id":"chatcmpl-legacy","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]},"finish_reason":null}]}` + "\n\n",
			`data: {"id":"chatcmpl-legacy","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{},"finish_reason":"function_call"}],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}}` + "\n\n",
			"data: [DONE]\n\n",
		}, ""))
		stream, err := engine.NewStream(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, llmprotocol.StreamContext{
			Context:     context.Background(),
			PublicModel: "public-model",
		})
		if err != nil {
			t.Fatal(err)
		}
		frames, _, _, err := stream.Push(legacyToolStream)
		if err != nil {
			t.Fatalf("stream.Push(legacy function_call) error = %v", err)
		}
		finalFrames, _, _, err := stream.Finalize(nil)
		if err != nil {
			t.Fatalf("stream.Finalize(legacy function_call) error = %v", err)
		}
		var streamOut bytes.Buffer
		for _, frame := range frames {
			streamOut.Write(frame)
		}
		for _, frame := range finalFrames {
			streamOut.Write(frame)
		}
		if gotFinish := decodeChatFinishReasonFromSSE(t, streamOut.Bytes()); gotFinish != "tool_calls" {
			t.Fatalf("streamed legacy function_call finish_reason = %q, want tool_calls", gotFinish)
		}
	})
}

func TestChatStreamCutToolCallWithModelLengthPasses(t *testing.T) {
	engine := NewBuiltinEngine()
	makeCutStream := func(reason string) []byte {
		return []byte(strings.Join([]string{
			`data: {"id":"chatcmpl-cut","object":"chat.completion.chunk","created":1,"model":"mistral-large","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{\"city\":\"Par"}}]},"finish_reason":null}]}` + "\n\n",
			fmt.Sprintf(`data: {"id":"chatcmpl-cut","object":"chat.completion.chunk","created":1,"model":"mistral-large","choices":[{"index":0,"delta":{},"finish_reason":%q}],"usage":{"prompt_tokens":5,"completion_tokens":4,"total_tokens":9}}`+"\n\n", reason),
			"data: [DONE]\n\n",
		}, ""))
	}

	payload := makeCutStream("model_length")
	stream, err := engine.NewStream(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, llmprotocol.StreamContext{
		Context: context.Background(),
	})
	if err != nil {
		t.Fatal(err)
	}
	frames, _, _, err := stream.Push(payload)
	if err != nil {
		t.Fatalf("stream.Push(model_length cut tool call) error = %v", err)
	}
	finalFrames, _, _, err := stream.Finalize(nil)
	if err != nil {
		t.Fatalf("stream.Finalize(model_length cut tool call) error = %v", err)
	}
	var encoded bytes.Buffer
	for _, frame := range append(frames, finalFrames...) {
		encoded.Write(frame)
	}
	if gotFinish := decodeChatFinishReasonFromSSE(t, encoded.Bytes()); gotFinish != "model_length" {
		t.Fatalf("cut tool call finish_reason = %q, want model_length\nstream=%s", gotFinish, encoded.String())
	}

	decoded, _, err := engine.DecodeResponseStream(llmprotocol.OpenAIChatV1, payload, llmprotocol.StreamContext{
		Context: context.Background(),
	})
	if err != nil {
		t.Fatalf("DecodeResponseStream(model_length cut tool call) error = %v", err)
	}
	if decoded.StopReason != llmprotocol.StopContextWindow || decoded.SourceStopReason != "model_length" {
		t.Fatalf("decoded stop = (%q, source=%q), want (%q, model_length)", decoded.StopReason, decoded.SourceStopReason, llmprotocol.StopContextWindow)
	}

	// Non-limit provider finish reasons must still reject incomplete streamed tool arguments.
	for _, reason := range []string{"abort", "repetition", "error", "insufficient_system_resource"} {
		t.Run("reject_cut_with_"+reason, func(t *testing.T) {
			_, _, cutErr := engine.DecodeResponseStream(llmprotocol.OpenAIChatV1, makeCutStream(reason), llmprotocol.StreamContext{
				Context: context.Background(),
			})
			assertProtocolError(t, cutErr, llmprotocol.ErrorUpstreamUnavailable, "invalid_stream_tool_arguments")
		})
	}
}

func TestChatProviderFinishReasonsBufferedAlternativesSurviveReencode(t *testing.T) {
	engine := NewBuiltinEngine()

	for _, tc := range []struct {
		name    string
		choices string
		want    []string
	}{
		{
			name: "provider_primary_and_standard_alternative",
			choices: `[
				{"index":0,"message":{"role":"assistant","content":"partial"},"finish_reason":"abort"},
				{"index":1,"message":{"role":"assistant","content":"done"},"finish_reason":"stop"}
			]`,
			want: []string{"abort", "stop"},
		},
		{
			name: "standard_primary_and_provider_alternatives_including_null_content",
			choices: `[
				{"index":0,"message":{"role":"assistant","content":"done"},"finish_reason":"stop"},
				{"index":1,"message":{"role":"assistant","content":null},"finish_reason":"error"},
				{"index":2,"message":{"role":"assistant","content":"partial"},"finish_reason":"model_length"},
				{"index":3,"message":{"role":"assistant","content":null},"finish_reason":"insufficient_system_resource"}
			]`,
			want: []string{"stop", "error", "model_length", "insufficient_system_resource"},
		},
		{
			name: "missing_alternative_falls_back_to_provider_primary",
			choices: `[
				{"index":0,"message":{"role":"assistant","content":"partial"},"finish_reason":"abort"},
				{"index":1,"message":{"role":"assistant","content":"other"},"finish_reason":null},
				{"index":2,"message":{"role":"assistant","content":"cut"},"finish_reason":"length"}
			]`,
			want: []string{"abort", "abort", "length"},
		},
		{
			name: "out_of_order_indexes_keep_provider_reason_with_choice",
			choices: `[
				{"index":1,"message":{"role":"assistant","content":null},"finish_reason":"repetition"},
				{"index":0,"message":{"role":"assistant","content":"done"},"finish_reason":"stop"}
			]`,
			want: []string{"stop", "repetition"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := []byte(`{"id":"chatcmpl-alt","object":"chat.completion","created":1,"model":"provider-model","choices":` + tc.choices + `,"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8,"prompt_cache_hit_tokens":2}}`)
			reencoded, err := engine.TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, body, nil)
			if err != nil {
				t.Fatalf("TranslateResponse(%s) error = %v", tc.name, err)
			}
			assertNoStopReasonDiagnostic(t, reencoded.Diagnostics)
			var wire chatResponseWire
			if err = json.Unmarshal(reencoded.Body, &wire); err != nil {
				t.Fatalf("unmarshal re-encoded body: %v\nbody=%s", err, reencoded.Body)
			}
			if len(wire.Choices) != len(tc.want) {
				t.Fatalf("got %d choices, want %d\nbody=%s", len(wire.Choices), len(tc.want), reencoded.Body)
			}
			for index, want := range tc.want {
				choice := wire.Choices[index]
				if choice.Index != index || choice.FinishReason == nil || *choice.FinishReason != want {
					t.Fatalf("choice %d finish_reason = %v, want %q\nbody=%s", index, choice.FinishReason, want, reencoded.Body)
				}
			}
		})
	}

	t.Run("unvalidated_alternative_source_stop_still_rejected", func(t *testing.T) {
		resp := llmprotocol.Response{
			Generation: 1, ID: "chatcmpl-alt-bad", Model: "m",
			Output: []llmprotocol.OutputItem{{ID: "item_0", Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "done"}}}},
			Alternatives: [][]llmprotocol.OutputItem{
				{{ID: "item_1", Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "partial"}}}},
			},
			StopReason:                   llmprotocol.StopEndTurn,
			SourceStopReason:             "stop",
			AlternativeStopReasons:       []llmprotocol.StopReason{llmprotocol.StopCanceled},
			AlternativeSourceStopReasons: []string{"cancelled"},
			Usage:                        llmprotocol.Usage{State: llmprotocol.UsageUnavailable},
		}
		_, err := engine.EncodeResponse(llmprotocol.OpenAIChatV1, resp, llmprotocol.Envelope{Format: llmprotocol.OpenAIChatV1})
		assertProtocolError(t, err, llmprotocol.ErrorUnsupportedFeature, "lossy_translation")
	})
}
