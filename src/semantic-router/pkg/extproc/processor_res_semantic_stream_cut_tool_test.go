package extproc

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// A call the output limit cut reaches the client as a successful stream, and
// it is never cached: a hit would give another request the cut call.
func TestSemanticStreamKeepsCutToolCallOutOfCache(t *testing.T) {
	chunk := func(delta, finish string) string {
		return `data: {"id":"response_1","model":"source-model","choices":[{"index":0,"delta":` + delta + `,"finish_reason":` + finish + "}]}\n\n"
	}
	call := chunk(`{"role":"assistant","tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{\"city\":"}}]}`, "null")
	ends := map[string]string{
		"cut":      chunk(`{"tool_calls":[{"index":0,"function":{"arguments":"\"Par"}}]}`, `"length"`),
		"complete": chunk(`{"tool_calls":[{"index":0,"function":{"arguments":"\"Paris\"}"}}]}`, `"tool_calls"`),
	}
	for _, client := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIResponsesV1} {
		for name, end := range ends {
			t.Run(string(client)+"_"+name, func(t *testing.T) {
				mockCache, router, decision := statusCacheRouter()
				ctx := withSelectedDecision(&RequestContext{
					RequestID: "req-" + name, UpstreamStatusCode: 200,
					SourceFormat: client, TargetFormat: llmprotocol.OpenAIChatV1,
					RequestModel: "public-model", RequestQuery: "weather",
					SemanticRequest: testNeutralRequest("public-model", "weather"),
					TraceContext:    t.Context(),
				}, decision)
				if err := router.ensureSemanticResponseStream(ctx); err != nil {
					t.Fatal(err)
				}
				pushExtProcStreamFixture(t, ctx, []byte(strings.Join([]string{call, end, "data: [DONE]\n\n"}, "")))
				router.finalizeSemanticStreamingResponse(ctx, nil)
				if ctx.StreamingAborted {
					t.Fatal("the stream did not end as a success")
				}
				if want := name == "complete"; mockCache.addEntryCalled != want {
					t.Fatalf("cache written = %v, want %v", mockCache.addEntryCalled, want)
				}
			})
		}
	}
}

// messagesOpenToolCall is a Messages stream that has reached the middle of a
// call's arguments.
func messagesOpenToolCall() string {
	return messagesEvent("message_start", `{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":1}}}`) +
		messagesEvent("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"save_note","input":{}}}`) +
		messagesEvent("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":""}}`) +
		messagesEvent("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"label\":\"tea\",\"note\":\"par"}}`)
}

func messagesEvent(name, data string) string {
	return "event: " + name + "\ndata: " + data + "\n\n"
}

// chatClientOfMessagesReads is what a Chat client gets when the stream of a
// Messages backend arrives in these reads.
func chatClientOfMessagesReads(t *testing.T, reads ...string) []byte {
	t.Helper()
	ctx := &RequestContext{
		SourceFormat: llmprotocol.OpenAIChatV1, TargetFormat: llmprotocol.AnthropicMessagesV1,
		RequestModel: "public-model", TraceContext: t.Context(),
	}
	return []byte(answerMessagesTurn(t, &OpenAIRouter{}, ctx, "text/event-stream", reads...))
}

// A Chat client that joins the argument deltas of a cut Messages stream must get
// the call as the Router closed it, then the length stop and [DONE]. See #7232.
func TestChatClientGetsTheClosedToolCallWhenAMessagesStreamIsCut(t *testing.T) {
	// The backend closes the stream: no content_block_stop, no message_stop.
	body := chatClientOfMessagesReads(t, messagesOpenToolCall(), "")

	want := []joinedChatToolCall{{"toolu_1", "function", "save_note", `{"label":"tea"}`}}
	if got := joinChatStreamToolCalls(t, body); !slices.Equal(got, want) {
		t.Fatalf("joined tool calls = %+v, want %+v:\n%s", got, want, body)
	}
	if !bytes.Contains(body, []byte(`"finish_reason":"length"`)) || !bytes.HasSuffix(body, []byte("data: [DONE]\n\n")) {
		t.Fatalf("the stream does not end with the length stop and [DONE]:\n%s", body)
	}
}

// A Messages stream that fails inside a call's arguments gives a Chat client the
// fragments the backend sent and then the error, wherever the network splits it.
func TestChatClientGetsTheToolCallBeforeAMessagesStreamError(t *testing.T) {
	for _, failure := range []struct{ name, events, code string }{
		{
			"the backend reports an error",
			messagesEvent("error", `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`),
			"overloaded_error",
		},
		{
			// The Router closes the call as it ends this stream, unless a read
			// stops inside the event after the broken one.
			"the Router can't read an event",
			messagesEvent("content_block_delta", `{"type":`) + messagesEvent("ping", `{"type":"ping"}`),
			"invalid_upstream_json",
		},
	} {
		t.Run(failure.name, func(t *testing.T) {
			stream := messagesOpenToolCall() + failure.events
			body := chatClientOfMessagesReads(t, stream, "")

			want := []joinedChatToolCall{{"toolu_1", "function", "save_note", `{"label":"tea","note":"par`}}
			if got := joinChatStreamToolCalls(t, body); !slices.Equal(got, want) {
				t.Fatalf("joined tool calls = %+v, want %+v:\n%s", got, want, body)
			}
			chunks := chatStreamChunks(t, body)
			if failed, _ := chunks[len(chunks)-1]["error"].(map[string]interface{}); failed["code"] != failure.code {
				t.Fatalf("the stream does not end with the error %s:\n%s", failure.code, body)
			}
			for at := 1; at < len(stream); at++ {
				if got := chatClientOfMessagesReads(t, stream[:at], stream[at:]); !bytes.Equal(got, body) {
					t.Fatalf("split at byte %d, the client gets\n%s\nwant\n%s", at, got, body)
				}
			}
		})
	}
}

// A decoder copies a provider frame's code, message and parameter verbatim, and
// they can echo request content, so a provider-framed failure contributes only
// its category — even when it names a code the Router also authors.
func TestStreamFailureSummaryKeepsProviderTextOut(t *testing.T) {
	const providerText = "the user's secret file is /etc/passwd"
	for _, providerCode := range []string{"PRIVATE_REQUEST_CANARY", "stream_incomplete"} {
		failed := &llmprotocol.ProtocolError{
			Category:       llmprotocol.ErrorUpstreamUnavailable,
			Code:           providerCode,
			Message:        providerText,
			Cause:          fmt.Errorf("%s", providerText),
			ProviderFramed: true,
		}
		state := &semanticResponseStreamState{failed: failed}
		_, err := state.response()
		if err == nil {
			t.Fatal("a failed stream assembled a response")
		}
		if !strings.Contains(err.Error(), "category=upstream_unavailable") {
			t.Fatalf("the summary lost the category: %s", err.Error())
		}
		if strings.Contains(err.Error(), providerText) || strings.Contains(err.Error(), providerCode) {
			t.Fatalf("the summary retained provider text for %q: %s", providerCode, err.Error())
		}
	}
}

// A code the Router authored stays in the log with its diagnostic cause.
func TestStreamFailureSummaryNamesARouterDiagnosticCode(t *testing.T) {
	failed := llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "invalid_stream_tool_arguments",
		"upstream streamed tool arguments are not a JSON object",
		llmprotocol.ErrorDiagnostic("arguments length 15, shape plain text"))
	state := &semanticResponseStreamState{failed: failed}
	_, err := state.response()
	if err == nil {
		t.Fatal("a failed stream assembled a response")
	}
	for _, want := range []string{"category=upstream_unavailable", "code=invalid_stream_tool_arguments", "shape plain text"} {
		if !strings.Contains(err.Error(), want) {
			t.Fatalf("the summary lost %q: %s", want, err.Error())
		}
	}
}

// A parser error's text can name provider fields, so only a Router-authored
// ErrorDiagnostic is printed from the cause chain.
func TestStreamFailureSummaryKeepsProviderParserTextOut(t *testing.T) {
	const providerField = "PRIVATE_FIELD_CANARY"
	failed := llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "invalid_upstream_json",
		"upstream response JSON is invalid",
		fmt.Errorf("non-canonical JSON field: unknown field %q", providerField))
	state := &semanticResponseStreamState{failed: failed}
	_, err := state.response()
	if err == nil {
		t.Fatal("a failed stream assembled a response")
	}
	if !strings.Contains(err.Error(), "code=invalid_upstream_json") {
		t.Fatalf("the summary lost the Router code: %s", err.Error())
	}
	if strings.Contains(err.Error(), providerField) {
		t.Fatalf("the summary retained provider parser text: %s", err.Error())
	}
}

// A duplicate field name the provider chose reaches the codec's cause; the
// reconstruction-skipped summary still names only the Router diagnostic.
func TestStreamFailureSummaryKeepsADuplicateFieldNameOut(t *testing.T) {
	const canary = "PRIVATE_REQUEST_CANARY"
	payload := "data: {\"id\":\"response_1\",\"object\":\"chat.completion.chunk\",\"model\":\"source-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n" +
		"data: {\"" + canary + "\":1,\"" + canary + "\":2}\n\n"
	stream, err := protocolcodec.NewBuiltinEngine().NewStream(
		llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1,
		llmprotocol.StreamContext{Context: context.Background(), PublicModel: "public-model"},
	)
	if err != nil {
		t.Fatal(err)
	}
	_, _, _, pushErr := stream.Push([]byte(payload))
	var failed *llmprotocol.ProtocolError
	if !errors.As(pushErr, &failed) {
		t.Fatalf("duplicate provider field = %v, want a protocol error", pushErr)
	}
	state := &semanticResponseStreamState{failed: failed}
	_, err = state.response()
	if err == nil {
		t.Fatal("a failed stream assembled a response")
	}
	if !strings.Contains(err.Error(), "code=upstream_duplicate_json_field") {
		t.Fatalf("the summary lost the Router code: %s", err.Error())
	}
	if strings.Contains(err.Error(), canary) {
		t.Fatalf("the summary retained the provider field name: %s", err.Error())
	}
}
