package protocolcodec

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// These tests cover the tool events that chatStreamEncoder.holdsToolArguments
// keeps back.

func TestChatClientJoinsTheClosedCallWhenAResponsesStreamIsCut(t *testing.T) {
	cut, _, found := strings.Cut(responsesToolDeltaStream([]string{cutArguments}), "event: response.function_call_arguments.done")
	if !found {
		t.Fatal("the backend stream has no arguments.done event")
	}
	frames := streamClientFrames(t, llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIChatV1, []byte(cut))
	wire := bytes.Join(frames, nil)
	if joined, _ := clientToolArguments(t, llmprotocol.OpenAIChatV1, frames); joined != cutMembers {
		t.Errorf("the client joins %q, want %q:\n%s", joined, cutMembers, wire)
	}
	if !bytes.Contains(wire, []byte(`"finish_reason":"length"`)) || !bytes.HasSuffix(wire, []byte("data: [DONE]\n\n")) {
		t.Errorf("the stream did not end with the length stop and [DONE]:\n%s", wire)
	}
}

// chatToolDeltas writes each frame as "index id name arguments" when it carries
// a tool call, and as "error" when it carries one.
func chatToolDeltas(t *testing.T, frames [][]byte) []string {
	t.Helper()
	var deltas []string
	for _, data := range sseData(t, bytes.Join(frames, nil)) {
		var chunk chatChunkWire
		if err := json.Unmarshal(data, &chunk); err != nil {
			t.Fatal(err)
		}
		if chunk.Error != nil {
			deltas = append(deltas, "error")
		}
		for _, choice := range chunk.Choices {
			for _, call := range choice.Delta.ToolCalls {
				name, arguments := call.Function.Name, call.Function.Arguments
				if call.Custom != nil {
					name, arguments = call.Custom.Name, call.Custom.Input
				}
				deltas = append(deltas, fmt.Sprintf("%d %s %s %s", call.Index, call.ID, name, arguments))
			}
		}
	}
	return deltas
}

func newTranslatingChatEncoder() llmprotocol.StreamEncoder {
	return OpenAIChatCodec{}.NewEncoder(llmprotocol.StreamContext{
		Source: llmprotocol.OpenAIResponsesV1, Target: llmprotocol.OpenAIChatV1, PublicModel: "public-model", ResponseID: "response_1",
	}, llmprotocol.DefaultPolicy())
}

func TestChatEncoderSendsHeldToolCallsInOrder(t *testing.T) {
	start := func(item int, id string, kind llmprotocol.ToolKind) llmprotocol.Event {
		return llmprotocol.Event{
			Type: llmprotocol.EventOutputItemStarted, ItemIndex: item, ItemID: "item_" + id,
			ToolCall: &llmprotocol.ToolCall{ID: id, Name: "shell", Kind: kind, KindKnown: true},
		}
	}
	tool := func(eventType llmprotocol.EventType, item int, arguments string) llmprotocol.Event {
		return llmprotocol.Event{Type: eventType, ItemIndex: item, ToolCall: &llmprotocol.ToolCall{Arguments: arguments}}
	}
	const delta, completed = llmprotocol.EventToolCallDelta, llmprotocol.EventOutputItemCompleted
	failed := llmprotocol.Event{
		Type: llmprotocol.EventResponseFailed, StopReason: llmprotocol.StopError,
		Error: llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "stream_incomplete", "cut", nil),
	}
	ended := llmprotocol.Event{Type: llmprotocol.EventResponseCompleted, StopReason: llmprotocol.StopMaxTokens}
	type step struct {
		event llmprotocol.Event
		sent  []string
	}
	for _, test := range []struct {
		name  string
		steps []step
	}{
		{"a finished call goes out as the backend split it", []step{
			{start(0, "a", ""), nil},
			{tool(delta, 0, `{"x":`), nil},
			{tool(delta, 0, `1}`), nil},
			{tool(completed, 0, `{"x":1}`), []string{`0 a shell {"x":`, `0   1}`}},
		}},
		{"a call waits for an earlier one that is still open", []step{
			{start(0, "a", ""), nil},
			{start(1, "b", ""), nil},
			{tool(delta, 0, `{"x":`), nil},
			{tool(delta, 1, ""), nil},
			{tool(completed, 1, `{"y":2}`), nil},
			{tool(delta, 0, `1}`), nil},
			{tool(completed, 0, `{"x":1}`), []string{`0 a shell {"x":`, `1 b shell `, `1   {"y":2}`, `0   1}`}},
		}},
		{"a closed call takes the place of its own fragments", []step{
			{start(0, "a", ""), nil},
			{start(1, "b", ""), nil},
			{tool(delta, 0, `{"x":1,`), nil},
			{tool(delta, 1, `{"y":2}`), nil},
			{tool(delta, 0, `"z":"cu`), nil},
			{tool(completed, 1, `{"y":2}`), nil},
			{tool(completed, 0, `{"x":1}`), nil},
			{ended, []string{`0 a shell {"x":1}`, `1 b shell {"y":2}`}},
		}},
		{"a custom tool's input waits for an earlier call that is still open", []step{
			{start(0, "a", ""), nil},
			{start(1, "b", llmprotocol.ToolKindCustom), nil},
			{tool(delta, 0, `{"x":`), nil},
			{tool(delta, 1, "ls"), nil},
			{tool(delta, 0, `1}`), nil},
			{tool(completed, 0, `{"x":1}`), []string{`0 a shell {"x":`, `1 b shell ls`, `0   1}`}},
			{tool(delta, 1, " -la"), []string{`1    -la`}},
			{tool(completed, 1, "ls -la"), nil},
		}},
		{"a failed stream sends the fragments before its error", []step{
			{start(0, "a", ""), nil},
			{tool(delta, 0, "not json"), nil},
			{failed, []string{"0 a shell not json", "error"}},
		}},
		{"a custom tool's input is neither held nor sent twice", []step{
			{start(0, "a", llmprotocol.ToolKindCustom), nil},
			{tool(delta, 0, `{"x":1,"z":"cu`), []string{`0 a shell {"x":1,"z":"cu`}},
			{tool(completed, 0, `{"x":1}`), nil},
		}},
	} {
		t.Run(test.name, func(t *testing.T) {
			encoder := newTranslatingChatEncoder()
			started := llmprotocol.Event{Type: llmprotocol.EventResponseStarted, ResponseID: "response_1"}
			for index, step := range append([]step{{started, nil}}, test.steps...) {
				frames, _, err := encoder.Push(step.event)
				if err != nil {
					t.Fatalf("step %d: %v", index, err)
				}
				if sent := chatToolDeltas(t, frames); !slices.Equal(sent, step.sent) {
					t.Errorf("step %d (%s) sent %q, want %q", index, step.event.Type, sent, step.sent)
				}
			}
		})
	}
}

// The engine finalizes the encoder with the error when the Router ends the
// stream itself, also after the decoder closed the call that was open.
func TestChatEncoderFinalizeSendsTheFragmentsOfAClosedCall(t *testing.T) {
	encoder := newTranslatingChatEncoder()
	for _, event := range []llmprotocol.Event{
		{Type: llmprotocol.EventResponseStarted, ResponseID: "response_1"},
		{Type: llmprotocol.EventOutputItemStarted, ItemID: "item_a", ToolCall: &llmprotocol.ToolCall{ID: "a", Name: "shell"}},
		{Type: llmprotocol.EventToolCallDelta, ToolCall: &llmprotocol.ToolCall{Arguments: `{"x":1,"y`}},
		{Type: llmprotocol.EventOutputItemCompleted, ToolCall: &llmprotocol.ToolCall{Arguments: `{"x":1}`}},
	} {
		if _, _, err := encoder.Push(event); err != nil {
			t.Fatal(err)
		}
	}
	frames, _, err := encoder.Finalize(errors.New("broken"))
	if err != nil {
		t.Fatal(err)
	}
	if sent := chatToolDeltas(t, frames); !slices.Equal(sent, []string{`0 a shell {"x":1,"y`, "error"}) {
		t.Fatalf("finalize sent %q", sent)
	}
}
