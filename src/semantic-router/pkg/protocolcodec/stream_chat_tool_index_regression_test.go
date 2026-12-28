package protocolcodec

import (
	"bytes"
	"context"
	"encoding/json"
	"maps"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// assignedToolIndexes decodes one Chat chunk and returns the position the
// assigner gave each call, keyed by call ID.
func assignedToolIndexes(t *testing.T, assigner *chatToolIndexAssigner, frame string) map[string]int {
	t.Helper()
	var chunk chatChunkWire
	if err := json.Unmarshal([]byte(frame), &chunk); err != nil {
		t.Fatal(err)
	}
	assigner.assign([]byte(frame), chunk.Choices)
	got := make(map[string]int)
	for _, choice := range chunk.Choices {
		for _, call := range choice.Delta.ToolCalls {
			got[call.ID] = call.Index
		}
	}
	return got
}

func chatToolFrame(calls string) string {
	return `{"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"tool_calls":[` +
		calls + `]},"finish_reason":null}]}`
}

// A name and an ID that arrive in separate, index-less chunks are one call.
func TestChatToolIndexBindsLateIDToTheLatestNamedCall(t *testing.T) {
	var assigner chatToolIndexAssigner
	if got := assignedToolIndexes(t, &assigner, chatToolFrame(`{"function":{"name":"get_weather","arguments":"{\"city\":"}}`)); got[""] != 0 {
		t.Fatalf("name-only fragment got position %d, want 0", got[""])
	}
	if got := assignedToolIndexes(t, &assigner, chatToolFrame(`{"id":"call_a","function":{"arguments":"\"Paris\"}"}}`)); got["call_a"] != 0 {
		t.Fatalf("late ID got position %d, want the named call's 0", got["call_a"])
	}
	if got := assignedToolIndexes(t, &assigner, chatToolFrame(`{"id":"call_b","function":{"name":"get_time","arguments":"{}"}}`)); got["call_b"] != 1 {
		t.Fatalf("a second call with its own ID got position %d, want 1", got["call_b"])
	}
}

// Both array orders of an index-less call beside an explicit index keep the
// explicit index, and the index-less call takes the next free position.
func TestChatToolIndexReservesExplicitIndexesInEitherOrder(t *testing.T) {
	implied := `{"id":"call_b","type":"function","function":{"name":"g","arguments":"{}"}}`
	explicit := `{"index":0,"id":"call_a","type":"function","function":{"name":"f","arguments":"{}"}}`
	for _, order := range []struct{ name, calls string }{
		{"index-less first", implied + "," + explicit},
		{"explicit first", explicit + "," + implied},
	} {
		t.Run(order.name, func(t *testing.T) {
			var assigner chatToolIndexAssigner
			got := assignedToolIndexes(t, &assigner, chatToolFrame(order.calls))
			if got["call_a"] != 0 || got["call_b"] != 1 {
				t.Fatalf("positions = %v, want call_a=0 and call_b=1", got)
			}
		})
	}
}

// An index-less first fragment with no name beside an explicit index: 0 must
// not take position 0 when no call has been seen yet.
func TestChatToolIndexFirstFragmentAvoidsExplicitIndex(t *testing.T) {
	var assigner chatToolIndexAssigner
	got := assignedToolIndexes(t, &assigner, chatToolFrame(
		`{"function":{"arguments":"{}"}},{"index":0,"id":"call_a","type":"function","function":{"name":"f","arguments":"{}"}}`))
	if got[""] == 0 {
		t.Fatalf("index-less fragment took the explicit index 0: %v", got)
	}
}

// Two-chunk streams: name first, ID second, for Responses clients. The stream
// must not fail at completion.
func TestChatStreamNameThenIDInSeparateChunksIsOneCall(t *testing.T) {
	finish := `data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}` + "\n\ndata: [DONE]\n\n"
	body := "data: " + chatToolFrame(`{"function":{"name":"get_weather","arguments":"{\"city\":"}}`) + "\n\n" +
		"data: " + chatToolFrame(`{"id":"call_a","function":{"arguments":"\"Paris\"}"}}`) + "\n\n" + finish
	stream, err := NewBuiltinEngine().NewStream(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, llmprotocol.StreamContext{
		Context: context.Background(), PublicModel: "routed",
	})
	if err != nil {
		t.Fatal(err)
	}
	frames, _, _, pushErr := stream.Push([]byte(body))
	if pushErr != nil {
		t.Fatalf("Push() error = %v", pushErr)
	}
	end, _, _, endErr := stream.Finalize(nil)
	if endErr != nil {
		t.Fatalf("Finalize() error = %v", endErr)
	}
	out := string(bytes.Join(append(frames, end...), nil))
	if bytes.Count([]byte(out), []byte(`"call_id":"call_a"`)) < 2 {
		t.Fatalf("call_a was not carried by one call:\n%s", out)
	}
}

// Each parallel call may send its name and its ID in separate index-less
// chunks. A new name after a named call starts the next call: a call's name
// never changes, so the fragment cannot continue the call before it.
func TestChatToolIndexNameThenIDForEachParallelCall(t *testing.T) {
	var assigner chatToolIndexAssigner
	for _, step := range []struct {
		frame, id string
		want      int
	}{
		{`{"type":"function","function":{"name":"f","arguments":"{}"}}`, "", 0},
		{`{"id":"call_a"}`, "call_a", 0},
		{`{"type":"function","function":{"name":"g","arguments":"{}"}}`, "", 1},
		{`{"id":"call_b"}`, "call_b", 1},
	} {
		if got := assignedToolIndexes(t, &assigner, chatToolFrame(step.frame)); got[step.id] != step.want {
			t.Fatalf("%s got position %d, want %d", step.frame, got[step.id], step.want)
		}
	}
	finish := `data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}` + "\n\ndata: [DONE]\n\n"
	body := ""
	for _, call := range []string{
		`{"type":"function","function":{"name":"f","arguments":"{}"}}`, `{"id":"call_a"}`,
		`{"type":"function","function":{"name":"g","arguments":"{}"}}`, `{"id":"call_b"}`,
	} {
		body += "data: " + chatToolFrame(call) + "\n\n"
	}
	for _, target := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1} {
		stream, err := NewBuiltinEngine().NewStream(llmprotocol.OpenAIChatV1, target, llmprotocol.StreamContext{
			Context: context.Background(), PublicModel: "routed",
		})
		if err != nil {
			t.Fatal(err)
		}
		frames, _, _, pushErr := stream.Push([]byte(body + finish))
		if pushErr != nil {
			t.Fatalf("%s: Push() error = %v", target, pushErr)
		}
		end, _, _, endErr := stream.Finalize(nil)
		if endErr != nil {
			t.Fatalf("%s: Finalize() error = %v", target, endErr)
		}
		out := bytes.Join(append(frames, end...), nil)
		if !bytes.Contains(out, []byte(`"name":"f"`)) || !bytes.Contains(out, []byte(`"name":"g"`)) {
			t.Fatalf("%s: output lacks one of the two calls:\n%s", target, out)
		}
	}
}

// streamedResponsesToolCalls streams index-less Chat frames to a Responses
// client and returns each finished function call as "name arguments", keyed by
// call ID.
func streamedResponsesToolCalls(t *testing.T, frames ...string) map[string]string {
	t.Helper()
	body := ""
	for _, frame := range frames {
		body += "data: " + chatToolFrame(frame) + "\n\n"
	}
	body += `data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}` + "\n\ndata: [DONE]\n\n"
	stream, err := NewBuiltinEngine().NewStream(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, llmprotocol.StreamContext{
		Context: context.Background(), PublicModel: "routed",
	})
	if err != nil {
		t.Fatal(err)
	}
	out, _, _, pushErr := stream.Push([]byte(body))
	if pushErr != nil {
		t.Fatalf("Push() error = %v", pushErr)
	}
	end, _, _, endErr := stream.Finalize(nil)
	if endErr != nil {
		t.Fatalf("Finalize() error = %v", endErr)
	}
	calls := make(map[string]string)
	for _, line := range bytes.Split(bytes.Join(append(out, end...), nil), []byte("\n")) {
		data, found := bytes.CutPrefix(line, []byte("data: "))
		if !found {
			continue
		}
		var event struct {
			Type string `json:"type"`
			Item struct {
				Type      string `json:"type"`
				CallID    string `json:"call_id"`
				Name      string `json:"name"`
				Arguments string `json:"arguments"`
			} `json:"item"`
		}
		if json.Unmarshal(data, &event) == nil && event.Type == "response.output_item.done" && event.Item.Type == "function_call" {
			calls[event.Item.CallID] = event.Item.Name + " " + event.Item.Arguments
		}
	}
	return calls
}

// A late ID completes the call still waiting for it, not whichever call came
// last, and never a call with a different name.
func TestChatToolIndexLateIDCompletesThePendingCall(t *testing.T) {
	want := map[string]string{"call_f": `f {"a":1}`, "call_g": "g {}"}
	for _, tc := range []struct {
		name   string
		frames []string
	}{
		{"name-only f before g at explicit index 0", []string{
			`{"type":"function","function":{"name":"f","arguments":"{\"a\":1}"}},{"index":0,"id":"call_g","type":"function","function":{"name":"g","arguments":"{}"}}`,
			`{"id":"call_f"}`,
		}},
		{"g at explicit index 0 before name-only f", []string{
			`{"index":0,"id":"call_g","type":"function","function":{"name":"g","arguments":"{}"}},{"type":"function","function":{"name":"f","arguments":"{\"a\":1}"}}`,
			`{"id":"call_f"}`,
		}},
		{"index-less g with its own ID between f's name and ID", []string{
			`{"type":"function","function":{"name":"f","arguments":"{\"a\":1}"}}`,
			`{"id":"call_g","type":"function","function":{"name":"g","arguments":"{}"}}`,
			`{"id":"call_f"}`,
		}},
		{"both names before both IDs", []string{
			`{"type":"function","function":{"name":"f","arguments":"{\"a\":1}"}}`,
			`{"type":"function","function":{"name":"g","arguments":"{}"}}`,
			`{"id":"call_f"}`,
			`{"id":"call_g"}`,
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := streamedResponsesToolCalls(t, tc.frames...); !maps.Equal(got, want) {
				t.Fatalf("calls = %v, want %v", got, want)
			}
		})
	}
}

// Two calls of the same tool, each sending its name and its ID in separate
// index-less chunks, stay two calls with their own arguments.
func TestChatToolIndexSameToolNameThenIDTwice(t *testing.T) {
	got := streamedResponsesToolCalls(t,
		`{"type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}`,
		`{"id":"call_a"}`,
		`{"type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Tokyo\"}"}}`,
		`{"id":"call_b"}`,
	)
	want := map[string]string{"call_a": `get_weather {"city":"Paris"}`, "call_b": `get_weather {"city":"Tokyo"}`}
	if !maps.Equal(got, want) {
		t.Fatalf("calls = %v, want %v", got, want)
	}
}
