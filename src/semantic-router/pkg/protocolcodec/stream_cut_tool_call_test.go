package protocolcodec

import (
	"bytes"
	"context"
	"encoding/json"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func chatToolDeltaFrame(arguments string, identity bool) []byte {
	function := map[string]any{"arguments": arguments}
	delta := map[string]any{}
	if identity {
		function["name"] = "shell"
		delta["role"] = "assistant"
	}
	call := map[string]any{"index": 0, "function": function}
	if identity {
		call["id"] = "call_1"
		call["type"] = "function"
	}
	delta["tool_calls"] = []map[string]any{call}
	frame, err := json.Marshal(map[string]any{
		"id":      "response_1",
		"model":   "source-model",
		"choices": []map[string]any{{"index": 0, "delta": delta, "finish_reason": nil}},
	})
	if err != nil {
		panic(err)
	}
	return []byte("data: " + string(frame) + "\n\n")
}

// A stream can end inside a tool call: no finish reason, no [DONE], and
// arguments that stop anywhere. Nobody but the model knows what it left out,
// so the client gets the stream's failure in its own protocol. A call closed in
// the model's place would be run without the members that are missing.
func TestAStreamThatEndsInsideAToolCallFails(t *testing.T) {
	for name, arguments := range map[string]string{
		"after a member": `{"command":"rm -r build","dry_run":`,
		"in a string":    `{"command":"rm -r bui`,
		"before any":     `{`,
		"after them all": `{"command":"rm -r build"}`,
		"not an object":  `rm -r`,
	} {
		for _, target := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIResponsesV1} {
			t.Run(name+"/"+string(target), func(t *testing.T) {
				stream, err := NewBuiltinEngine().NewStream(llmprotocol.OpenAIChatV1, target, llmprotocol.StreamContext{
					Context: context.Background(), PublicModel: "public-model", ProviderModel: "source-model",
				})
				if err != nil {
					t.Fatal(err)
				}
				if _, _, _, err = stream.Push(chatToolDeltaFrame(arguments, true)); err != nil {
					t.Fatal(err)
				}
				frames, events, diagnostics, err := stream.Finalize(nil)
				if err != nil {
					t.Fatal(err)
				}
				if len(events) != 1 || events[0].Type != llmprotocol.EventResponseFailed || events[0].Error == nil || events[0].Error.Code != "stream_incomplete" || len(diagnostics) != 0 {
					t.Fatalf("events = %+v, diagnostics = %+v, want only the failure", events, diagnostics)
				}
				wire := bytes.Join(frames, nil)
				assertStreamHasNoSuccessTerminal(t, wire)
				if !bytes.Contains(wire, []byte(`"error"`)) || bytes.Contains(wire, []byte(`"length"`)) || bytes.Contains(wire, []byte("max_")) ||
					bytes.Contains(wire, []byte(`"status":"completed"`)) || bytes.Contains(wire, []byte("content_block_stop")) {
					t.Fatalf("the cut call passes for a whole one: %s", wire)
				}
			})
		}
	}
}

// The public filter sends a call's fragments on as they come, and at a stream's
// end adds nothing to them.
func TestChatPublicStreamFilterPassesToolCallFragmentsOn(t *testing.T) {
	filter := NewChatPublicStreamFilter(1<<20, false)
	for _, fragment := range [][]byte{chatToolDeltaFrame(`{"command":`, true), chatToolDeltaFrame(` "echo`, false)} {
		if out, err := filter.Push(fragment); err != nil || !bytes.Equal(out, fragment) {
			t.Fatalf("Push = %q, %v, want the fragment %q", out, err, fragment)
		}
	}
	if out, err := filter.Finalize(); err != nil || len(out) != 0 {
		t.Fatalf("Finalize = %q, %v, want nothing", out, err)
	}
}
