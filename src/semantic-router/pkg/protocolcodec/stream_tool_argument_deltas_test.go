package protocolcodec

import (
	"context"
	"encoding/json"
	"strconv"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

const toolDeltaArguments = `{"cmd": "ls -la", "workdir": "/tmp"}`

func anthropicToolDeltaStream(emptyFirst bool, parts []string) string {
	var out strings.Builder
	frame := func(event, data string) { out.WriteString("event: " + event + "\ndata: " + data + "\n\n") }
	frame("message_start", `{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"m",`+
		`"content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":4,"output_tokens":0}}}`)
	frame("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"call_1",`+
		`"name":"shell","input":{}}}`)
	if emptyFirst {
		parts = append([]string{""}, parts...)
	}
	for _, part := range parts {
		quoted, _ := json.Marshal(part)
		frame("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":`+
			string(quoted)+`}}`)
	}
	frame("content_block_stop", `{"type":"content_block_stop","index":0}`)
	frame("message_delta", `{"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":3}}`)
	frame("message_stop", `{"type":"message_stop"}`)
	return out.String()
}

func chatToolDeltaStream(parts []string) string {
	var out strings.Builder
	for i, part := range parts {
		quoted, _ := json.Marshal(part)
		call := `{"index":0,"function":{"arguments":` + string(quoted) + `}}`
		if i == 0 {
			call = `{"index":0,"id":"call_1","type":"function","function":{"name":"shell","arguments":` + string(quoted) + `}}`
		}
		finish := "null"
		if i == len(parts)-1 {
			finish = `"tool_calls"`
		}
		out.WriteString(`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,` +
			`"delta":{"role":"assistant","tool_calls":[` + call + `]},"finish_reason":` + finish + "}]}\n\n")
	}
	out.WriteString(`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"m","choices":[],` +
		`"usage":{"prompt_tokens":4,"completion_tokens":3,"total_tokens":7}}` + "\n\ndata: [DONE]\n\n")
	return out.String()
}

func responsesToolDeltaStream(parts []string) string {
	var out strings.Builder
	sequence := 0
	frame := func(event, fields string) {
		out.WriteString("event: " + event + "\ndata: " + `{"type":"` + event + `","sequence_number":` + strconv.Itoa(sequence) + "," + fields + "}\n\n")
		sequence++
	}
	all, _ := json.Marshal(strings.Join(parts, ""))
	item := `{"type":"function_call","id":"item_1","call_id":"call_1","name":"shell","arguments":` + string(all) + `,"status":"completed"}`
	frame("response.created", `"response":{"id":"resp_1","object":"response","created_at":1,"model":"m","status":"in_progress","output":[]}`)
	frame("response.output_item.added", `"output_index":0,"item":{"type":"function_call","id":"item_1","call_id":"call_1","name":"shell","arguments":""}`)
	for _, part := range parts {
		quoted, _ := json.Marshal(part)
		frame("response.function_call_arguments.delta", `"output_index":0,"item_id":"item_1","delta":`+string(quoted))
	}
	frame("response.function_call_arguments.done", `"output_index":0,"item_id":"item_1","name":"shell","arguments":`+string(all))
	frame("response.output_item.done", `"output_index":0,"item":`+item)
	frame("response.completed", `"response":{"id":"resp_1","object":"response","created_at":1,"model":"m","status":"completed","output":[`+
		item+`],"usage":{"input_tokens":4,"output_tokens":3,"total_tokens":7}}`)
	return out.String()
}

// clientToolArguments reads a translated stream as its client would: the argument deltas it concatenates, and the
// arguments its stream finishes with where the protocol states them (Responses' done event and item).
func clientToolArguments(t *testing.T, target llmprotocol.WireFormat, frames [][]byte) (deltas string, finals []string) {
	t.Helper()
	framer := newSSEFramer(8 << 20)
	var all strings.Builder
	for _, wireFrame := range frames {
		parsedFrames, err := framer.Push(wireFrame)
		if err != nil {
			t.Fatal(err)
		}
		for _, frame := range parsedFrames {
			parsed, err := parseSSEFrame(frame, 8<<20)
			if err != nil {
				t.Fatal(err)
			}
			if !json.Valid(parsed.Data) {
				continue
			}
			var event struct {
				Type      string `json:"type"`
				Delta     json.RawMessage
				Arguments string                     `json:"arguments"`
				Item      struct{ Arguments string } `json:"item"`
				Choices   []struct {
					Delta struct {
						ToolCalls []struct {
							Function struct{ Arguments string } `json:"function"`
						} `json:"tool_calls"`
					} `json:"delta"`
				} `json:"choices"`
			}
			if err := json.Unmarshal(parsed.Data, &event); err != nil {
				t.Fatal(err)
			}
			switch target {
			case llmprotocol.OpenAIResponsesV1:
				switch event.Type {
				case "response.function_call_arguments.delta":
					var delta string
					_ = json.Unmarshal(event.Delta, &delta)
					all.WriteString(delta)
				case "response.function_call_arguments.done":
					finals = append(finals, event.Arguments)
				case "response.output_item.done":
					finals = append(finals, event.Item.Arguments)
				}
			case llmprotocol.OpenAIChatV1:
				for _, choice := range event.Choices {
					for _, call := range choice.Delta.ToolCalls {
						all.WriteString(call.Function.Arguments)
					}
				}
			case llmprotocol.AnthropicMessagesV1:
				var delta struct {
					Type        string `json:"type"`
					PartialJSON string `json:"partial_json"`
				}
				if event.Type == "content_block_delta" && json.Unmarshal(event.Delta, &delta) == nil && delta.Type == "input_json_delta" {
					all.WriteString(delta.PartialJSON)
				}
			}
		}
	}
	return all.String(), finals
}

// A Claude tool call with no arguments still reaches a Responses client as {}, once the call completes.
func TestAClaudeToolCallWithNoArgumentsStreamsAnEmptyObject(t *testing.T) {
	for _, emptyFirst := range []bool{false, true} {
		stream, err := NewBuiltinEngine().NewStream(llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIResponsesV1,
			llmprotocol.StreamContext{Context: context.Background(), PublicModel: "m"})
		if err != nil {
			t.Fatal(err)
		}
		frames, _, _, err := stream.Push([]byte(anthropicToolDeltaStream(emptyFirst, nil)))
		if err == nil {
			var final [][]byte
			final, _, _, err = stream.Finalize(nil)
			frames = append(frames, final...)
		}
		if err != nil {
			t.Fatal(err)
		}
		deltas, finals := clientToolArguments(t, llmprotocol.OpenAIResponsesV1, frames)
		if deltas != "{}" || len(finals) != 2 || finals[0] != "{}" || finals[1] != "{}" {
			t.Fatalf("empty first delta %v: deltas %q, finishes with %q", emptyFirst, deltas, finals)
		}
	}
}

// A streamed tool call's argument deltas, as each client protocol receives them, add up to exactly the arguments the
// call finishes with, wherever the source split them. Anthropic's tool_use starts with an input of {}, which is only a
// placeholder, and Claude follows it with an empty input_json_delta before the arguments themselves.
func TestStreamedToolArgumentDeltasAddUpToTheArguments(t *testing.T) {
	sources := []struct {
		name   string
		format llmprotocol.WireFormat
		body   func([]string) string
	}{
		{"anthropic", llmprotocol.AnthropicMessagesV1, func(p []string) string { return anthropicToolDeltaStream(false, p) }},
		{"anthropic with an empty first delta", llmprotocol.AnthropicMessagesV1, func(p []string) string { return anthropicToolDeltaStream(true, p) }},
		{"chat", llmprotocol.OpenAIChatV1, chatToolDeltaStream},
		{"responses", llmprotocol.OpenAIResponsesV1, responsesToolDeltaStream},
	}
	targets := []llmprotocol.WireFormat{llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1}
	engine := NewBuiltinEngine()
	for _, source := range sources {
		for _, target := range targets {
			t.Run(source.name+" to "+string(target), func(t *testing.T) {
				for split := 1; split < len(toolDeltaArguments); split++ {
					stream, err := engine.NewStream(source.format, target, llmprotocol.StreamContext{Context: context.Background(), PublicModel: "m"})
					if err != nil {
						t.Fatal(err)
					}
					frames, _, _, err := stream.Push([]byte(source.body([]string{toolDeltaArguments[:split], toolDeltaArguments[split:]})))
					if err == nil {
						var final [][]byte
						final, _, _, err = stream.Finalize(nil)
						frames = append(frames, final...)
					}
					if err != nil {
						t.Fatalf("split at %d: %v", split, err)
					}
					deltas, finals := clientToolArguments(t, target, frames)
					if deltas != toolDeltaArguments {
						t.Fatalf("split at %d: the deltas add up to %q, not %q", split, deltas, toolDeltaArguments)
					}
					for _, final := range finals {
						if final != toolDeltaArguments {
							t.Fatalf("split at %d: the stream finishes with %q, not %q", split, final, toolDeltaArguments)
						}
					}
				}
			})
		}
	}
}
