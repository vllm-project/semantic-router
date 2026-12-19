package protocolcodec

import (
	"encoding/json"
	"reflect"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// An agent loop over Chat Completions: the system prompt, the task, two
// parallel reads, then a write whose result is the newest message.
const automaticBreakpointsChatLoop = `{
	"model":"m","max_tokens":64,
	"messages":[
		{"role":"system","content":"You are a coding agent. Follow the repository's rules."},
		{"role":"user","content":"Fix the failing test."},
		{"role":"assistant","content":null,"tool_calls":[
			{"id":"call_1","type":"function","function":{"name":"read","arguments":"{\"path\":\"a.go\"}"}},
			{"id":"call_2","type":"function","function":{"name":"read","arguments":"{\"path\":\"b.go\"}"}}
		]},
		{"role":"tool","tool_call_id":"call_1","content":"package a"},
		{"role":"tool","tool_call_id":"call_2","content":"package b"},
		{"role":"assistant","content":"Both files read.","tool_calls":[
			{"id":"call_3","type":"function","function":{"name":"write","arguments":"{}"}}
		]},
		{"role":"tool","tool_call_id":"call_3","content":"written"}
	],
	"tools":[
		{"type":"function","function":{"name":"read","parameters":{"type":"object"}}},
		{"type":"function","function":{"name":"write","parameters":{"type":"object"}}}
	]
}`

// encodeWithAutomaticBreakpoints decodes body as its client sent it, places
// the breakpoints as the Router does for a model that asks for them, and
// encodes the request for an Anthropic Messages backend.
func encodeWithAutomaticBreakpoints(t *testing.T, source llmprotocol.WireFormat, body string, ttl string) ([]byte, int) {
	t.Helper()
	engine := NewBuiltinEngine()
	request, envelope, _, err := engine.DecodeRequestForMutation(source, []byte(body))
	if err != nil {
		t.Fatalf("decode %s: %v", source, err)
	}
	marked, placed := llmprotocol.PlaceCacheBreakpoints(request, llmprotocol.CacheDirective{Type: "ephemeral", TTL: ttl})
	if placed > 0 {
		marked.Generation++
	}
	encoded, err := engine.EncodeRequest(llmprotocol.AnthropicMessagesV1, marked, envelope)
	if err != nil {
		t.Fatalf("encode Messages: %v", err)
	}
	return encoded.Body, placed
}

// wireBreakpoints lists the blocks of a Messages request that carry
// cache_control with its TTL, by where they are and what they hold.
func wireBreakpoints(t *testing.T, body []byte) []string {
	t.Helper()
	type block struct {
		Type         string           `json:"type"`
		Text         string           `json:"text"`
		ID           string           `json:"id"`
		Name         string           `json:"name"`
		ToolUseID    string           `json:"tool_use_id"`
		CacheControl *json.RawMessage `json:"cache_control"`
	}
	var wire struct {
		System   []block `json:"system"`
		Tools    []block `json:"tools"`
		Messages []struct {
			Role string `json:"role"`
			// A client's own request passes as it was sent, where a message's
			// content may be a string, which marks nothing.
			Content json.RawMessage `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(body, &wire); err != nil {
		t.Fatalf("decode Messages request: %v\n%s", err, body)
	}
	marked := func(where string, b block) string {
		var cache struct {
			Type string `json:"type"`
			TTL  string `json:"ttl"`
		}
		if err := json.Unmarshal(*b.CacheControl, &cache); err != nil || cache.Type != "ephemeral" {
			t.Fatalf("cache_control %s is not ephemeral: %s", *b.CacheControl, body)
		}
		if where == "tool" {
			return "tool " + b.Name + " ttl=" + cache.TTL
		}
		return where + " " + b.Type + " " + b.Text + b.ID + b.ToolUseID + " ttl=" + cache.TTL
	}
	var marks []string
	for _, tool := range wire.Tools {
		if tool.CacheControl != nil {
			marks = append(marks, marked("tool", tool))
		}
	}
	for _, system := range wire.System {
		if system.CacheControl != nil {
			marks = append(marks, marked("system", system))
		}
	}
	for _, message := range wire.Messages {
		var contents []block
		if len(message.Content) == 0 || message.Content[0] != '[' {
			continue
		}
		if err := json.Unmarshal(message.Content, &contents); err != nil {
			t.Fatalf("decode %s content: %v", message.Role, err)
		}
		for _, content := range contents {
			if content.CacheControl != nil {
				marks = append(marks, marked(message.Role, content))
			}
		}
	}
	return marks
}

func TestAutomaticBreakpointsOnAChatAgentLoop(t *testing.T) {
	body, placed := encodeWithAutomaticBreakpoints(t, llmprotocol.OpenAIChatV1, automaticBreakpointsChatLoop, "5m")
	want := []string{
		"system text You are a coding agent. Follow the repository's rules. ttl=5m",
		"user tool_result call_2 ttl=5m",
		"user tool_result call_3 ttl=5m",
	}
	if got := wireBreakpoints(t, body); !reflect.DeepEqual(got, want) || placed != len(want) {
		t.Fatalf("breakpoints = %q (%d placed), want %q\n%s", got, placed, want, body)
	}
}

func TestAutomaticBreakpointsOnAChatConversation(t *testing.T) {
	const conversation = `{
		"model":"m","max_tokens":64,
		"messages":[
			{"role":"system","content":[{"type":"text","text":"Answer as a release manager."}]},
			{"role":"user","content":"What ships today?"},
			{"role":"assistant","content":"The cache fix."},
			{"role":"user","content":[{"type":"text","text":"And tomorrow?"},{"type":"text","text":"Be brief."}]}
		]
	}`
	body, placed := encodeWithAutomaticBreakpoints(t, llmprotocol.OpenAIChatV1, conversation, "1h")
	want := []string{
		"system text Answer as a release manager. ttl=1h",
		"user text What ships today? ttl=1h",
		"user text Be brief. ttl=1h",
	}
	if got := wireBreakpoints(t, body); !reflect.DeepEqual(got, want) || placed != len(want) {
		t.Fatalf("breakpoints = %q (%d placed), want %q\n%s", got, placed, want, body)
	}
}

func TestAutomaticBreakpointsOnAResponsesAgentLoop(t *testing.T) {
	const loop = `{
		"model":"m","max_output_tokens":64,
		"instructions":"You are a coding agent.",
		"input":[
			{"type":"message","role":"user","content":[{"type":"input_text","text":"Fix the failing test."}]},
			{"type":"function_call","call_id":"call_1","name":"read","arguments":"{}"},
			{"type":"function_call_output","call_id":"call_1","output":"package a"},
			{"type":"function_call","call_id":"call_2","name":"write","arguments":"{}"},
			{"type":"function_call_output","call_id":"call_2","output":"written"}
		],
		"tools":[{"type":"function","name":"read","parameters":{"type":"object"}},{"type":"function","name":"write","parameters":{"type":"object"}}]
	}`
	body, placed := encodeWithAutomaticBreakpoints(t, llmprotocol.OpenAIResponsesV1, loop, "5m")
	want := []string{
		"system text You are a coding agent. ttl=5m",
		"user tool_result call_1 ttl=5m",
		"user tool_result call_2 ttl=5m",
	}
	if got := wireBreakpoints(t, body); !reflect.DeepEqual(got, want) || placed != len(want) {
		t.Fatalf("breakpoints = %q (%d placed), want %q\n%s", got, placed, want, body)
	}
}

func TestAutomaticBreakpointsOnAMessagesClientWithoutMarkers(t *testing.T) {
	const unmarked = `{
		"model":"m","max_tokens":64,
		"tools":[{"name":"read","input_schema":{"type":"object"}}],
		"messages":[
			{"role":"user","content":"Fix the failing test."},
			{"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"read","input":{}}]},
			{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"package a"}]}
		]
	}`
	body, placed := encodeWithAutomaticBreakpoints(t, llmprotocol.AnthropicMessagesV1, unmarked, "5m")
	want := []string{
		"tool read ttl=5m",
		"user text Fix the failing test. ttl=5m",
		"user tool_result toolu_1 ttl=5m",
	}
	if got := wireBreakpoints(t, body); !reflect.DeepEqual(got, want) || placed != len(want) {
		t.Fatalf("breakpoints = %q (%d placed), want %q\n%s", got, placed, want, body)
	}
}

func TestAutomaticBreakpointsLeaveAClientsMarkers(t *testing.T) {
	const marked = `{
		"model":"m","max_tokens":64,
		"system":[{"type":"text","text":"cached instructions","cache_control":{"type":"ephemeral"}}],
		"messages":[
			{"role":"user","content":"Fix the failing test."},
			{"role":"assistant","content":"Done."},
			{"role":"user","content":"Now the docs."}
		]
	}`
	body, placed := encodeWithAutomaticBreakpoints(t, llmprotocol.AnthropicMessagesV1, marked, "5m")
	want := []string{"system text cached instructions ttl="}
	if got := wireBreakpoints(t, body); !reflect.DeepEqual(got, want) || placed != 0 {
		t.Fatalf("breakpoints = %q (%d placed), want only the client's %q\n%s", got, placed, want, body)
	}
}
