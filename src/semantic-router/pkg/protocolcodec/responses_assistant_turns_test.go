package protocolcodec

import (
	"encoding/json"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// One Codex step as Responses items: reasoning, a message and two calls.
const codexStepHistory = `[
	{"role":"user","content":"find the lost commit"},
	{"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"check the reflog"}]},
	{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Let me look at the reflog."}]},
	{"type":"function_call","call_id":"a","name":"exec_command","arguments":"{\"cmd\":\"git reflog\"}"},
	{"type":"function_call","call_id":"b","name":"exec_command","arguments":"{\"cmd\":\"git status\"}"},
	{"type":"function_call_output","call_id":"a","output":"one"},
	{"type":"function_call_output","call_id":"b","output":"two"}
]`

func TestResponsesStepBecomesOneChatAssistantTurn(t *testing.T) {
	messages := projectResponsesHistoryToChat(t, codexStepHistory)
	if len(messages) != 4 {
		t.Fatalf("Chat message count = %d, want 4: %+v", len(messages), messages)
	}
	assistant := messages[1]
	if assistant.Role != "assistant" || assistant.Reasoning == nil || string(assistant.Content) != `"Let me look at the reflog."` ||
		len(assistant.ToolCalls) != 2 || assistant.ToolCalls[0].ID != "a" || assistant.ToolCalls[1].ID != "b" {
		t.Fatalf("the step was not one assistant turn: %+v", assistant)
	}
}

func TestResponsesStepBecomesOneMessagesAssistantTurn(t *testing.T) {
	engine := NewBuiltinEngine()
	request, envelope, _, err := engine.DecodeRequestForMutation(llmprotocol.OpenAIResponsesV1,
		[]byte(`{"model":"m","input":`+codexStepHistory+`}`))
	if err != nil {
		t.Fatal(err)
	}
	request.Generation++
	before := len(request.Messages)
	encoded, err := engine.EncodeRequest(llmprotocol.AnthropicMessagesV1, request, envelope)
	if err != nil {
		t.Fatal(err)
	}
	if len(request.Messages) != before {
		t.Fatalf("projection changed the shared history: %d messages, want %d", len(request.Messages), before)
	}
	var wire struct {
		Messages []struct {
			Role    string `json:"role"`
			Content []struct {
				Type string `json:"type"`
			} `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(encoded.Body, &wire); err != nil {
		t.Fatal(err)
	}
	var roles, blocks []string
	for _, message := range wire.Messages {
		roles = append(roles, message.Role)
	}
	for _, block := range wire.Messages[1].Content {
		blocks = append(blocks, block.Type)
	}
	// The step's reasoning carries no Anthropic signature, so Messages does
	// not get it back.
	if len(wire.Messages) < 3 || wire.Messages[1].Role != "assistant" || wire.Messages[2].Role != "user" ||
		len(blocks) != 3 || blocks[0] != "text" || blocks[1] != "tool_use" || blocks[2] != "tool_use" {
		t.Fatalf("the step was not one assistant turn: roles %v, assistant blocks %v", roles, blocks)
	}
}

// Codex and the openai SDK send the items of earlier replies back with their
// ids. A Chat request defines no id for a message, and a provider that checks
// its messages, such as Fireworks or Groq, refuses the whole request over one.
func TestResponsesItemIDsStayOffChatMessages(t *testing.T) {
	messages := projectResponsesHistoryToChat(t, `[
		{"type":"message","id":"msg_1","role":"user","content":[{"type":"input_text","text":"Weather in Goa?"}]},
		{"type":"reasoning","id":"rs_1","summary":[],"content":[{"type":"reasoning_text","text":"look it up"}]},
		{"type":"message","id":"msg_2","role":"assistant","content":[{"type":"output_text","text":"Let me check."}]},
		{"type":"function_call","id":"fc_1","call_id":"call_1","name":"get_weather","arguments":"{}"},
		{"type":"function_call_output","id":"fco_1","call_id":"call_1","output":"31 C"}
	]`)
	if len(messages) != 3 {
		t.Fatalf("messages = %d, want 3: %+v", len(messages), messages)
	}
	for index, message := range messages {
		if message.ID != "" {
			t.Errorf("messages[%d] carries the item id %q", index, message.ID)
		}
	}
	// The call id is what pairs a call with its result, so it stays.
	if calls := messages[1].ToolCalls; len(calls) != 1 || calls[0].ID != "call_1" || messages[2].ToolCallID != "call_1" {
		t.Fatalf("the call lost its id: %+v", messages)
	}
}
