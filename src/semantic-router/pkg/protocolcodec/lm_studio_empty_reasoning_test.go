package protocolcodec

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// Captured from LM Studio's headless daemon, llmster 0.1.2-1, serving
// qwen3-0.6b with "reasoning_effort":"none": a text answer returned with
// "reasoning_content":"" and "tool_calls":[] beside the content.
func TestLMStudioEmptyReasoningContentIsNotReasoning(t *testing.T) {
	body, err := os.ReadFile(filepath.Join("testdata", "providers", "lm-studio-llmster-0.1.2-chat-text-out.json"))
	if err != nil {
		t.Fatal(err)
	}
	response, _, _, err := (OpenAIChatCodec{}).DecodeResponse(body, llmprotocol.DefaultPolicy())
	if err != nil {
		t.Fatal(err)
	}
	if len(response.Output) != 1 || len(response.Output[0].Content) != 1 {
		t.Fatalf("want one text part: %+v", response.Output)
	}
	if answer := response.Output[0].Content[0]; answer.Kind != llmprotocol.ContentText || answer.Text != `"Hello!"` {
		t.Fatalf("answer = %+v", answer)
	}
	engine := NewBuiltinEngine()
	messages, err := engine.TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1, body, nil)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(messages.Body), `"type":"thinking"`) {
		t.Fatalf("Messages response carries an empty thinking block: %s", messages.Body)
	}
	responses, err := engine.TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, body, nil)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(responses.Body), `"type":"reasoning"`) {
		t.Fatalf("Responses output carries an empty reasoning item: %s", responses.Body)
	}
}

// A client that returns such a reply as history sends the empty string back,
// and a Messages or Responses backend must not receive an empty reasoning
// block for it.
func TestEmptyReasoningContentInHistoryIsNotSentAsReasoning(t *testing.T) {
	body := []byte(`{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"Hello!","reasoning_content":"","tool_calls":[]},{"role":"user","content":"again"}]}`)
	engine := NewBuiltinEngine()
	for target, block := range map[llmprotocol.WireFormat]string{
		llmprotocol.AnthropicMessagesV1: `"type":"thinking"`,
		llmprotocol.OpenAIResponsesV1:   `"type":"reasoning"`,
	} {
		request, err := engine.TranslateRequest(llmprotocol.OpenAIChatV1, target, body, nil)
		if err != nil {
			t.Fatalf("to %s: %v", target, err)
		}
		if strings.Contains(string(request.Body), block) {
			t.Fatalf("%s request carries an empty reasoning block: %s", target, request.Body)
		}
	}
}

func TestEmptyChatAnswerWithEmptyReasoningKeepsItsTextPart(t *testing.T) {
	body := []byte(`{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"","reasoning_content":"","tool_calls":[]},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":0,"total_tokens":1}}`)
	response, _, _, err := (OpenAIChatCodec{}).DecodeResponse(body, llmprotocol.DefaultPolicy())
	if err != nil {
		t.Fatal(err)
	}
	if len(response.Output) != 1 || len(response.Output[0].Content) != 1 || response.Output[0].Content[0].Kind != llmprotocol.ContentText {
		t.Fatalf("an empty answer lost its text part: %+v", response.Output)
	}
}
