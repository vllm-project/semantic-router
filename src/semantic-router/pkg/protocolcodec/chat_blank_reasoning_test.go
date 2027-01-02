package protocolcodec

import (
	"testing"

	"github.com/tidwall/gjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// A backend that requires reasoning_content gets it on every reply, whichever
// API the client speaks: the reply's own, or a space. The items of a Responses
// reply are one reply.
func TestChatRequestGivesEveryReplyItsReasoning(t *testing.T) {
	for format, body := range map[llmprotocol.WireFormat]string{
		llmprotocol.OpenAIChatV1: `{"model":"m","messages":[{"role":"user","content":"a"},
			{"role":"assistant","content":"b","reasoning_content":"Own."},{"role":"user","content":"c"},
			{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"f","arguments":"{}"}}]},
			{"role":"tool","tool_call_id":"call_1","content":"d"},{"role":"assistant","content":"e","reasoning_content":""},{"role":"user","content":"f"}]}`,
		llmprotocol.AnthropicMessagesV1: `{"model":"m","max_tokens":9,"messages":[{"role":"user","content":"a"},
			{"role":"assistant","content":[{"type":"thinking","thinking":"Own.","signature":""},{"type":"text","text":"b"}]},{"role":"user","content":"c"},
			{"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"f","input":{}}]},
			{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"d"}]},
			{"role":"assistant","content":[{"type":"thinking","thinking":"","signature":""},{"type":"text","text":"e"}]},{"role":"user","content":"f"}]}`,
		llmprotocol.OpenAIResponsesV1: `{"model":"m","input":[{"role":"user","content":"a"},
			{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"Own."}]},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"b"}]},{"role":"user","content":"c"},
			{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Calling."}]},{"type":"function_call","call_id":"call_1","name":"f","arguments":"{}"},
			{"type":"function_call_output","call_id":"call_1","output":"d"},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"e"}]},{"role":"user","content":"f"}]}`,
	} {
		request, envelope, _, err := NewBuiltinEngine().DecodeRequest(format, []byte(body))
		if err != nil {
			t.Fatalf("%s: %v", format, err)
		}
		request, _ = llmprotocol.ProjectReasoningHistory(request, llmprotocol.OpenAIChatV1, llmprotocol.ReasoningHistoryRequired)
		encoded, err := NewBuiltinEngine().EncodeRequest(llmprotocol.OpenAIChatV1, request, envelope)
		if err != nil {
			t.Fatalf("%s: %v", format, err)
		}
		var got []string
		for _, message := range gjson.GetBytes(encoded.Body, `messages.#(role=="assistant")#`).Array() {
			got = append(got, message.Get("reasoning_content").String())
		}
		if len(got) != 3 || got[0] != "Own." || got[1] != " " || got[2] != " " {
			t.Errorf("%s: reasoning %q in %s", format, got, encoded.Body)
		}
		if gjson.GetBytes(encoded.Body, `messages.#(role=="user").reasoning_content`).Exists() {
			t.Errorf("%s: the user has reasoning: %s", format, encoded.Body)
		}
	}
}
