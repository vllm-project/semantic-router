package protocolcodec

import (
	"bytes"
	"encoding/json"
	"fmt"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// chatReplyWithoutText is a buffered Chat reply with no text, reasoning or tool
// call, in the shape vLLM sends it. content and finish are JSON values.
func chatReplyWithoutText(content, finish string) []byte {
	return []byte(fmt.Sprintf(
		`{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"m",`+
			`"choices":[{"index":0,"message":{"role":"assistant","content":%s,"refusal":null,"reasoning":null},"finish_reason":%s}],`+
			`"usage":{"prompt_tokens":12,"completion_tokens":1,"total_tokens":13}}`,
		content, finish,
	))
}

// vLLM 0.35 can send "content": null, not "", when a reasoning or tool parser is
// configured and the model writes no text. Both are the same empty answer, so a
// client gets the same reply for either.
func TestChatReplyWithNullContentIsAnEmptyAnswer(t *testing.T) {
	engine := NewBuiltinEngine()
	for finish, stop := range map[string]llmprotocol.StopReason{
		"stop": llmprotocol.StopEndTurn, "length": llmprotocol.StopMaxTokens, "content_filter": llmprotocol.StopContentFilter,
	} {
		for _, client := range builtinFormats {
			t.Run(finish+"/"+string(client), func(t *testing.T) {
				got, err := engine.TranslateResponse(llmprotocol.OpenAIChatV1, client, chatReplyWithoutText("null", `"`+finish+`"`), nil)
				if err != nil {
					t.Fatal(err)
				}
				if got.Response.StopReason != stop {
					t.Fatalf("stop reason = %q, want %q", got.Response.StopReason, stop)
				}
				empty, err := engine.TranslateResponse(llmprotocol.OpenAIChatV1, client, chatReplyWithoutText(`""`, `"`+finish+`"`), nil)
				if err != nil {
					t.Fatal(err)
				}
				requireJSONEqual(t, "the reply", json.RawMessage(got.Body), json.RawMessage(empty.Body))
				if client == llmprotocol.OpenAIChatV1 {
					requireChatReplyAcceptedAsHistory(t, engine, got.Body)
				}
			})
		}
	}
}

// A Chat client sends the message it got back with its next request, where the
// Router refuses an assistant message with null content and no tool call.
func requireChatReplyAcceptedAsHistory(t *testing.T, engine *Engine, body []byte) {
	t.Helper()
	var reply struct {
		Choices []struct {
			Message json.RawMessage `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(body, &reply); err != nil || len(reply.Choices) != 1 {
		t.Fatalf("reply = %s, error %v", body, err)
	}
	next := fmt.Sprintf(`{"model":"m","messages":[{"role":"user","content":"hi"},%s,{"role":"user","content":"go on"}]}`, reply.Choices[0].Message)
	if _, _, _, err := engine.DecodeRequest(llmprotocol.OpenAIChatV1, []byte(next)); err != nil {
		t.Fatalf("the next request is refused: %v\n%s", err, next)
	}
}

// A provider's own stop, such as abort, can come before the first token. A Chat
// client sends that message back as well.
func TestChatReplyWithNullContentUnderAProviderStopIsAcceptedAsHistory(t *testing.T) {
	engine := NewBuiltinEngine()
	for _, tc := range documentedChatProviderFinishReasons {
		t.Run(tc.reason, func(t *testing.T) {
			finish := `"` + tc.reason + `"`
			got, err := engine.TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, chatReplyWithoutText("null", finish), nil)
			if err != nil {
				t.Fatal(err)
			}
			requireJSONEqual(t, "the reply", json.RawMessage(got.Body), json.RawMessage(chatReplyWithoutText(`""`, finish)))
			requireChatReplyAcceptedAsHistory(t, engine, got.Body)
		})
	}
}

// With n above 1, a choice the model left empty must not cost the client the
// others, or any other member of the reply.
func TestChatChoiceWithNullContentKeepsTheOtherChoices(t *testing.T) {
	body := []byte(`{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"m","service_tier":"default","choices":[` +
		`{"index":1,"message":{"role":"assistant","content":null},"finish_reason":"stop","stop_reason":null},` +
		`{"index":0,"message":{"role":"assistant","content":"Hello"},"finish_reason":"stop","stop_reason":"END"}],` +
		`"usage":{"prompt_tokens":12,"completion_tokens":3,"total_tokens":15}}`)
	got, err := NewBuiltinEngine().TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, body, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := bytes.Replace(body, []byte(`"content":null`), []byte(`"content":""`), 1)
	requireJSONEqual(t, "the reply", json.RawMessage(got.Body), json.RawMessage(want))
}

// A stop that announces a call the reply does not name, or no stop at all, does
// not explain an empty reply.
func TestChatReplyWithNullContentAndNoStopThatExplainsItIsRefused(t *testing.T) {
	for _, finish := range []string{`"tool_calls"`, `"function_call"`, `null`} {
		t.Run(finish, func(t *testing.T) {
			_, _, _, err := NewBuiltinEngine().DecodeResponse(llmprotocol.OpenAIChatV1, chatReplyWithoutText("null", finish))
			requireProtocolErrorCode(t, err, "empty_output_item")
		})
	}
}
