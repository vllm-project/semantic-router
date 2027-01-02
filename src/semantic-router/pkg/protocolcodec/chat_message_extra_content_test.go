package protocolcodec

import (
	"errors"
	"strings"
	"testing"

	"github.com/tidwall/gjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// extra_content is taken as an object on an assistant message, and refused as
// an unknown member on any other.
func TestChatMessageExtraContentIsForAssistantMessages(t *testing.T) {
	const path = "messages[].extra_content"
	const signed = `{"google":{"thought_signature":"S+/="}}`
	for _, tc := range []struct{ message, sent, code string }{
		{message: `{"role":"assistant","content":"a","extra_content":` + signed + `}`, sent: signed},
		{message: `{"role":"assistant","content":"a","extra_content":{}}`, sent: `{}`},
		{message: `{"role":"assistant","content":"a","extra_content":null}`},
		{message: `{"role":"assistant","content":"a","extra_content":"S"}`, code: "invalid_type"},
		{message: `{"role":"assistant","content":"a","extra_content":["S"]}`, code: "invalid_type"},
		{message: `{"role":"user","content":"a","extra_content":` + signed + `}`, code: "unknown_parameter"},
		{message: `{"role":"user","content":"a","extra_content":null}`, code: "unknown_parameter"},
		{message: `{"role":"system","content":"a","extra_content":{}}`, code: "unknown_parameter"},
		{message: `{"role":"tool","tool_call_id":"c","content":"a","extra_content":{}}`, code: "unknown_parameter"},
	} {
		body := []byte(`{"model":"m","messages":[{"role":"user","content":"x"},` + tc.message + `]}`)
		request, envelope, _, err := (OpenAIChatCodec{}).DecodeRequest(body, llmprotocol.DefaultPolicy())
		if tc.code != "" {
			var refused *llmprotocol.ProtocolError
			if !errors.As(err, &refused) || refused.Code != tc.code || refused.Parameter != path {
				t.Fatalf("%s: error = %v, want %s on %s", tc.message, err, tc.code, path)
			}
			continue
		}
		if err != nil {
			t.Fatalf("%s: %v", tc.message, err)
		}
		// As received, and rendered again after a change to the request.
		for range 2 {
			encoded, err := NewBuiltinEngine().EncodeRequest(llmprotocol.OpenAIChatV1, request, envelope)
			if err != nil {
				t.Fatal(err)
			}
			if got := gjson.GetBytes(encoded.Body, "messages.1.extra_content").Raw; got != tc.sent {
				t.Fatalf("%s: sent %q, want %q", tc.message, got, tc.sent)
			}
			request.Generation++
		}
	}
}

// A reply is handled as before: a Chat client gets it as the provider wrote
// it, and the member counts as one the contract does not declare.
func TestChatReplyKeepsMessageExtraContent(t *testing.T) {
	for value, reported := range map[string]bool{`{"google":{"thought_signature":"S"}}`: true, `"text"`: true, `null`: false} {
		body := []byte(`{"id":"c","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"a","extra_content":` + value + `}}]}`)
		_, envelope, diagnostics, err := (OpenAIChatCodec{}).DecodeResponse(body, llmprotocol.DefaultPolicy())
		if err != nil || envelope.UndeclaredMembers != reported || len(diagnostics) > 0 != reported {
			t.Fatalf("%s: undeclared = %t, diagnostics = %+v, error = %v", value, envelope.UndeclaredMembers, diagnostics, err)
		}
		if reported && diagnostics[0].Field != "choices[].message.extra_content" {
			t.Fatalf("%s: diagnostics = %+v", value, diagnostics)
		}
		translated, err := NewBuiltinEngine().TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, body, nil)
		if err != nil || !strings.Contains(string(translated.Body), `"extra_content":`+value) {
			t.Fatalf("%s: body = %s, error = %v", value, translated.Body, err)
		}
	}
}
