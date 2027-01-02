package protocolcodec

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

const (
	wantAnthropicThreadCode    = "thread_unsupported_request"
	wantAnthropicThreadMessage = "Anthropic message threads are not supported; send the full conversation without thread"
)

// The Anthropic SDKs send `thread` on the first request of a tool runner and
// act on error.details.error_code = thread_unsupported_request by retrying
// without it and sending the full conversation.
func TestAnthropicMessagesRequestWithThreadReturnsThreadUnsupportedRequest(t *testing.T) {
	engine := NewBuiltinEngine()
	bodies := map[string]string{
		"create": `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"thread":{"type":"create"}}`,
		"continue": `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],` +
			`"thread":{"type":"continue","previous_message_id":"msg_1"}}`,
	}
	for name, body := range bodies {
		t.Run(name, func(t *testing.T) {
			_, _, _, err := engine.DecodeRequestForMutation(llmprotocol.AnthropicMessagesV1, []byte(body))
			protocolError := threadUnsupportedProtocolError(t, err)

			_, _, _, err = engine.DecodeRequest(llmprotocol.AnthropicMessagesV1, []byte(body))
			requireThreadUnsupportedError(t, err)

			_, err = engine.TranslateRequest(llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIChatV1, []byte(body), nil)
			requireThreadUnsupportedError(t, err)

			encoded, encodeErr := engine.EncodeError(llmprotocol.AnthropicMessagesV1, protocolError)
			if encodeErr != nil {
				t.Fatalf("EncodeError() error = %v", encodeErr)
			}
			want := `{"type":"error","error":{"type":"invalid_request_error","message":"` +
				wantAnthropicThreadMessage + `","details":{"error_code":"` +
				wantAnthropicThreadCode + `"}}}`
			if string(encoded) != want {
				t.Fatalf("encoded error = %s, want %s", encoded, want)
			}
		})
	}
}

func requireThreadUnsupportedError(t *testing.T, err error) {
	t.Helper()
	_ = threadUnsupportedProtocolError(t, err)
}

func threadUnsupportedProtocolError(t *testing.T, err error) *llmprotocol.ProtocolError {
	t.Helper()
	var protocolError *llmprotocol.ProtocolError
	if !errors.As(err, &protocolError) {
		t.Fatalf("err = %T %v, want *llmprotocol.ProtocolError", err, err)
	}
	if protocolError.Category != llmprotocol.ErrorInvalidRequest ||
		protocolError.Code != wantAnthropicThreadCode ||
		protocolError.DetailsErrorCode != wantAnthropicThreadCode ||
		protocolError.Parameter != "" ||
		protocolError.Message != wantAnthropicThreadMessage {
		t.Fatalf("error = %+v, want invalid_request/%s with details error code: %s",
			protocolError, wantAnthropicThreadCode, wantAnthropicThreadMessage)
	}
	return protocolError
}

func TestAnthropicMessagesWithoutThreadIsUnchanged(t *testing.T) {
	engine := NewBuiltinEngine()
	for name, body := range map[string]string{
		"absent": `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`,
		"null":   `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"thread":null}`,
	} {
		t.Run(name, func(t *testing.T) {
			request, _, _, err := engine.DecodeRequestForMutation(llmprotocol.AnthropicMessagesV1, []byte(body))
			if err != nil {
				t.Fatalf("DecodeRequestForMutation() error = %v", err)
			}
			if request.Model != "m" || len(request.Messages) != 1 ||
				len(request.Messages[0].Content) != 1 || request.Messages[0].Content[0].Text != "hi" {
				t.Fatalf("decoded request = %+v", request)
			}
			translated, err := engine.TranslateRequest(
				llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIChatV1, []byte(body), nil,
			)
			if err != nil {
				t.Fatalf("TranslateRequest() error = %v", err)
			}
			var chat struct {
				Model    string `json:"model"`
				Messages []struct {
					Role    string `json:"role"`
					Content string `json:"content"`
				} `json:"messages"`
			}
			if err := json.Unmarshal(translated.Body, &chat); err != nil {
				t.Fatalf("translated Chat body is invalid: %v\n%s", err, translated.Body)
			}
			if chat.Model != "m" || len(chat.Messages) != 1 || chat.Messages[0].Content != "hi" {
				t.Fatalf("translated Chat request = %+v", chat)
			}
		})
	}
}

func TestAnthropicThreadRefusalKeepsOtherUnknownFieldsStrict(t *testing.T) {
	engine := NewBuiltinEngine()
	for _, test := range []struct {
		name   string
		format llmprotocol.WireFormat
		body   string
		path   string
	}{
		{
			name: "anthropic unknown member", format: llmprotocol.AnthropicMessagesV1,
			body: `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"foo":1}`,
			path: "foo",
		},
		{
			name: "anthropic member beside thread name", format: llmprotocol.AnthropicMessagesV1,
			body: `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"thread_id":"thread_1"}`,
			path: "thread_id",
		},
		{
			name: "chat thread member", format: llmprotocol.OpenAIChatV1,
			body: `{"model":"m","messages":[{"role":"user","content":"hi"}],"thread":{"type":"create"}}`,
			path: "thread",
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			_, _, _, err := engine.DecodeRequestForMutation(test.format, []byte(test.body))
			var protocolError *llmprotocol.ProtocolError
			if !errors.As(err, &protocolError) {
				t.Fatalf("err = %T %v, want unknown_parameter", err, err)
			}
			if protocolError.Code != "unknown_parameter" || protocolError.Parameter != test.path ||
				protocolError.Message != "Unrecognized request argument supplied: "+test.path {
				t.Fatalf("error = %+v, want unknown_parameter naming %s", protocolError, test.path)
			}
		})
	}
}

func TestAnthropicThreadRefusalAppliesUnderEveryDecodePolicy(t *testing.T) {
	body := []byte(`{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"thread":{"type":"create"}}`)
	for name, configure := range map[string]func(*llmprotocol.Policy){
		"preserve same format": func(policy *llmprotocol.Policy) {
			policy.UnknownFields = llmprotocol.UnknownPreserveSameFormat
			policy.SourcePreservation = llmprotocol.SourceBoundedSameFormat
		},
		"allowed extension": func(policy *llmprotocol.Policy) {
			policy.AllowedRequestExtensions = []string{"thread"}
		},
		"preserve and allowed extension": func(policy *llmprotocol.Policy) {
			policy.UnknownFields = llmprotocol.UnknownPreserveSameFormat
			policy.SourcePreservation = llmprotocol.SourceBoundedSameFormat
			policy.AllowedRequestExtensions = []string{"thread"}
		},
	} {
		t.Run(name, func(t *testing.T) {
			policy := llmprotocol.DefaultPolicy()
			configure(&policy)
			engine, err := NewEngine(NewBuiltinRegistry(), policy)
			if err != nil {
				t.Fatal(err)
			}
			_, _, _, err = engine.DecodeRequest(llmprotocol.AnthropicMessagesV1, body)
			requireThreadUnsupportedError(t, err)
		})
	}
}

func TestAnthropicErrorDetailsAreAnthropicOnly(t *testing.T) {
	engine := NewBuiltinEngine()
	withoutDetails := &llmprotocol.ProtocolError{
		Category: llmprotocol.ErrorInvalidRequest,
		Code:     wantAnthropicThreadCode,
		Message:  wantAnthropicThreadMessage,
	}
	withDetails := *withoutDetails
	withDetails.DetailsErrorCode = wantAnthropicThreadCode
	wantOpenAI := `{"error":{"type":"invalid_request_error","code":"` + wantAnthropicThreadCode +
		`","message":"` + wantAnthropicThreadMessage + `","param":null}}`
	wantAnthropic := `{"type":"error","error":{"type":"invalid_request_error","message":"` +
		wantAnthropicThreadMessage + `","details":{"error_code":"` + wantAnthropicThreadCode + `"}}}`
	for _, format := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1} {
		body, err := engine.EncodeError(format, &withDetails)
		if err != nil {
			t.Fatalf("EncodeError(%s) error = %v", format, err)
		}
		if string(body) != wantOpenAI {
			t.Fatalf("%s error = %s, want %s", format, body, wantOpenAI)
		}
		plainBody, err := engine.EncodeError(format, withoutDetails)
		if err != nil {
			t.Fatalf("EncodeError(%s, without details) error = %v", format, err)
		}
		if string(body) != string(plainBody) {
			t.Fatalf("%s error encoding changed with Anthropic details: %s", format, body)
		}
	}
	body, err := engine.EncodeError(llmprotocol.AnthropicMessagesV1, &withDetails)
	if err != nil {
		t.Fatalf("EncodeError(anthropic) error = %v", err)
	}
	if string(body) != wantAnthropic {
		t.Fatalf("Anthropic error = %s, want %s", body, wantAnthropic)
	}
	plainBody, err := engine.EncodeError(llmprotocol.AnthropicMessagesV1, withoutDetails)
	if err != nil {
		t.Fatalf("EncodeError(anthropic, without details) error = %v", err)
	}
	wantPlainAnthropic := `{"type":"error","error":{"type":"invalid_request_error","message":"` +
		wantAnthropicThreadMessage + `"}}`
	if string(plainBody) != wantPlainAnthropic {
		t.Fatalf("Anthropic error without details = %s, want %s", plainBody, wantPlainAnthropic)
	}
}

func TestAnthropicProviderErrorDetailsArePreserved(t *testing.T) {
	engine := NewBuiltinEngine()
	upstream := []byte(`{"type":"error","error":{"type":"invalid_request_error","message":"request refused",` +
		`"details":{"error_code":"` + wantAnthropicThreadCode + `"}}}`)
	translated, err := engine.TranslateTransportError(
		llmprotocol.AnthropicMessagesV1, llmprotocol.AnthropicMessagesV1, upstream, nil,
	)
	if err != nil {
		t.Fatalf("TranslateTransportError(anthropic) error = %v", err)
	}
	if translated.TransportError.Error == nil ||
		translated.TransportError.Error.DetailsErrorCode != wantAnthropicThreadCode {
		t.Fatalf("neutral provider error = %+v", translated.TransportError.Error)
	}
	if string(translated.Body) != string(upstream) {
		t.Fatalf("same-format Anthropic error = %s, want %s", translated.Body, upstream)
	}
	translated, err = engine.TranslateTransportError(
		llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIChatV1, upstream, nil,
	)
	if err != nil {
		t.Fatalf("TranslateTransportError(chat) error = %v", err)
	}
	if strings.Contains(string(translated.Body), "details") || strings.Contains(string(translated.Body), "error_code") {
		t.Fatalf("OpenAI error leaked Anthropic details: %s", translated.Body)
	}
}
