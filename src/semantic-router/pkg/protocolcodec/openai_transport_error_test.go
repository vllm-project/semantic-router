package protocolcodec

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestOpenAITransportErrorAcceptsVLLMHTTPStatusCodes(t *testing.T) {
	for _, source := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1} {
		for _, target := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1} {
			t.Run(string(source)+"/"+string(target), func(t *testing.T) {
				body := []byte(`{"error":{"message":"Maximum context length is 32768 tokens; reduce the input or requested output.","type":"BadRequestError","param":"input_tokens","code":400}}`)
				translated, err := NewBuiltinEngine().TranslateTransportError(source, target, body, nil)
				if err != nil {
					t.Fatal(err)
				}
				actual := translated.TransportError.Error
				if actual.Category != llmprotocol.ErrorInvalidRequest || actual.Code != "400" || actual.Parameter != "input_tokens" || actual.Message != "Maximum context length is 32768 tokens; reduce the input or requested output." {
					t.Fatalf("lost upstream context error: %+v", actual)
				}
				roundtrip, err := NewBuiltinEngine().TranslateTransportError(target, target, translated.Body, nil)
				if err != nil || roundtrip.TransportError.Error.Category != llmprotocol.ErrorInvalidRequest || roundtrip.TransportError.Error.Message != actual.Message {
					t.Fatalf("public error invalid: %s (%v)", translated.Body, err)
				}
			})
		}
	}
}

// vLLM releases before its nested error envelope answer with the error's
// members at the top level, beside "object": "error".
func TestOpenAITransportErrorAcceptsVLLMFlatErrors(t *testing.T) {
	const message = "'max_tokens' or 'max_completion_tokens' is too large: 5000000. This model's maximum context length is 262144 tokens and your request has 12 input tokens (5000000 > 262144 - 12). None"
	body := []byte(`{"object":"error","message":"` + message + `","type":"BadRequestError","param":null,"code":400}`)
	for _, format := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1} {
		decoded, diagnostics, err := NewBuiltinEngine().DecodeTransportError(format, body)
		if err != nil || decoded.Error == nil || len(diagnostics) != 0 {
			t.Fatalf("%s: decoded %+v, diagnostics %+v, error %v", format, decoded.Error, diagnostics, err)
		}
		if decoded.Error.Category != llmprotocol.ErrorInvalidRequest || decoded.Error.Code != "400" ||
			decoded.Error.Parameter != "" || decoded.Error.Message != message {
			t.Fatalf("%s: lost the flat error: %+v", format, decoded.Error)
		}
	}
	if _, _, err := NewBuiltinEngine().DecodeTransportError(llmprotocol.OpenAIChatV1, []byte(`{"object":"list","message":"m","type":"BadRequestError"}`)); err == nil {
		t.Fatal("a body that is not an error object was read as one")
	}
}

// LM Studio refuses a request before a model runs with the message alone, as
// the "error" string. Captured from its headless daemon, llmster 0.1.2-1,
// answering "messages":"hi" on POST /v1/chat/completions with HTTP 400.
func TestOpenAITransportErrorAcceptsLMStudioPlainErrors(t *testing.T) {
	const message = `Unexpected token 'U', "Unexpected"... is not valid JSON.`
	body, err := os.ReadFile(filepath.Join("testdata", "providers", "lm-studio-llmster-0.1.2-chat-malformed-request-error-out.json"))
	if err != nil {
		t.Fatal(err)
	}
	for _, policy := range []llmprotocol.Policy{llmprotocol.DefaultPolicy(), conformancePolicy()} {
		engine, err := NewEngine(NewBuiltinRegistry(), policy)
		if err != nil {
			t.Fatal(err)
		}
		for _, format := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1} {
			decoded, diagnostics, decodeErr := engine.DecodeTransportError(format, body)
			if decodeErr != nil || decoded.Error == nil || len(diagnostics) != 0 {
				t.Fatalf("%s: decoded %+v, diagnostics %+v, error %v", format, decoded.Error, diagnostics, decodeErr)
			}
			// The body names no type, so the category is the unnamed one.
			if decoded.Error.Category != llmprotocol.ErrorUpstreamUnavailable || decoded.Error.Code != "" ||
				decoded.Error.Parameter != "" || decoded.Error.Message != message {
				t.Fatalf("%s: lost the plain error: %+v", format, decoded.Error)
			}
		}
		// The caller that saw HTTP 400 names the category, and a Messages
		// client receives LM Studio's message under it.
		asInvalidRequest := func(transportError *llmprotocol.TransportError) error {
			transportError.Error.Category = llmprotocol.ErrorInvalidRequest
			return nil
		}
		translated, err := engine.TranslateTransportError(llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1, body, asInvalidRequest)
		if err != nil {
			t.Fatal(err)
		}
		for _, want := range []string{`"type":"invalid_request_error"`, `Unexpected token 'U'`} {
			if !strings.Contains(string(translated.Body), want) {
				t.Fatalf("Messages failure = %s, want %s", translated.Body, want)
			}
		}
	}
}

func TestOpenAITransportErrorPlainErrorsRetainStrictValidation(t *testing.T) {
	for _, body := range []string{`{"error":""}`, `{"error":"  "}`, `{"error":7}`, `{"error":["m"]}`, `{"error":true}`} {
		if _, _, err := NewBuiltinEngine().DecodeTransportError(llmprotocol.OpenAIChatV1, []byte(body)); err == nil {
			t.Fatalf("%s was read as an error message", body)
		}
	}
	// A member the plain envelope does not declare is reported, not read.
	decoded, diagnostics, err := NewBuiltinEngine().DecodeTransportError(llmprotocol.OpenAIChatV1, []byte(`{"error":"refused","detail":"x"}`))
	if err != nil || decoded.Error == nil || decoded.Error.Message != "refused" {
		t.Fatalf("decoded %+v, error %v", decoded.Error, err)
	}
	if len(diagnostics) != 1 || diagnostics[0].Field != "detail" {
		t.Fatalf("diagnostics = %+v, want the undeclared member", diagnostics)
	}
}

func TestOpenAITransportErrorCodeRetainsStrictValidation(t *testing.T) {
	for _, code := range []string{`true`, `{}`, `[]`, `400.5`, `400.0`, `399`, `600`, `1e400`} {
		t.Run(code, func(t *testing.T) {
			body := []byte(fmt.Sprintf(`{"error":{"type":"BadRequestError","code":%s,"message":"invalid"}}`, code))
			if _, err := NewBuiltinEngine().TranslateTransportError(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, body, nil); err == nil {
				t.Fatal("malformed code accepted")
			}
		})
	}
	for _, code := range []string{`null`, `"context_length_exceeded"`, `400`, `500`} {
		body := []byte(fmt.Sprintf(`{"error":{"type":"BadRequestError","code":%s,"message":"invalid"}}`, code))
		if _, err := NewBuiltinEngine().TranslateTransportError(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, body, nil); err != nil {
			t.Fatalf("valid code %s rejected: %v", code, err)
		}
	}
}
