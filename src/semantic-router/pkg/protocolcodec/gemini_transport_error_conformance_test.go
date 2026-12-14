package protocolcodec

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// Gemini OpenAI-compatible live conformance receipt, observed 2026-12-08 on
// POST https://generativelanguage.googleapis.com/v1beta/openai/chat/completions.
// Each testdata/providers/gemini-openai-compat-* file is one reply byte for
// byte, and its size is pinned here so an edited capture cannot pass as
// conformance.
//
//   - unknown-model-error: "model":"gemini-does-not-exist-9" (HTTP 404);
//   - invalid-api-key-error: an invalid API key (HTTP 400);
//   - quota-error: a free-tier key over its input tokens per minute (HTTP 429).
//
// Gemini errors are google.rpc.Status objects (an integer code, a message and a status name,
// no type) wrapped in a one-element JSON array.
const geminiErrorCapturePrefix = "gemini-openai-compat-"

var geminiErrorCaptureBytes = map[string]int{
	"chat-unknown-model-error-out.json":   287,
	"chat-invalid-api-key-error-out.json": 119,
	"chat-quota-error-out.json":           1678,
}

func geminiErrorCapture(t *testing.T, name string) []byte {
	t.Helper()
	body, err := os.ReadFile(filepath.Join("testdata", "providers", geminiErrorCapturePrefix+name))
	if err != nil {
		t.Fatalf("no provider conformance capture %s: %v", name, err)
	}
	if want, pinned := geminiErrorCaptureBytes[name]; !pinned || len(body) != want {
		t.Fatalf("%s = %d bytes, want the observed %d", name, len(body), want)
	}
	return body
}

func TestGeminiTransportErrorsKeepTheProviderMessage(t *testing.T) {
	cases := []struct {
		name     string
		category llmprotocol.ErrorCategory
		code     string
		message  string
		absent   string
	}{
		{name: "chat-invalid-api-key-error-out.json", category: llmprotocol.ErrorInvalidRequest, code: "400", message: "Please pass a valid API key"},
		{name: "chat-unknown-model-error-out.json", category: llmprotocol.ErrorNotFound, code: "404", message: "models/gemini-does-not-exist-9 is not found"},
		{
			name: "chat-quota-error-out.json", category: llmprotocol.ErrorRateLimited, code: "429", message: "Please retry in 32.624737764s.",
			// The typed details name quota identifiers; they stay at the edge.
			absent: "GenerateContentInputTokensPerModelPerMinute",
		},
	}
	engine := NewBuiltinEngine()
	for _, tc := range cases {
		body := geminiErrorCapture(t, tc.name)
		for _, source := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1} {
			for _, target := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1} {
				result, err := engine.TranslateTransportError(source, target, body, nil)
				if err != nil {
					t.Fatalf("%s %s->%s: TranslateTransportError() error = %v", tc.name, source, target, err)
				}
				got := result.TransportError.Error
				if got == nil || got.Category != tc.category || got.Code != tc.code || !strings.Contains(got.Message, tc.message) {
					t.Fatalf("%s %s->%s: error = %+v", tc.name, source, target, got)
				}
				if !strings.Contains(string(result.Body), tc.message) {
					t.Fatalf("%s %s->%s: body lost the provider message: %s", tc.name, source, target, result.Body)
				}
				if tc.absent != "" && strings.Contains(string(result.Body), tc.absent) {
					t.Fatalf("%s %s->%s: body forwarded the error details: %s", tc.name, source, target, result.Body)
				}
			}
		}
	}
}

func TestGoogleErrorShapeDoesNotCaptureOtherBodies(t *testing.T) {
	for _, body := range []string{
		`[]`,
		`[{"error":{"code":400,"message":"a","status":"INVALID_ARGUMENT"}},{"error":{"code":400,"message":"b","status":"INVALID_ARGUMENT"}}]`,
		`{"error":{"type":"invalid_request_error","message":"m","status":"INVALID_ARGUMENT"}}`,
		`{"error":{"code":400,"message":"no status"}}`,
	} {
		if _, google := googleTransportErrorObject([]byte(body)); google {
			t.Fatalf("googleTransportErrorObject(%s) = true", body)
		}
	}
	// The bare object, as the native Gemini API sends it, is read too.
	if _, google := googleTransportErrorObject([]byte(`{"error":{"code":400,"message":"m","status":"INVALID_ARGUMENT"}}`)); !google {
		t.Fatal("bare google.rpc.Status error object was not recognized")
	}
}
