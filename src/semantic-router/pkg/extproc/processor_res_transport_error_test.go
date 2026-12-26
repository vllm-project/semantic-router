package extproc

import (
	"fmt"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

func TestUpstreamTransportErrorMalformedBodyUsesNativeClientFallback(t *testing.T) {
	router := &OpenAIRouter{}
	engine := protocolcodec.NewBuiltinEngine()
	for _, target := range extProcMatrixFormats {
		t.Run(string(target), func(t *testing.T) {
			ctx := &RequestContext{
				SourceFormat: target, TargetFormat: llmprotocol.OpenAIResponsesV1,
				UpstreamStatusCode: 503, RequestID: "request_1", RequestModel: "public-model",
			}
			response := router.handleUpstreamTransportError([]byte("upstream unavailable"), ctx)
			body := response.GetResponseBody().GetResponse().GetBodyMutation().GetBody()
			translated, err := engine.TranslateTransportError(target, target, body, nil)
			if err != nil {
				t.Fatalf("fallback is not a valid %s error: %v\n%s", target, err, body)
			}
			protocolError := translated.TransportError.Error
			if protocolError == nil || protocolError.Category != llmprotocol.ErrorUpstreamUnavailable ||
				protocolError.Message != "the model service answered HTTP 503 with a reply that is not a readable error (20 bytes)" {
				t.Fatalf("fallback semantics = %+v", protocolError)
			}
		})
	}
}

// LM Studio answers a request it refuses before a model runs with HTTP 400
// and the message alone, as the "error" string. The client receives that
// message as an invalid request in its own format.
func TestUpstreamTransportErrorKeepsAPlainErrorMessage(t *testing.T) {
	const message = `Unexpected token 'U', "Unexpected"... is not valid JSON.`
	router := &OpenAIRouter{}
	engine := protocolcodec.NewBuiltinEngine()
	for _, target := range extProcMatrixFormats {
		t.Run(string(target), func(t *testing.T) {
			ctx := &RequestContext{
				SourceFormat: target, TargetFormat: llmprotocol.OpenAIChatV1,
				UpstreamStatusCode: 400, RequestID: "request_1", RequestModel: "public-model",
			}
			response := router.handleUpstreamTransportError(
				[]byte(`{"error":"Unexpected token 'U', \"Unexpected\"... is not valid JSON."}`), ctx,
			)
			body := response.GetResponseBody().GetResponse().GetBodyMutation().GetBody()
			translated, err := engine.TranslateTransportError(target, target, body, nil)
			if err != nil {
				t.Fatalf("not a valid %s error: %v\n%s", target, err, body)
			}
			protocolError := translated.TransportError.Error
			if protocolError == nil || protocolError.Category != llmprotocol.ErrorInvalidRequest || protocolError.Message != message {
				t.Fatalf("client error = %+v\n%s", protocolError, body)
			}
		})
	}
}

func TestUpstreamTransportErrorMalformedBodyRetainsRateLimitSemantics(t *testing.T) {
	router := &OpenAIRouter{}
	ctx := &RequestContext{
		SourceFormat: llmprotocol.OpenAIChatV1, TargetFormat: llmprotocol.AnthropicMessagesV1,
		UpstreamStatusCode: 429, RequestID: "request_1", RequestModel: "public-model",
	}
	response := router.handleUpstreamTransportError([]byte("not-json"), ctx)
	body := response.GetResponseBody().GetResponse().GetBodyMutation().GetBody()
	translated, err := protocolcodec.NewBuiltinEngine().TranslateTransportError(
		llmprotocol.OpenAIChatV1,
		llmprotocol.OpenAIChatV1,
		body,
		nil,
	)
	if err != nil {
		t.Fatal(err)
	}
	if translated.TransportError.Error == nil ||
		translated.TransportError.Error.Category != llmprotocol.ErrorRateLimited {
		t.Fatalf("rate-limit fallback semantics = %+v", translated.TransportError.Error)
	}
}

func TestUpstreamTransportFallbackPreservesOnlySafeStatusSemantics(t *testing.T) {
	tests := []struct {
		name     string
		status   int
		body     []byte
		category llmprotocol.ErrorCategory
		code     string
	}{
		{name: "400", status: 400, category: llmprotocol.ErrorUpstreamUnavailable, code: "invalid_upstream_error"},
		{name: "401", status: 401, category: llmprotocol.ErrorUpstreamUnavailable, code: "invalid_upstream_error"},
		{name: "408", status: 408, category: llmprotocol.ErrorUpstreamTimeout, code: "upstream_timeout"},
		{name: "429", status: 429, category: llmprotocol.ErrorRateLimited, code: "rate_limited"},
		{name: "500", status: 500, category: llmprotocol.ErrorUpstreamUnavailable, code: "invalid_upstream_error"},
		{name: "503 generic", status: 503, category: llmprotocol.ErrorUpstreamUnavailable, code: "invalid_upstream_error"},
		{name: "503 connect failure", status: 503, body: []byte("upstream connect error or disconnect/reset before headers. reset reason: connection failure"), category: llmprotocol.ErrorUpstreamUnavailable, code: "invalid_upstream_error"},
		{name: "503 connect timeout", status: 503, body: []byte("upstream connect error or disconnect/reset before headers. reset reason: connection timeout"), category: llmprotocol.ErrorUpstreamTimeout, code: "upstream_timeout"},
		{name: "504", status: 504, category: llmprotocol.ErrorUpstreamTimeout, code: "upstream_timeout"},
		{name: "599", status: 599, category: llmprotocol.ErrorUpstreamUnavailable, code: "invalid_upstream_error"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			protocolError := upstreamTransportFallback(test.status, test.body, "", nil)
			wantMessage := fmt.Sprintf("the model service answered HTTP %d with an empty body", test.status)
			if len(test.body) > 0 {
				wantMessage = fmt.Sprintf("the model service answered HTTP %d with a reply that is not a readable error (%d bytes)", test.status, len(test.body))
			}
			if protocolError.Category != test.category || protocolError.Code != test.code ||
				protocolError.Message != wantMessage {
				t.Fatalf("status %d fallback = %+v, want category=%q code=%q message=%q", test.status, protocolError, test.category, test.code, wantMessage)
			}
		})
	}
}

// An error body the client's protocol cannot carry reaches the client as the
// upstream status and what came back, without the body's text.
func TestAnUndecodableUpstreamErrorPassesItsStatus(t *testing.T) {
	for _, tc := range []struct{ body, want string }{
		{"", "the model service answered HTTP 500 with an empty body"},
		{"  \n", "the model service answered HTTP 500 with an empty body"},
		{"<html>oops</html>", "the model service answered HTTP 500 with a reply that is not a readable error (17 bytes)"},
		{`{"detail":"prompt"}`, "the model service answered HTTP 500 with a reply that is not a readable error (19 bytes with keys detail)"},
	} {
		if got := upstreamTransportFallback(500, []byte(tc.body), "", nil).Message; got != tc.want {
			t.Errorf("body %q: message = %q, want %q", tc.body, got, tc.want)
		}
	}
}

func TestUpstreamTransportErrorDetectionRequiresObservedNon2xxStatus(t *testing.T) {
	for _, test := range []struct {
		status int
		want   bool
	}{
		{status: 0, want: false},
		{status: 199, want: true},
		{status: 200, want: false},
		{status: 299, want: false},
		{status: 300, want: true},
		{status: 429, want: true},
		{status: 503, want: true},
	} {
		if got := isUpstreamTransportError(&RequestContext{UpstreamStatusCode: test.status}); got != test.want {
			t.Fatalf("status %d: got %v, want %v", test.status, got, test.want)
		}
	}
	if isUpstreamTransportError(nil) {
		t.Fatal("nil context cannot have an observed transport error")
	}
}

func TestResponseWireFormatsDefaultsAndOrientation(t *testing.T) {
	chat := llmprotocol.OpenAIChatV1
	for _, test := range []struct {
		name       string
		ctx        *RequestContext
		wantSource llmprotocol.WireFormat
		wantTarget llmprotocol.WireFormat
	}{
		{name: "nil", wantSource: chat, wantTarget: chat},
		{name: "empty", ctx: &RequestContext{}, wantSource: chat, wantTarget: chat},
		{
			name:       "same-source-fallback",
			ctx:        &RequestContext{SourceFormat: llmprotocol.AnthropicMessagesV1},
			wantSource: llmprotocol.AnthropicMessagesV1, wantTarget: llmprotocol.AnthropicMessagesV1,
		},
		{
			name:       "cross-protocol",
			ctx:        &RequestContext{SourceFormat: llmprotocol.OpenAIResponsesV1, TargetFormat: llmprotocol.AnthropicMessagesV1},
			wantSource: llmprotocol.AnthropicMessagesV1, wantTarget: llmprotocol.OpenAIResponsesV1,
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			source, target := responseWireFormats(test.ctx)
			if source != test.wantSource || target != test.wantTarget {
				t.Fatalf("formats = %q -> %q, want %q -> %q", source, target, test.wantSource, test.wantTarget)
			}
		})
	}
}

func TestUpstreamTransportErrorOpenRouterEnvelopeReachesEveryClientFormat(t *testing.T) {
	router := &OpenAIRouter{}
	engine := protocolcodec.NewBuiltinEngine()
	upstream := []byte(`{"error":{"message":"Provider returned error","code":429,` +
		`"metadata":{"raw":"quota","provider_name":"Provider"}},"user_id":"user_1"}`)
	for _, target := range extProcMatrixFormats {
		t.Run(string(target), func(t *testing.T) {
			ctx := &RequestContext{
				SourceFormat: target, TargetFormat: llmprotocol.OpenAIChatV1,
				ResponseVendor:     llmprotocol.ResponseVendorOpenRouter,
				UpstreamStatusCode: 429, RequestID: "request_1", RequestModel: "public-model",
			}
			response := router.handleUpstreamTransportError(upstream, ctx)
			body := response.GetResponseBody().GetResponse().GetBodyMutation().GetBody()
			translated, err := engine.TranslateTransportError(target, target, body, nil)
			if err != nil {
				t.Fatalf("not a valid %s error: %v\n%s", target, err, body)
			}
			protocolError := translated.TransportError.Error
			if protocolError == nil || protocolError.Category != llmprotocol.ErrorRateLimited ||
				protocolError.Message != "Provider returned error" {
				t.Fatalf("semantics = %+v", protocolError)
			}
		})
	}
}

func TestNon503ConnectionTimeoutBodyIsNotClassifiedAsConnectTimeout(t *testing.T) {
	router := &OpenAIRouter{}
	const model = "non-503-conn-timeout-model"
	timeoutLabels := map[string]string{"reason": "timeout", "model": model}
	err5xxLabels := map[string]string{"reason": "upstream_5xx", "model": model}
	invalidLabels := map[string]string{"reason": "invalid_upstream_error", "model": model}

	beforeTimeout := getCounterValue("llm_request_errors_total", timeoutLabels)
	before5xx := getCounterValue("llm_request_errors_total", err5xxLabels)
	beforeInvalid := getCounterValue("llm_request_errors_total", invalidLabels)

	ctx := &RequestContext{
		SourceFormat:       llmprotocol.OpenAIChatV1,
		TargetFormat:       llmprotocol.OpenAIChatV1,
		UpstreamStatusCode: 502,
		RequestID:          "req-502-conn-timeout",
		RequestModel:       model,
	}
	response := router.handleUpstreamTransportError([]byte("proxy connection timeout"), ctx)
	if response == nil {
		t.Fatal("expected non-nil response from handleUpstreamTransportError")
	}
	if got := getCounterValue("llm_request_errors_total", timeoutLabels); got != beforeTimeout {
		t.Fatalf("502 connection timeout body must not increment timeout: before=%v after=%v", beforeTimeout, got)
	}
	if got := getCounterValue("llm_request_errors_total", err5xxLabels); got != before5xx+1 {
		t.Fatalf("502 connection timeout body must increment upstream_5xx: before=%v after=%v", before5xx, got)
	}
	if got := getCounterValue("llm_request_errors_total", invalidLabels); got != beforeInvalid+1 {
		t.Fatalf("502 undecodable connection timeout body must increment invalid_upstream_error: before=%v after=%v", beforeInvalid, got)
	}
}
