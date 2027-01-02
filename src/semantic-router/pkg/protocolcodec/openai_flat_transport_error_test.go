package protocolcodec

import (
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestOpenAIFlatTransportErrorWithoutType(t *testing.T) {
	for _, format := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1} {
		t.Run(string(format), func(t *testing.T) {
			engine := NewBuiltinEngine()
			for _, tc := range []struct {
				body, code string
				category   llmprotocol.ErrorCategory
			}{
				{`{"object":"error","message":"model overloaded"}`, "", llmprotocol.ErrorUpstreamUnavailable},
				{`{"object":"error","message":"model overloaded","code":"temporarily_unavailable","param":"model"}`, "temporarily_unavailable", llmprotocol.ErrorUpstreamUnavailable},
				{`{"object":"error","message":"model overloaded","code":"rate_limit_error"}`, "rate_limit_error", llmprotocol.ErrorRateLimited},
				{`{"object":"error","message":"model overloaded","code":503}`, "503", llmprotocol.ErrorUpstreamUnavailable},
			} {
				translated, err := engine.TranslateTransportError(format, format, []byte(tc.body), nil)
				if err != nil {
					t.Errorf("translate %s: %v", tc.body, err)
					continue
				}
				actual := translated.TransportError.Error
				if actual == nil || actual.Category != tc.category || actual.Code != tc.code ||
					actual.Message != "model overloaded" || !actual.ProviderFramed {
					t.Errorf("lost flat error: %+v", actual)
					continue
				}
				decoded, _, err := engine.DecodeTransportError(format, translated.Body)
				if err != nil || decoded.Error == nil ||
					decoded.Error.Category != tc.category || decoded.Error.Code != tc.code ||
					decoded.Error.Message != "model overloaded" {
					t.Errorf("bad translated envelope: %s (%v)", translated.Body, err)
				}
				if strings.Contains(tc.body, `"param":"model"`) && (actual.Parameter != "model" || decoded.Error == nil || decoded.Error.Parameter != "model") {
					t.Errorf("lost parameter: %s", translated.Body)
				}
			}
		})
	}
}

func TestOpenAIFlatTransportErrorWithoutTypeStaysStrictAndBounded(t *testing.T) {
	const body = `{"object":"error","message":"model overloaded","code":"overloaded"}`
	for _, format := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1} {
		t.Run(string(format), func(t *testing.T) {
			engine := NewBuiltinEngine()
			for _, invalid := range []string{
				`{"object":"list","message":"x"}`,
				`{"error":{"message":"x"}}`,
				`{"object":"error","message":"x","type":""}`,
				`{"object":"error","message":"x","type":"  "}`,
				`{"object":"error","message":"x","type":null}`,
				`{"object":"error","message":"x","type":16}`,
				`{"object":"error","message":"  "}`,
				`{"object":"error","message":"x","code":true}`,
				`{"object":"error","message":"x","message":"y"}`,
			} {
				if _, _, err := engine.DecodeTransportError(format, []byte(invalid)); err == nil {
					t.Errorf("malformed flat or nested body accepted: %s", invalid)
				}
			}
			for _, policy := range []llmprotocol.Policy{
				limitedFlatErrorPolicy(func(l *llmprotocol.Limits) { l.BodyBytes = len(body) - 1 }),
				limitedFlatErrorPolicy(func(l *llmprotocol.Limits) { l.TextBytes = len("model overloaded") - 1 }),
				limitedFlatErrorPolicy(func(l *llmprotocol.Limits) { l.IdentifierBytes = len("overloaded") - 1 }),
			} {
				bounded, err := NewEngine(NewBuiltinRegistry(), policy)
				if err != nil {
					t.Fatal(err)
				}
				if _, _, err := bounded.DecodeTransportError(format, []byte(body)); err == nil {
					t.Errorf("oversized error accepted with limits: %+v", policy.Limits)
				}
			}
		})
	}
}

func limitedFlatErrorPolicy(set func(*llmprotocol.Limits)) llmprotocol.Policy {
	policy := llmprotocol.DefaultPolicy()
	set(&policy.Limits)
	return policy
}
