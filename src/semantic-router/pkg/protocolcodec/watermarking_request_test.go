package protocolcodec

import (
	"bytes"
	"errors"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

var watermarkingRequestBodies = map[llmprotocol.WireFormat]string{
	llmprotocol.OpenAIChatV1:        `{"model":"auto","messages":[{"role":"user","content":"hi"}]%s}`,
	llmprotocol.OpenAIResponsesV1:   `{"model":"auto","input":"hi"%s}`,
	llmprotocol.AnthropicMessagesV1: `{"model":"auto","max_tokens":16,"messages":[{"role":"user","content":"hi"}]%s}`,
}

func watermarkingRequestBody(format llmprotocol.WireFormat, member string) []byte {
	return []byte(strings.Replace(watermarkingRequestBodies[format], "%s", ","+member, 1))
}

// watermarking survives translation between every pair of wire formats, so
// the per-model projection, not the codec, decides who receives it.
func TestWatermarkingSurvivesEveryWireFormat(t *testing.T) {
	engine := NewBuiltinEngine()
	for source := range watermarkingRequestBodies {
		for _, value := range []bool{true, false} {
			member := `"watermarking":false`
			if value {
				member = `"watermarking":true`
			}
			request, envelope, _, err := engine.DecodeRequestForMutation(source, watermarkingRequestBody(source, member))
			if err != nil {
				t.Fatalf("%s decode: %v", source, err)
			}
			if request.Watermarking == nil || *request.Watermarking != value {
				t.Fatalf("%s decoded watermarking = %v, want %v", source, request.Watermarking, value)
			}
			request.Generation++
			for target := range watermarkingRequestBodies {
				result, err := engine.EncodeRequest(target, request, envelope)
				if err != nil {
					t.Fatalf("%s -> %s encode: %v", source, target, err)
				}
				if bytes.Count(result.Body, []byte(member)) != 1 {
					t.Fatalf("%s -> %s body must carry %s once: %s", source, target, member, result.Body)
				}
			}
		}
	}
}

func TestWatermarkingNullIsOmitted(t *testing.T) {
	engine := NewBuiltinEngine()
	for source := range watermarkingRequestBodies {
		request, _, _, err := engine.DecodeRequestForMutation(source, watermarkingRequestBody(source, `"watermarking":null`))
		if err != nil {
			t.Fatalf("%s decode: %v", source, err)
		}
		if request.Watermarking != nil {
			t.Fatalf("%s: null must decode as omitted, got %v", source, *request.Watermarking)
		}
	}
}

func TestWatermarkingRejectsNonBooleanValues(t *testing.T) {
	engine := NewBuiltinEngine()
	for source := range watermarkingRequestBodies {
		for _, value := range []string{`"yes"`, `1`, `{}`} {
			_, _, _, err := engine.DecodeRequestForMutation(source, watermarkingRequestBody(source, `"watermarking":`+value))
			var protocolError *llmprotocol.ProtocolError
			if !errors.As(err, &protocolError) || protocolError.Category != llmprotocol.ErrorInvalidRequest {
				t.Fatalf("%s watermarking=%s: want an invalid request error, got %v", source, value, err)
			}
		}
	}
}

// A config that allowlisted watermarking before the Router modelled it keeps
// loading: the declared member takes the normal decode path and is encoded
// once, never captured as an extension member and merged a second time.
func TestAllowlistedWatermarkingTakesTheDeclaredPath(t *testing.T) {
	policy := extensionTestPolicy()
	policy.AllowedRequestExtensions = []string{"watermarking", "vllm_xargs"}
	engine := extensionTestEngine(policy)
	body := []byte(`{"model":"auto","messages":[{"role":"user","content":"hi"}],"watermarking":false,"vllm_xargs":{"a":"b"}}`)
	request, envelope, _, err := engine.DecodeRequestForMutation(llmprotocol.OpenAIChatV1, body)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	if _, captured := request.ExtensionFields["watermarking"]; captured {
		t.Fatalf("watermarking was captured as an extension member: %v", request.ExtensionFields)
	}
	if request.Watermarking == nil || *request.Watermarking {
		t.Fatalf("watermarking = %v, want false", request.Watermarking)
	}
	request.Generation++
	result, err := engine.EncodeRequest(llmprotocol.OpenAIChatV1, request, envelope)
	if err != nil {
		t.Fatalf("encode: %v", err)
	}
	if bytes.Count(result.Body, []byte(`"watermarking"`)) != 1 {
		t.Fatalf("body must carry watermarking once: %s", result.Body)
	}
	if !bytes.Contains(result.Body, []byte(`"vllm_xargs":{"a":"b"}`)) {
		t.Fatalf("other extension members still merge: %s", result.Body)
	}
}
