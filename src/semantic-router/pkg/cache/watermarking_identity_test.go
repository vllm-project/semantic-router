package cache

import (
	"bytes"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func watermarkingIdentityRequest(watermarking *bool) llmprotocol.Request {
	temperature := 0.2
	return llmprotocol.Request{
		Generation: 1, Model: "model-a",
		Messages: []llmprotocol.Message{{
			Role:    llmprotocol.RoleUser,
			Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "hello"}},
		}},
		Sampling:     llmprotocol.Sampling{Temperature: &temperature},
		Watermarking: watermarking,
	}
}

// A request without watermarking must serialize, and so be cache-keyed,
// exactly as before the field existed: existing cache entries keep matching.
// The fingerprints below were computed for the same request on main at
// 1f9089f70, before llmprotocol.Request had the field.
func TestRequestWithoutWatermarkingKeepsItsCacheIdentity(t *testing.T) {
	const (
		exactBefore         = "5590bd20b21e56c6c5ab1d20eab70ad001072ae83aed7a65c39d5ebe1b9d1d83"
		compatibilityBefore = "ed80cb75d1e0f5bb126170682d490973bb7e7d3b64e3e57efd9360f1c9774e3c"
	)
	identity, err := BuildSemanticRequestIdentity(watermarkingIdentityRequest(nil))
	if err != nil {
		t.Fatal(err)
	}
	if identity.ExactFingerprint != exactBefore || identity.CompatibilityFingerprint != compatibilityBefore {
		t.Fatalf("cache identity changed for a request without watermarking:\n exact %s\n compat %s",
			identity.ExactFingerprint, identity.CompatibilityFingerprint)
	}
	body, err := MarshalSemanticRequest(watermarkingIdentityRequest(nil))
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(body, []byte("Watermarking")) {
		t.Fatalf("an absent watermarking must not appear in the cached request: %s", body)
	}
}

func TestWatermarkingValueIsPartOfTheCacheIdentity(t *testing.T) {
	yes, no := true, false
	identities := map[string]RequestIdentity{}
	for name, value := range map[string]*bool{"absent": nil, "true": &yes, "false": &no} {
		identity, err := BuildSemanticRequestIdentity(watermarkingIdentityRequest(value))
		if err != nil {
			t.Fatal(err)
		}
		identities[name] = identity
	}
	for _, pair := range [][2]string{{"absent", "true"}, {"absent", "false"}, {"true", "false"}} {
		left, right := identities[pair[0]], identities[pair[1]]
		if left.ExactFingerprint == right.ExactFingerprint {
			t.Fatalf("%s and %s share an exact fingerprint", pair[0], pair[1])
		}
		if left.CompatibilityFingerprint == right.CompatibilityFingerprint {
			t.Fatalf("%s and %s share a semantic compatibility fingerprint", pair[0], pair[1])
		}
	}
}
