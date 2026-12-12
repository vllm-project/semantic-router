package protocolcodec

import (
	"encoding/json"
	"errors"
	"fmt"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestPromptCacheRetentionReachesOpenAIBackendsAndDropsForMessages(t *testing.T) {
	engine := NewBuiltinEngine()
	sources := map[llmprotocol.WireFormat]string{
		llmprotocol.OpenAIChatV1:      `{"model":"m","messages":[{"role":"user","content":"hello"}],"prompt_cache_retention":"%s"}`,
		llmprotocol.OpenAIResponsesV1: `{"model":"m","input":"hello","prompt_cache_retention":"%s"}`,
	}
	for source, body := range sources {
		for _, retention := range []string{"24h", "in_memory"} {
			request, envelope, _, err := engine.DecodeRequestForMutation(source, []byte(fmt.Sprintf(body, retention)))
			if err != nil {
				t.Fatalf("%s %s: %v", source, retention, err)
			}
			if request.PromptCacheRetention != retention {
				t.Fatalf("%s: PromptCacheRetention = %q, want %q", source, request.PromptCacheRetention, retention)
			}
			request.Model = "routed-model"
			request.Generation++
			for _, target := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1} {
				encoded, encodeErr := engine.EncodeRequest(target, request, envelope)
				if encodeErr != nil {
					t.Fatalf("%s to %s: %v", source, target, encodeErr)
				}
				var dispatch map[string]json.RawMessage
				if unmarshalErr := json.Unmarshal(encoded.Body, &dispatch); unmarshalErr != nil {
					t.Fatal(unmarshalErr)
				}
				if string(dispatch["prompt_cache_retention"]) != `"`+retention+`"` {
					t.Fatalf("%s to %s: prompt_cache_retention = %s", source, target, dispatch["prompt_cache_retention"])
				}
			}
			limit := int64(16)
			request.Sampling.MaxOutputTokens = &limit
			encoded, encodeErr := engine.EncodeRequest(llmprotocol.AnthropicMessagesV1, request, envelope)
			if encodeErr != nil {
				t.Fatalf("%s to Messages: %v", source, encodeErr)
			}
			var dispatch map[string]json.RawMessage
			if unmarshalErr := json.Unmarshal(encoded.Body, &dispatch); unmarshalErr != nil {
				t.Fatal(unmarshalErr)
			}
			if _, forwarded := dispatch["prompt_cache_retention"]; forwarded {
				t.Fatalf("%s leaked prompt_cache_retention to Messages: %s", source, encoded.Body)
			}
			assertDroppedFields(t, encoded.Diagnostics, "prompt_cache_retention")
		}
	}
}

func TestPromptCacheRetentionRejectsUnknownValues(t *testing.T) {
	engine := NewBuiltinEngine()
	for _, value := range []string{`"1h"`, `24`, `{"retention":"24h"}`} {
		body := `{"model":"m","messages":[{"role":"user","content":"hello"}],"prompt_cache_retention":` + value + `}`
		_, _, _, err := engine.DecodeRequestForMutation(llmprotocol.OpenAIChatV1, []byte(body))
		var protocolErr *llmprotocol.ProtocolError
		if !errors.As(err, &protocolErr) || protocolErr.Code != "invalid_prompt_cache_retention" {
			t.Fatalf("prompt_cache_retention %s: err = %v, want invalid_prompt_cache_retention", value, err)
		}
	}
}
