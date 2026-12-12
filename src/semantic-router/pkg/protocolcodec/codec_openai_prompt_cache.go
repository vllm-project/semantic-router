package protocolcodec

import (
	"bytes"
	"encoding/json"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func decodePromptCacheRetention(raw json.RawMessage, target *string) error {
	if len(raw) == 0 || bytes.Equal(bytes.TrimSpace(raw), []byte("null")) {
		return nil
	}
	var value string
	if err := json.Unmarshal(raw, &value); err != nil || value != "in_memory" && value != "24h" {
		return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest,
			"invalid_prompt_cache_retention", "prompt_cache_retention must be in_memory or 24h", err)
	}
	*target = value
	return nil
}

func encodePromptCacheRetention(value string) json.RawMessage {
	if value == "" {
		return nil
	}
	encoded, _ := json.Marshal(value)
	return encoded
}
