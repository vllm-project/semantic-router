package config

import (
	"fmt"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// DefaultMaxToolsPerRequest is the most tools a request may declare unless
// global.router.max_tools_per_request says otherwise: the fewest a major
// provider takes, Gemini's 512 function declarations on Vertex AI. OpenAI's
// and Anthropic's APIs take more.
const DefaultMaxToolsPerRequest = 512

// EffectiveMaxToolsPerRequest is the most tools a request may declare.
func (cfg *RouterConfig) EffectiveMaxToolsPerRequest() int {
	if cfg == nil || cfg.MaxToolsPerRequest <= 0 {
		return DefaultMaxToolsPerRequest
	}
	return cfg.MaxToolsPerRequest
}

func validateMaxToolsPerRequest(cfg *RouterConfig) error {
	if limit := cfg.MaxToolsPerRequest; limit < 0 || limit > llmprotocol.MaxRequestTools {
		return fmt.Errorf("global.router.max_tools_per_request must be between 0 (the default, %d) and %d, got %d",
			DefaultMaxToolsPerRequest, llmprotocol.MaxRequestTools, limit)
	}
	return nil
}
