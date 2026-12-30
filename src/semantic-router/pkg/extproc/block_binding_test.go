package extproc

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// A Messages backend that is not said to take thinking.block_binding gets the
// request without it, and the client is told.
func TestBlockBindingGoesToBackendsSaidToTakeIt(t *testing.T) {
	router := &OpenAIRouter{Config: &config.RouterConfig{}}
	router.Config.ModelConfig = map[string]config.ModelParams{"anthropic": {ThinkingBlockBinding: true}, "gateway": {}}
	request := llmprotocol.Request{ReasoningMode: llmprotocol.ReasoningModeAdaptive, ReasoningPrefixMismatch: "drop_block"}
	for model, want := range map[string]string{"anthropic": "drop_block", "gateway": ""} {
		projected, diagnostics := router.projectBlockBinding(request, model, llmprotocol.AnthropicMessagesV1)
		require.Equal(t, want, projected.ReasoningPrefixMismatch, model)
		if want != "" {
			require.Empty(t, diagnostics)
			continue
		}
		require.Len(t, diagnostics, 1)
		require.Equal(t, "thinking.block_binding", diagnostics[0].Field)
		require.Greater(t, projected.Generation, request.Generation, "the client's bytes no longer say what is sent")
	}
}
