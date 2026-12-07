package extproc

import (
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// The Responses codec decodes a hosted image_generation tool into
// request.ImageGeneration rather than request.Tools, so the tool definition
// count has to add it back.
func TestExtractSemanticRequestSignalsCountsImageGenerationTool(t *testing.T) {
	const function = `{"type":"function","name":"lookup","parameters":{"type":"object","properties":{}}}`
	tests := []struct {
		name, tools string
		want        int
	}{
		{"function", `[` + function + `]`, 1},
		{"image generation", `[{"type":"image_generation"}]`, 1},
		{"image generation and function", `[{"type":"image_generation"},` + function + `]`, 2},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			request := decodeSignalRequest(t, llmprotocol.OpenAIResponsesV1,
				`{"model":"vllm-sr/auto","input":"Hi!","tools":`+test.tools+`}`)
			if got := extractSemanticRequestSignals(request).ToolDefinitionCount; got != test.want {
				t.Fatalf("ToolDefinitionCount = %d, want %d", got, test.want)
			}
		})
	}
}
