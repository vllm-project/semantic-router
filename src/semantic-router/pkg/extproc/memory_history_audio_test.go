package extproc

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func memoryAudioArtifact() llmprotocol.Content {
	return llmprotocol.Content{
		Kind:           llmprotocol.ContentGeneratedAudio,
		GeneratedAudio: &llmprotocol.GeneratedAudio{ID: "audio_1", Data: "YQ==", Transcript: "hello", ExpiresAt: llmprotocol.Int64(123)},
	}
}

func TestMemorySnapshotBudgetChargesGeneratedAudioFields(t *testing.T) {
	oversized := strings.Repeat("x", maxMemorySnapshotBytes+1)
	for _, field := range []string{"id", "data", "transcript"} {
		for _, path := range []string{"history", "nested_history", "response"} {
			t.Run(field+"/"+path, func(t *testing.T) {
				block := memoryAudioArtifact()
				switch field {
				case "id":
					block.GeneratedAudio.ID = oversized
				case "data":
					block.GeneratedAudio.Data = oversized
				case "transcript":
					block.GeneratedAudio.Transcript = oversized
				}
				input := newBudgetHistory()
				switch path {
				case "history":
					input.messages = append([]llmprotocol.Message{{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{block}}}, input.messages...)
				case "nested_history":
					input.messages = append([]llmprotocol.Message{{Role: llmprotocol.RoleTool, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentToolResult, ToolResult: &llmprotocol.ToolResult{CallID: "call", Content: []llmprotocol.Content{block}}}}}}, input.messages...)
				case "response":
					input.response.Output[0].Content = append(input.response.Output[0].Content, block)
				}
				require.ErrorIs(t, validateMemorySnapshotBudget(input.messages, input.retained, input.response), errMemoryHistoryTooLarge)
			})
		}
	}
}

func TestMemorySnapshotBudgetSharesGeneratedAudioHistoryAndResponseBytes(t *testing.T) {
	history := memoryAudioArtifact()
	response := memoryAudioArtifact()
	history.GeneratedAudio.Data = strings.Repeat("x", maxMemorySnapshotBytes/2)
	// Count all bounded strings, including the immutable block kind in history.
	baseBytes := len(llmprotocol.RoleAssistant) + len(llmprotocol.ContentGeneratedAudio) +
		len(history.GeneratedAudio.ID) + len(history.GeneratedAudio.Data) + len(history.GeneratedAudio.Transcript) +
		len(response.GeneratedAudio.ID) + len(response.GeneratedAudio.Transcript)
	response.GeneratedAudio.Data = strings.Repeat("x", maxMemorySnapshotBytes-baseBytes)
	messages := []llmprotocol.Message{{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{history}}}
	reply := &llmprotocol.Response{Output: []llmprotocol.OutputItem{{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{response}}}}
	require.NoError(t, validateMemorySnapshotBudget(messages, nil, reply))
	reply.Output[0].Content[0].GeneratedAudio.Transcript += "x"
	require.ErrorIs(t, validateMemorySnapshotBudget(messages, nil, reply), errMemoryHistoryTooLarge)
	require.NoError(t, validateMemorySnapshotBudget(messages, nil, nil))
}

func TestExtractMemoryInfoDetachesGeneratedAudioAndHistoryReference(t *testing.T) {
	ctx := persistenceRegressionContext("generated-audio-history")
	top, nested := memoryAudioArtifact(), memoryAudioArtifact()
	ref := llmprotocol.Content{Kind: llmprotocol.ContentGeneratedAudio, GeneratedAudio: &llmprotocol.GeneratedAudio{ID: "history-ref"}}
	ctx.SemanticRequest.Messages = append([]llmprotocol.Message{
		{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{top, ref}},
		{Role: llmprotocol.RoleTool, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentToolResult, ToolResult: &llmprotocol.ToolResult{CallID: "call", Content: []llmprotocol.Content{nested}}}}},
	}, ctx.SemanticRequest.Messages...)
	require.NoError(t, validateMemorySnapshotBudget(ctx.SemanticRequest.Messages, nil, nil))
	before, err := json.Marshal(ctx.SemanticRequest.Messages)
	require.NoError(t, err)
	_, _, history, err := extractMemoryInfo(ctx)
	require.NoError(t, err)
	for _, block := range []llmprotocol.Content{top, nested} {
		block.GeneratedAudio.ID = "changed"
		block.GeneratedAudio.Data = "changed"
		block.GeneratedAudio.Transcript = "changed"
		*block.GeneratedAudio.ExpiresAt = 999
	}
	ref.GeneratedAudio.ID = "changed-ref"
	after, err := json.Marshal(history)
	require.NoError(t, err)
	require.JSONEq(t, string(before), string(after))
	require.Nil(t, history[0].Content[1].GeneratedAudio.ExpiresAt)
}

func TestGeneratedAudioHistoryDoesNotGainWireSupport(t *testing.T) {
	// Wire support belongs to the Chat-audio vertical, not this memory-safety
	// foundation. An admitted neutral reference must still fail closed if
	// somebody tries to encode it with today's unsupported codec.
	history := []llmprotocol.Message{{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentGeneratedAudio, GeneratedAudio: &llmprotocol.GeneratedAudio{ID: "reference"}}}}}
	_, err := memoryHistoryForExtractor(nil, nil, history)
	require.ErrorContains(t, err, "audio_output")
}
