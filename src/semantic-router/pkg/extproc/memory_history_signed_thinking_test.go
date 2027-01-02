package extproc

import (
	"encoding/json"
	"testing"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
)

// Issue #9651: Router Memory stored nothing for a Messages history with
// signed thinking, because the internal Chat encode refused the signature
// and no lossy opt-in helped. The memory path drops signed and redacted
// thinking unconditionally: nothing there goes back to a client or to the
// model that signed it.
func signedThinkingHistory() []llmprotocol.Message {
	return []llmprotocol.Message{
		{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{
			{Kind: llmprotocol.ContentText, Text: "Call it Helix."},
		}},
		{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{
			{
				Kind: llmprotocol.ContentReasoning, Reasoning: llmprotocol.ReasoningScopeText,
				Text: "The user states a preference.", Signature: "sig-abc",
			},
			{Kind: llmprotocol.ContentText, Text: "Noted, Helix it is."},
		}},
		{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{
			{
				Kind: llmprotocol.ContentReasoning, Reasoning: llmprotocol.ReasoningScopeRedacted,
				Signature: "redacted-blob",
			},
		}},
		{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{
			{Kind: llmprotocol.ContentText, Text: "What did I name it?"},
		}},
	}
}

func TestMemoryHistoryDropsSignedThinking(t *testing.T) {
	history := signedThinkingHistory()
	counter := metrics.TranslationLossyTotal.WithLabelValues(
		"openai", "openai", "dropped",
		"signed and redacted reasoning is left out of the internal memory history")
	before := testutil.ToFloat64(counter)

	messages, err := memoryHistoryForExtractor(nil, nil, history)
	require.NoError(t, err)
	// The redacted-only message is removed; the rest keep their visible text.
	require.Len(t, messages, 3)
	encoded, err := json.Marshal(messages)
	require.NoError(t, err)
	assert.Contains(t, string(encoded), "Call it Helix.")
	assert.Contains(t, string(encoded), "Noted, Helix it is.")
	assert.Contains(t, string(encoded), "What did I name it?")
	assert.NotContains(t, string(encoded), "sig-abc")
	assert.NotContains(t, string(encoded), "redacted-blob")
	assert.NotContains(t, string(encoded), "The user states a preference.")

	// Counted once, however many blocks were dropped.
	assert.Equal(t, before+1, testutil.ToFloat64(counter))

	// The caller's history keeps its signatures and redacted blocks.
	assert.Equal(t, "sig-abc", history[1].Content[0].Signature)
	assert.Equal(t, "redacted-blob", history[2].Content[0].Signature)
	require.Len(t, history, 4)
}

func TestMemoryJobWithSignedThinkingHistory(t *testing.T) {
	job := memoryPersistenceJob{
		userID:            "user-1",
		userMessage:       "What did I name it?",
		assistantResponse: "Helix.",
		history:           signedThinkingHistory(),
	}
	outcome, err := job.run(t.Context())
	require.NoError(t, err)
	// A nil extractor stores nothing, but the job must get past the history
	// encode instead of failing with history_encode_error.
	assert.NotEqual(t, "extraction_failed", outcome.Status)
	assert.NotEqual(t, "history_encode_error", outcome.Reason)
}
