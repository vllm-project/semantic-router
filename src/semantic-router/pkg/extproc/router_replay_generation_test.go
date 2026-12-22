package extproc

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestReplayGenerationUsesServedLimitsAndTerminalEvidence(t *testing.T) {
	router := &OpenAIRouter{}
	ctx := &RequestContext{
		dispatchLimits: generationLimits([]byte(`{"max_completion_tokens":512,"thinking_token_budget":128}`), llmprotocol.OpenAIChatV1),
		SemanticResponse: &llmprotocol.Response{StopReason: llmprotocol.StopMaxTokens, Usage: llmprotocol.Usage{
			State:           llmprotocol.UsageAvailable,
			OutputReasoning: llmprotocol.TokenCount{Value: llmprotocol.Int64(128), Provenance: llmprotocol.UsageAuthoritative},
		}, Output: []llmprotocol.OutputItem{{Content: []llmprotocol.Content{{Kind: llmprotocol.ContentReasoning, Text: "private"}}}}},
	}
	usage := responseUsageMetrics{completionTokens: 128, reasoningTokens: 128}
	observed := router.buildReplayUsageCost(ctx, usage).CostAccounting
	require.Equal(t, 128, *observed.ReasoningTokens)
	g := observed.Generation
	require.Equal(t, int64(512), g.OutputLimit)
	require.Equal(t, 128, *g.ReasoningBudget)
	require.True(t, *g.ReasoningBudgetReached)
	require.True(t, *g.Truncated)
	require.True(t, *g.NoAnswer)

	ctx.SemanticResponse.StopReason = llmprotocol.StopToolCall
	ctx.SemanticResponse.Output[0].Content = []llmprotocol.Content{{Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{Name: "lookup"}}}
	ctx.SemanticResponse.Usage.OutputReasoning = llmprotocol.TokenCount{}
	usage.reasoningTokens = 0
	g = router.buildReplayUsageCost(ctx, usage).CostAccounting.Generation
	require.Nil(t, g.ReasoningBudgetReached)
	require.False(t, *g.NoAnswer)
	require.False(t, *g.Truncated)

	ctx.SemanticStreamState = &semanticResponseStreamState{stop: llmprotocol.StopEndTurn, terminal: true, sawAnswer: true}
	ctx.SemanticResponse.Usage.OutputReasoning = llmprotocol.TokenCount{Value: llmprotocol.Int64(0), Provenance: llmprotocol.UsageAuthoritative}
	g = router.buildReplayUsageCost(ctx, usage).CostAccounting.Generation
	require.False(t, *g.ReasoningBudgetReached)
	require.False(t, *g.NoAnswer)
	ctx.StreamingAborted = true
	g = router.buildReplayUsageCost(ctx, usage).CostAccounting.Generation
	require.Nil(t, g.NoAnswer)
	require.Nil(t, g.Truncated)
	require.Nil(t, g.ReasoningBudgetReached)
	ctx.LooperStreamingActive = true
	require.Nil(t, router.buildReplayUsageCost(ctx, usage).CostAccounting.Generation)
}

func TestGenerationEvidenceDoesNotSumChoicesOrCarryFallbackLimits(t *testing.T) {
	ctx := &RequestContext{SemanticResponse: &llmprotocol.Response{StopReason: llmprotocol.StopEndTurn}}
	ctx.dispatchLimits = generationLimits([]byte(`{"n":2,"thinking_token_budget":256}`), llmprotocol.OpenAIChatV1)
	router := &OpenAIRouter{}
	g := router.buildReplayUsageCost(ctx, responseUsageMetrics{}).CostAccounting.Generation
	require.Nil(t, g.ReasoningBudgetReached)
	require.Nil(t, g.NoAnswer)
	ctx.dispatchLimits = generationLimits([]byte(`{"max_output_tokens":512}`), llmprotocol.OpenAIResponsesV1)
	g = router.buildReplayUsageCost(ctx, responseUsageMetrics{}).CostAccounting.Generation
	require.Nil(t, g.ReasoningBudget)
	require.Equal(t, int64(512), g.OutputLimit)
}
