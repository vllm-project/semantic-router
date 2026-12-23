package extproc

import (
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
)

// minComparedPromptTokens leaves short prompts out of the count ratio: there
// the reserves for the chat template outweigh what the tokenizer got wrong.
const minComparedPromptTokens = 1000

// recordPromptCountRatio compares the provider_bound count with the prompt
// tokens the provider reported for that same request. Usage that covers
// another prompt records nothing: a reply that is not the primary provider's,
// or the sum of several calls (a streaming Looper, a structured output pass).
func recordPromptCountRatio(ctx *RequestContext, usage responseUsageMetrics) {
	if ctx == nil || usage.promptTokens < minComparedPromptTokens || len(ctx.RequestDemandSnapshots) == 0 {
		return
	}
	counted := ctx.RequestDemandSnapshots[len(ctx.RequestDemandSnapshots)-1]
	if counted.Stage != requestDemandStageProviderBound || ctx.ResponsePath != "" || ctx.LooperStreamingActive ||
		ctx.structuredOutputPass != nil && ctx.structuredOutputPass.answered || providerChangesPrompt(ctx.SemanticRequest) {
		return
	}
	metrics.RecordPromptCountRatio(ctx.RequestModel, counted.CountingSource, counted.PromptTokens, usage.promptTokens)
}

// providerChangesPrompt reports a request whose provider reads another prompt
// than the one it carries: with a conversation the provider holds or the
// results of its own tools added, or cut to fit.
func providerChangesPrompt(request *llmprotocol.Request) bool {
	return request == nil || request.PreviousResponseID != "" || request.ConversationID != "" ||
		request.Truncation == llmprotocol.TruncationAuto ||
		slices.ContainsFunc(request.Tools, func(tool llmprotocol.Tool) bool { return tool.Kind == llmprotocol.ToolKindServer })
}
