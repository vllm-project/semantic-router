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
// the sum of several calls (a streaming Looper, a structured output pass), or
// a prompt that dispatch changed after the count.
func recordPromptCountRatio(ctx *RequestContext, usage responseUsageMetrics) {
	if ctx == nil || usage.promptTokens < minComparedPromptTokens || len(ctx.RequestDemandSnapshots) == 0 {
		return
	}
	counted := ctx.RequestDemandSnapshots[len(ctx.RequestDemandSnapshots)-1]
	if counted.Stage != requestDemandStageProviderBound || ctx.ResponsePath != "" || ctx.LooperStreamingActive ||
		ctx.structuredOutputPass != nil && ctx.structuredOutputPass.answered ||
		providerChangesPrompt(ctx.SemanticRequest) || dispatchChangedPrompt(ctx) {
		return
	}
	metrics.RecordPromptCountRatio(ctx.RequestModel, counted.CountingSource, counted.PromptTokens, usage.promptTokens)
}

// dispatchChangedPrompt reports a request sent with another prompt than the
// one counted, such as a tool_choice none request, which a Chat backend
// receives without its tools.
func dispatchChangedPrompt(ctx *RequestContext) bool {
	if ctx.responseGroundingRequest == nil {
		return false
	}
	counted, countedReserve := promptParts(ctx.SemanticRequest)
	sent, sentReserve := promptParts(ctx.responseGroundingRequest)
	return countedReserve != sentReserve || !slices.Equal(counted, sent)
}

// providerChangesPrompt reports a request whose provider reads another prompt
// than the one it carries: with a conversation the provider holds or the
// results of its own tools added, cut to fit, or with context edits applied.
func providerChangesPrompt(request *llmprotocol.Request) bool {
	return request == nil || request.PreviousResponseID != "" || request.ConversationID != "" ||
		request.Truncation == llmprotocol.TruncationAuto ||
		len(request.ContextManagement) > 0 && !noopAnthropicContextManagement(request.ContextManagement) ||
		slices.ContainsFunc(request.Tools, func(tool llmprotocol.Tool) bool { return tool.Kind == llmprotocol.ToolKindServer })
}
