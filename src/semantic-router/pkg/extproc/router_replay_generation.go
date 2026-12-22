package extproc

import (
	"github.com/tidwall/gjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

// The last served wire, not the ingress request, determines the actual limits.
type replayGenerationLimits struct {
	output    int64
	reasoning *int
	multiple  bool
}

func generationLimits(body []byte, format llmprotocol.WireFormat) replayGenerationLimits {
	var limits replayGenerationLimits
	switch format {
	case llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIResponsesV1:
		limits.output = providerOutputLimit(body)
	default:
		return limits
	}
	if format == llmprotocol.OpenAIChatV1 {
		limits.multiple = gjson.GetBytes(body, "n").Int() > 1
		if budget := gjson.GetBytes(body, "thinking_token_budget"); budget.Type == gjson.Number && budget.Int() >= 0 {
			limits.reasoning = replayIntPtr(int(budget.Int()))
		}
	}
	return limits
}

func recordGenerationAccounting(ctx *RequestContext, accounting *store.CostAccounting, usage responseUsageMetrics) {
	if ctx == nil || ctx.LooperStreamingActive {
		return
	}
	limits := ctx.dispatchLimits
	if limits.output == 0 && limits.reasoning == nil {
		return
	}
	result := &store.GenerationAccounting{OutputLimit: limits.output, ReasoningBudget: limits.reasoning}
	accounting.Generation = result
	response := ctx.SemanticResponse
	if ctx.StreamingAborted || response == nil || response.Error != nil || limits.multiple || len(response.Alternatives) != 0 {
		return
	}
	stop := response.StopReason
	if state := ctx.SemanticStreamState; state != nil {
		if !state.delivered() {
			return
		}
		stop = state.stop
	}
	switch stop {
	case "", llmprotocol.StopUnknown, llmprotocol.StopCanceled, llmprotocol.StopError:
		return
	}
	truncated := llmprotocol.StopsAtOutputLimit(stop) ||
		llmprotocol.ToolCallStopAtOutputLimit(stop, response.Usage, limits.output)
	result.Truncated = llmprotocol.Bool(truncated)
	result.NoAnswer = llmprotocol.Bool(!responseHasAnswer(ctx))
	if limits.reasoning == nil || usage.invalid || response.Usage.State != llmprotocol.UsageAvailable {
		return
	}
	count, reported, valid := authoritativeTerminalTokenCount(response.Usage.OutputReasoning)
	if valid && reported && count <= usage.completionTokens && count == usage.reasoningTokens {
		accounting.ReasoningTokens = replayIntPtr(count)
		result.ReasoningBudgetReached = llmprotocol.Bool(count >= *limits.reasoning)
	}
}

func responseHasAnswer(ctx *RequestContext) bool {
	if state := ctx.SemanticStreamState; state != nil {
		return state.sawAnswer
	}
	for _, item := range ctx.SemanticResponse.Output {
		for i := range item.Content {
			block := &item.Content[i]
			if streamEventCarriesAnswer(llmprotocol.Event{Content: block, ToolCall: block.ToolCall}) {
				return true
			}
		}
	}
	return false
}
