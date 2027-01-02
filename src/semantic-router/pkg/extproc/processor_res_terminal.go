package extproc

import "github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"

// takeNeutralResponseUsage consumes provider-reported usage from the response
// already decoded by the neutral protocol engine. Estimated request tokens are
// never substituted for missing terminal evidence.
func (r *OpenAIRouter) takeNeutralResponseUsage(ctx *RequestContext) responseUsageMetrics {
	if r == nil || ctx == nil || ctx.SemanticResponse == nil {
		return invalidResponseTerminalUsage("authoritative_usage_missing")
	}
	return neutralResponseUsage(ctx, ctx.SemanticResponse.Usage)
}

// upstreamSpanUsage is the usage the upstream span reports for usage, the
// request's settled usage: a structured output pass that replaced the answer
// made a second call, which the first call's span does not own, and neither
// does it own the Looper's intermediate calls that the settled usage adds.
func upstreamSpanUsage(ctx *RequestContext, usage responseUsageMetrics) responseUsageMetrics {
	if ctx == nil || ctx.structuredOutputPass == nil || !ctx.structuredOutputPass.answered {
		return usage
	}
	return responseUsageFromSemanticUsage(ctx.structuredOutputPass.firstUsage)
}

func neutralResponseUsage(ctx *RequestContext, semanticUsage llmprotocol.Usage) responseUsageMetrics {
	usage := responseUsageFromSemanticUsage(semanticUsage)
	if ctx.LooperStreamingActive && !usage.invalid {
		usage.promptTokens += int(ctx.LooperIntermediateUsage.PromptTokens)
		usage.completionTokens += int(ctx.LooperIntermediateUsage.CompletionTokens)
		usage.totalTokens += int(ctx.LooperIntermediateUsage.TotalTokens)
		if cached := int(ctx.LooperIntermediateUsage.CachedInputTokens); cached > 0 {
			usage.cachedPromptTokens += cached
			usage.cachedPromptTokensReported = true
		}
		if written := int(ctx.LooperIntermediateUsage.CacheWriteTokens); written > 0 {
			usage.cacheWriteTokens += written
			usage.cacheWriteTokensReported = true
		}
		// The usage now spans the Looper's calls; the last call's charge is
		// not their cost, nor its reasoning theirs, and its missing write count
		// does not make the sum a reads-only receipt.
		usage.billedCost, usage.reasoningTokens = nil, 0
		usage.cacheCountsAggregated = true
	}
	return usage
}

func invalidResponseTerminalUsage(reason string) responseUsageMetrics {
	return responseUsageMetrics{invalid: true, invalidReason: reason}
}

func responseUsageFromSemanticUsage(usage llmprotocol.Usage) responseUsageMetrics {
	if usage.State != llmprotocol.UsageAvailable {
		return invalidResponseTerminalUsage("authoritative_usage_invalid")
	}
	input, inputReported, inputOK := authoritativeTerminalTokenCount(usage.InputTotal)
	output, outputReported, outputOK := settlementOutputTokenCount(usage)
	total, totalReported, totalOK := settlementTotalTokenCount(usage, input, output)
	cacheRead, cacheReadReported, cacheReadOK := authoritativeTerminalTokenCount(usage.InputCacheRead)
	cacheWrite, cacheWriteReported, cacheWriteOK := authoritativeTerminalTokenCount(usage.InputCacheWrite)
	cacheWrite5m, cacheWrite5mReported, cacheWrite5mOK := authoritativeTerminalTokenCount(usage.InputCacheWrite5m)
	cacheWrite1h, cacheWrite1hReported, cacheWrite1hOK := authoritativeTerminalTokenCount(usage.InputCacheWrite1h)
	if !inputOK || !outputOK || !totalOK || !cacheReadOK || !cacheWriteOK ||
		!cacheWrite5mOK || !cacheWrite1hOK ||
		!inputReported || !outputReported {
		return invalidResponseTerminalUsage("response_terminal_invalid")
	}
	reasoning, _, reasoningOK := authoritativeTerminalTokenCount(usage.OutputReasoning)
	if !reasoningOK || reasoning > output {
		reasoning = 0
	}
	return normalizeResponseUsage(responseUsageMetrics{
		promptTokens: input, promptTokensReported: inputReported,
		completionTokens: output, completionTokensReported: outputReported,
		totalTokens: total, totalTokensReported: totalReported,
		cachedPromptTokens: cacheRead, cachedPromptTokensReported: cacheReadReported,
		cacheWriteTokens: cacheWrite, cacheWriteTokensReported: cacheWriteReported,
		cacheWrite5mTokens: cacheWrite5m, cacheWrite5mTokensReported: cacheWrite5mReported,
		cacheWrite1hTokens: cacheWrite1h, cacheWrite1hTokensReported: cacheWrite1hReported,
		billedCost:      llmprotocol.ProviderBilledCost(usage.BilledCost),
		reasoningTokens: reasoning,
	})
}

func authoritativeTerminalTokenCount(count llmprotocol.TokenCount) (int, bool, bool) {
	if count.Value == nil {
		return 0, false, count.Provenance == "" || count.Provenance == llmprotocol.UsageUnknown
	}
	if count.Provenance != llmprotocol.UsageAuthoritative {
		return 0, true, false
	}
	value := *count.Value
	maximum := int64(^uint(0) >> 1)
	if value < 0 || value > maximum {
		return 0, true, false
	}
	return int(value), true, true
}

func settlementOutputTokenCount(usage llmprotocol.Usage) (int, bool, bool) {
	if usage.OutputTotal.Value == nil {
		return 0, false, usage.OutputTotal.Provenance == "" || usage.OutputTotal.Provenance == llmprotocol.UsageUnknown
	}
	value := *usage.OutputTotal.Value
	maximum := int64(^uint(0) >> 1)
	if value < 0 || value > maximum {
		return 0, true, false
	}
	switch usage.OutputTotal.Provenance {
	case llmprotocol.UsageAuthoritative:
		return int(value), true, true
	case llmprotocol.UsageDerived:
		reasoning, reasoningReported, reasoningOK := authoritativeTerminalTokenCount(usage.OutputReasoning)
		other, otherReported, otherOK := authoritativeTerminalTokenCount(usage.OutputOther)
		if !reasoningOK || !otherOK || (!reasoningReported && !otherReported) {
			return 0, true, false
		}
		if reasoning > int(^uint(0)>>1)-other || int(value) != reasoning+other {
			return 0, true, false
		}
		return int(value), true, true
	default:
		return 0, true, false
	}
}

func settlementTotalTokenCount(usage llmprotocol.Usage, input, output int) (int, bool, bool) {
	if usage.Total.Value == nil {
		if input > int(^uint(0)>>1)-output {
			return 0, false, false
		}
		return input + output, true, true
	}
	value := *usage.Total.Value
	maximum := int64(^uint(0) >> 1)
	if value < 0 || value > maximum {
		return 0, true, false
	}
	switch usage.Total.Provenance {
	case llmprotocol.UsageAuthoritative:
		return int(value), true, true
	case llmprotocol.UsageDerived:
		if input > int(^uint(0)>>1)-output || int(value) != input+output {
			return 0, true, false
		}
		return int(value), true, true
	default:
		return 0, true, false
	}
}
