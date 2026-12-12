package extproc

import "github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"

// takeNeutralResponseUsage consumes provider-reported usage from the response
// already decoded by the neutral protocol engine. Estimated request tokens are
// never substituted for missing terminal evidence.
func (r *OpenAIRouter) takeNeutralResponseUsage(ctx *RequestContext) responseUsageMetrics {
	if r == nil || ctx == nil || ctx.SemanticResponse == nil {
		return invalidResponseTerminalUsage("authoritative_usage_missing")
	}
	usage := withAudioArtifact(responseUsageFromSemanticUsage(ctx.SemanticResponse.Usage), ctx.SemanticResponse)
	if ctx.LooperStreamingActive && !usage.invalid {
		usage.promptTokens += int(ctx.LooperIntermediateUsage.PromptTokens)
		usage.completionTokens += int(ctx.LooperIntermediateUsage.CompletionTokens)
		usage.totalTokens += int(ctx.LooperIntermediateUsage.TotalTokens)
		// The usage now spans the Looper's calls; the last call's charge is
		// not their cost, nor its reasoning theirs.
		usage.billedCost, usage.reasoningTokens = nil, 0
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
	output, outputReported, outputOK := authoritativeTerminalTokenCount(usage.OutputTotal)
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
		completionAudioTokens: outputAudioTokens(usage.OutputAudio),
		totalTokens:           total, totalTokensReported: totalReported,
		cachedPromptTokens: cacheRead, cachedPromptTokensReported: cacheReadReported,
		cacheWriteTokens: cacheWrite, cacheWriteTokensReported: cacheWriteReported,
		cacheWrite5mTokens: cacheWrite5m, cacheWrite5mTokensReported: cacheWrite5mReported,
		cacheWrite1hTokens: cacheWrite1h, cacheWrite1hTokensReported: cacheWrite1hReported,
		billedCost:      llmprotocol.ProviderBilledCost(usage.BilledCost),
		reasoningTokens: reasoning,
	})
}

// outputAudioTokens reads how many of the output tokens are audio. The count
// annotates the output total rather than adding to it, so a malformed one
// leaves the price inexact at worst, never the total wrong.
func outputAudioTokens(count llmprotocol.TokenCount) int {
	if count.Value == nil || *count.Value <= 0 {
		return 0
	}
	if *count.Value > int64(^uint(0)>>1) {
		return 0
	}
	return int(*count.Value)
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
