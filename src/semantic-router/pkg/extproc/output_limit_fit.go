package extproc

import (
	"context"
	"math"

	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// minFittedOutputTokens is the least output limit the Router lowers a
// request's to. A window with less room beside the input is one the request
// is too big for, which the context window checks decide.
const minFittedOutputTokens = 1024

// minAnthropicThinkingBudget is the least thinking budget Anthropic takes.
const minAnthropicThinkingBudget = 1024

const fittedOutputLimitReason = "lowered to what the model's context window holds beside the input"

// fitOutputLimit is fitCountedOutputLimit for a request no window check
// counted: tokenizer counts its input, and only when its UTF-8 bytes and its
// limit could overrun the window. A request with media or truncation keeps
// its limit: the Router cannot count the one, and the backend shortens the
// other.
func (r *OpenAIRouter) fitOutputLimit(
	ctx context.Context,
	request *llmprotocol.Request,
	format llmprotocol.WireFormat,
	window int,
	tokenizer modelTokenizer,
) error {
	limit := request.Sampling.MaxOutputTokens
	if limit == nil || window <= 0 || tokenizer.encoding == nil || requestCarriesMedia(request) ||
		request.Truncation != "" && request.Truncation != "disabled" {
		return nil
	}
	if *limit <= r.outputCeiling(window)-int64(contextByteBound(request, nil)) {
		return nil
	}
	count, err := countPromptTokensContext(ctx, tokenizer.encoding, request)
	if err != nil {
		return err
	}
	r.fitCountedOutputLimit(request, format, window, count)
	return nil
}

// fitCountedOutputLimit lowers request's output limit to what window holds
// beside its input of count tokens, less context_window.margin of the window,
// when the limit would overrun the window and at least minFittedOutputTokens
// remain, and reports whether it did. It never raises a limit. Toward
// Messages, whose thinking budget must stay below the limit, an enabled
// budget comes down in proportion, and with no budget that Anthropic takes
// left below the limit both stay as they are.
func (r *OpenAIRouter) fitCountedOutputLimit(request *llmprotocol.Request, format llmprotocol.WireFormat, window, count int) bool {
	limit := request.Sampling.MaxOutputTokens
	if limit == nil || window <= 0 {
		return false
	}
	fitted := r.outputCeiling(window) - int64(count)
	if fitted < minFittedOutputTokens || *limit <= fitted {
		return false
	}
	budget := request.ReasoningBudgetTokens
	if format == llmprotocol.AnthropicMessagesV1 && budget != nil && *budget >= fitted &&
		(request.ReasoningMode == "" || request.ReasoningMode == llmprotocol.ReasoningModeEnabled) {
		share := max(minAnthropicThinkingBudget, int64(float64(fitted)*float64(*budget)/float64(*limit)))
		if share >= fitted {
			return false
		}
		budget = &share
	}
	request.Sampling.MaxOutputTokens, request.ReasoningBudgetTokens = &fitted, budget
	request.Generation++
	return true
}

// outputCeiling is window less context_window.margin of it.
func (r *OpenAIRouter) outputCeiling(window int) int64 {
	return int64(window) - int64(math.Ceil(float64(window)*r.Config.ContextWindow.EffectiveMargin()))
}

func providerOutputLimit(body []byte) int64 {
	for _, field := range upstreamOutputLimitFields {
		if value := gjson.GetBytes(body, field); value.Type == gjson.Number && value.Int() > 0 {
			return value.Int()
		}
	}
	return 0
}

// A render or a final window fit can lower the total after provider adaptation.
// As in llmprotocol.CapOutputTokens, leave room for at least one answer token.
func fitProviderReasoningBudget(body []byte, total int64) ([]byte, error) {
	value := gjson.GetBytes(body, "thinking_token_budget")
	if total > 0 && value.Type == gjson.Number && value.Int() >= total {
		return sjson.SetBytes(body, "thinking_token_budget", total-1)
	}
	return body, nil
}

// fitBodyOutputLimit writes request's output limit, and its thinking budget
// toward Messages, into body, under whichever names its API and provider use.
func fitBodyOutputLimit(body []byte, request *llmprotocol.Request) ([]byte, error) {
	var err error
	for _, field := range upstreamOutputLimitFields {
		if !gjson.GetBytes(body, field).Exists() {
			continue
		}
		if body, err = sjson.SetBytes(body, field, *request.Sampling.MaxOutputTokens); err != nil {
			return nil, err
		}
	}
	if request.ReasoningBudgetTokens != nil && gjson.GetBytes(body, "thinking.budget_tokens").Exists() {
		body, err = sjson.SetBytes(body, "thinking.budget_tokens", *request.ReasoningBudgetTokens)
	}
	if err != nil {
		return nil, err
	}
	return fitProviderReasoningBudget(body, *request.Sampling.MaxOutputTokens)
}

// reportFittedOutputLimit tells the client, in x-vsr-warnings, that its output
// limit was lowered, and the log by how much.
func reportFittedOutputLimit(ctx *RequestContext, target llmprotocol.WireFormat, model string, requested, fitted int64) {
	if ctx == nil || ctx.contextPreview {
		return
	}
	appendRequestProjectionDiagnostics(ctx, llmprotocol.Diagnostics{{
		Source: ctx.SourceFormat, Target: target, Field: clientFieldsOf(ctx).output,
		Action: llmprotocol.DiagnosticApproximated, Reason: fittedOutputLimitReason,
	}})
	logging.ComponentEvent("extproc", "output_limit_fitted", map[string]interface{}{
		"request_id": ctx.RequestID,
		"model":      model,
		"requested":  requested,
		"fitted":     fitted,
	})
}
