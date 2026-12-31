package extproc

import (
	"context"
	"math"

	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

const (
	// minAnswerTokens is the most room for an answer that a window has to leave
	// beside the input (answerRoom).
	minAnswerTokens = 4096
	// ampleOutputTokens is as much output as agents ask for. A lowered limit
	// above it leaves room for what a proxy count may be low.
	ampleOutputTokens = 32768
)

// minAnthropicThinkingBudget is the least thinking budget Anthropic takes.
const minAnthropicThinkingBudget = 1024

const fittedOutputLimitReason = "lowered to what the model's context window holds beside the input"

// answerRoom is the output tokens that window has to hold beside an input: no
// more than the request's limit, and an eighth of a small window. With less, the
// input is too long for the model.
func answerRoom(limit, window int) int {
	return min(limit, minAnswerTokens, window/8)
}

// fitOutputLimit is fitCountedOutputLimit for a request that no window check
// counted: tokenizer counts its input, and only when its UTF-8 bytes and its
// limit could overrun the window. A backend that shortens the input itself gets
// the limit as sent, unless it is as large as the window.
func (r *OpenAIRouter) fitOutputLimit(
	ctx context.Context,
	request *llmprotocol.Request,
	format llmprotocol.WireFormat,
	window int,
	tokenizer modelTokenizer,
) error {
	limit := request.Sampling.MaxOutputTokens
	if limit == nil || window <= 0 || tokenizer.encoding == nil ||
		backendShortensInput(request) && *limit < int64(window) {
		return nil
	}
	if *limit <= r.outputCeiling(window)-int64(contextByteBound(request, nil)) {
		return nil
	}
	count, err := countPromptTokensContext(ctx, tokenizer.encoding, request)
	if err != nil {
		return err
	}
	media := 0
	if requestCarriesMedia(request) {
		estimate := llmprotocol.EstimateInput(request)
		media = llmprotocol.SaturatingTokenSum(estimate.ImageTokens, estimate.FileTokens)
	}
	r.fitCountedOutputLimit(request, format, window, count, media, tokenizer.kind)
	return nil
}

// backendShortensInput reports a request that has its backend drop the oldest
// input when the window cannot hold it all.
func backendShortensInput(request *llmprotocol.Request) bool {
	return request.Truncation != "" && request.Truncation != "disabled"
}

// fitCountedOutputLimit lowers request's output limit to what window holds
// beside its input of count tokens, and about media more, less
// context_window.margin of the window, and reports whether it did. It never
// raises a limit, nor lowers one below the room for an answer. Where the count
// leaves less than that, a limit that overruns the window for certain comes down
// to the room, and any other stays: the backend decides. A proxy count and the
// estimate of media may be low, so down to ampleOutputTokens the limit leaves
// room for that too.
func (r *OpenAIRouter) fitCountedOutputLimit(
	request *llmprotocol.Request, format llmprotocol.WireFormat, window, count, media int, kind contextCountKind,
) bool {
	limit := request.Sampling.MaxOutputTokens
	if limit == nil || window <= 0 {
		return false
	}
	input, room := llmprotocol.SaturatingTokenSum(count, media), int64(answerRoom(int(*limit), window))
	left := r.outputCeiling(window) - int64(input)
	if r.bandVerdict(window-int(*limit), count, kind) == contextExceeds {
		left = max(left, room)
	}
	if left < room || *limit <= left {
		return false
	}
	if media > 0 {
		kind = contextCountProxy
	}
	certain := int64(window) - int64(math.Ceil(float64(input)*(1+r.contextMargin(kind))))
	return lowerOutputLimit(request, format, min(left, max(certain, ampleOutputTokens)))
}

// lowerOutputLimit sets request's output limit to fitted, which is below it.
// Toward Messages, whose thinking budget must stay below the limit, an enabled
// budget comes down in proportion, and with no budget that Anthropic takes left
// below the limit both stay as they are.
func lowerOutputLimit(request *llmprotocol.Request, format llmprotocol.WireFormat, fitted int64) bool {
	limit, budget := request.Sampling.MaxOutputTokens, request.ReasoningBudgetTokens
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
	return body, err
}

// reportFittedOutputLimit logs that an output limit was lowered, and by how much,
// and tells a client that set it, in x-vsr-warnings.
func reportFittedOutputLimit(ctx *RequestContext, target llmprotocol.WireFormat, model string, requested, fitted int64) {
	if ctx == nil || ctx.contextPreview {
		return
	}
	if !ctx.routeOutputLimit {
		appendRequestProjectionDiagnostics(ctx, llmprotocol.Diagnostics{{
			Source: ctx.SourceFormat, Target: target, Field: clientFieldsOf(ctx).output,
			Action: llmprotocol.DiagnosticApproximated, Reason: fittedOutputLimitReason,
		}})
	}
	ctx.observeProjection(func() {
		logging.ComponentEvent("extproc", "output_limit_fitted", map[string]interface{}{
			"request_id": ctx.RequestID,
			"model":      model,
			"requested":  requested,
			"fitted":     fitted,
		})
	})
}
