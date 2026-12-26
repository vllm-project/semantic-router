package extproc

import (
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

// decisionOutputReserve is the explicit output limit the decision's backend
// receives: the client's max_tokens, max_completion_tokens or
// max_output_tokens after the decision's request_params default, block or
// cap it. It is zero for a request without one and for an automatic limit,
// which is resolved against each model's rendered prompt instead.
func decisionOutputReserve(ctx *RequestContext) int {
	if ctx == nil || ctx.SemanticRequest == nil {
		return 0
	}
	view, err := selection.EffectiveCandidateRequest(ctx.SemanticRequest, contextDecision(ctx))
	if err != nil || view == nil || view.Sampling.AutomaticOutput {
		return 0
	}
	reserve, source := requestOutputReserve(view)
	if source != requestDemandOutputReserveExplicit {
		return 0
	}
	return reserve
}

// outputReserveVerdict judges whether model's window holds the request's
// prompt beside reserve output tokens. Final admission (admitFinalRequest)
// judges the prompt against the window less the reserve, on the byte bound
// and then the Router's count with its band; this is the same judgment
// before selection. Without a count, as for media, the routing estimate
// decides, as it does for the prompt alone. A model whose window is unknown
// fits. It records nothing: the prompt's own window check keeps its log line
// and metric.
func (r *OpenAIRouter) outputReserveVerdict(
	ctx *RequestContext, decision *config.Decision, model string, estimate, reserve int,
) contextWindowVerdict {
	window := r.contextWindowSize(model)
	if window <= 0 || reserve <= 0 {
		return contextFits
	}
	available := window - reserve
	if available < 0 {
		return contextExceeds
	}
	if ctx != nil && ctx.SemanticRequest != nil {
		if requestContextByteBound(ctx, decision) < available {
			return contextFits
		}
		if tokens, kind, ok := r.contextTokens(ctx, decision, model); ok {
			return r.bandVerdict(available, tokens, kind)
		}
	}
	if llmprotocol.SaturatingTokenSum(estimate, reserve) > window {
		return contextLikelyExceeds
	}
	return contextFits
}

// keepOutputReserveModelRefs keeps, of the candidates whose windows hold the
// request's prompt, those that also hold the decision's output limit beside
// it, so that selection never picks a model final admission must turn away.
// When that would leave none that can serve the request, or fewer than the
// decision needs, the candidates stay as they were: the request then fails, or
// final admission decides each candidate, as before. The client's output
// limit is never lowered here.
//
// A turn whose model is already named keeps its candidates too: a held tool
// turn, a retention move, and a tool loop or provider state that protection
// binds to the model that served it. Without that model they fail closed with
// no_eligible_model, a 503 an agent retries as sent, where final admission
// answers context_length_exceeded or takes a turn it may move to the next
// candidate.
//
// So does a decision whose executor writes its own calls (executorWritesCalls):
// the request judged here is not the one its models get.
func (r *OpenAIRouter) keepOutputReserveModelRefs(
	ctx *RequestContext, eligible []config.ModelRef, contextTokens, minimum int, decisionName string,
) []config.ModelRef {
	reserve := decisionOutputReserve(ctx)
	if reserve <= 0 || len(eligible) == 0 {
		return eligible
	}
	if _, moving := ctx.retentionMoves[decisionName]; moving || ctx.toolTurnHold != nil || r.executorWritesCalls(contextDecision(ctx)) {
		return eligible
	}
	kept := make([]config.ModelRef, 0, len(eligible))
	for _, ref := range eligible {
		if !r.outputReserveVerdict(ctx, contextDecision(ctx), ref.Model, contextTokens, reserve).excludes() {
			kept = append(kept, ref)
		}
	}
	if len(kept) == len(eligible) || r.protectionBindsModel(ctx, decisionName, eligible) {
		return eligible
	}
	capable := r.capableModelRefCount(kept, ctx)
	applied := capable > 0 && (capable >= minimum || capable >= r.capableModelRefCount(eligible, ctx))
	if !ctx.contextPreview {
		logging.ComponentEvent("extproc", "decision_models_output_reserve_filtered", map[string]interface{}{
			"request_id":            ctx.RequestID,
			"decision":              decisionName,
			"context_tokens":        contextTokens,
			"output_reserve_tokens": reserve,
			"excluded_candidates":   len(eligible) - len(kept),
			"eligible_candidates":   len(kept),
			"applied":               applied,
		})
	}
	if !applied {
		return eligible
	}
	return kept
}

// executorWritesCalls reports whether decision runs an executor that writes its
// models' calls itself, without the client's tools or under its own output
// limit. It also counts on its pool: a workflow names its workers and resumes
// only with the ones it was stored with, and a Fusion quorum larger than the
// panel is a configuration error. Final admission judges each of its calls. An
// escalation sends its models the client's request.
func (r *OpenAIRouter) executorWritesCalls(decision *config.Decision) bool {
	return r.shouldUseLooper(decision) && decision.Algorithm.Type != config.DecisionAlgorithmEscalate
}
