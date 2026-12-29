package extproc

import (
	"encoding/json"
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// clientReasoningEffort is the effort a client request sets for its answer: a
// Chat or Responses reasoning effort, a Messages output_config.effort, a chat
// template reasoning_effort, "budget" for a thinking budget alone, or "none"
// for thinking turned off, as Claude Code's housekeeping calls do. It is ""
// for a request that sets none.
func clientReasoningEffort(request llmprotocol.Request) string {
	if request.ReasoningEffort != "" {
		return request.ReasoningEffort
	}
	if request.ReasoningMode == llmprotocol.ReasoningModeDisabled {
		return "none"
	}
	var kwargs map[string]json.RawMessage
	if json.Unmarshal(request.ChatTemplateKwargs, &kwargs) == nil {
		var effort string
		if json.Unmarshal(kwargs["reasoning_effort"], &effort) == nil && effort != "" {
			return effort
		}
	}
	if request.ReasoningBudgetTokens != nil {
		return "budget"
	}
	return ""
}

// keepsClientEffort reports whether a request keeps the reasoning its client
// set instead of its decision's: the client set an effort, and the
// reasoning_effort_policy of its entrypoint, or of providers.defaults, is
// when_client_unset.
func (r *OpenAIRouter) keepsClientEffort(ctx *RequestContext) bool {
	if ctx == nil || ctx.clientReasoningEffort == "" || r == nil {
		return false
	}
	return r.Config.ReasoningEffortPolicyFor(ctx.entrypoint) == config.ReasoningEffortWhenClientUnset
}

// passesReasoningThrough reports whether the Router writes no reasoning of
// its own for a request: its policy is never, so a decision's use_reasoning
// and reasoning_effort, the clamp to a family's levels and effort steps past
// a ladder's ends all leave it alone, as for a model without a reasoning
// family.
func (r *OpenAIRouter) passesReasoningThrough(ctx *RequestContext) bool {
	return ctx != nil && r != nil && r.Config != nil &&
		r.Config.ReasoningEffortPolicyFor(ctx.entrypoint) == config.ReasoningEffortNever
}

// keepsClientThinkingOff reports whether a request keeps its client's thinking
// off: the effort it keeps is none.
func (r *OpenAIRouter) keepsClientThinkingOff(ctx *RequestContext) bool {
	return r.keepsClientEffort(ctx) && ctx.clientReasoningEffort == "none"
}

// keepThinkingOff sends a kept effort of none to a Messages model as thinking
// disabled, since Messages has no effort of none, and reports whether that
// changed the request.
func keepThinkingOff(request *llmprotocol.Request) bool {
	if request.ReasoningEffort == "" && request.ReasoningMode == llmprotocol.ReasoningModeDisabled &&
		request.ReasoningBudgetTokens == nil && request.ReasoningDisplay == "" && request.ReasoningPrefixMismatch == "" {
		return false
	}
	request.ReasoningEffort, request.ReasoningMode = "", llmprotocol.ReasoningModeDisabled
	request.ReasoningBudgetTokens, request.ReasoningDisplay, request.ReasoningPrefixMismatch = nil, "", ""
	return true
}

// keepClientReasoning makes the request's reasoning the client's: on at the
// client's effort, or off for an effort of none.
func keepClientReasoning(ctx *RequestContext) {
	ctx.VSRReasoningMode, ctx.VSRReasoningReason = "on", ""
	if ctx.clientReasoningEffort == "none" {
		ctx.VSRReasoningMode = "off"
	}
	ctx.keptClientEffort = true
}

// effortOrder orders the efforts a family's levels name, lowest first.
var effortOrder = []string{"minimal", "low", "medium", "high", "xhigh", "max"}

// effortTheModelAccepts is the effort a model that accepts levels is sent for
// effort: the effort itself when levels list it, else the highest level below
// it, else the lowest level. A model that rejects an effort it does not list,
// as Qwen3.8-Flash-Next answers 400 to high, still answers. No levels, none
// and an effort outside effortOrder keep the effort.
func effortTheModelAccepts(levels []string, effort string) string {
	requested := slices.Index(effortOrder, effort)
	if len(levels) == 0 || requested < 0 || slices.Contains(levels, effort) {
		return effort
	}
	below, lowest := "", ""
	for _, level := range levels {
		rank := slices.Index(effortOrder, level)
		if rank < 0 {
			continue
		}
		if rank < requested && (below == "" || rank > slices.Index(effortOrder, below)) {
			below = level
		}
		if lowest == "" || rank < slices.Index(effortOrder, lowest) {
			lowest = level
		}
	}
	if below != "" {
		return below
	}
	if lowest != "" {
		return lowest
	}
	return effort
}

// keepClientEffort sends model the request at the client's effort, as model
// accepts it: its family's levels that every provider binding of model takes,
// the same set a ladder steps through. It reports whether that changed the
// request.
func (r *OpenAIRouter) keepClientEffort(request *llmprotocol.Request, model string) bool {
	accepted := effortTheModelAccepts(r.acceptedEfforts(model), request.ReasoningEffort)
	if accepted == request.ReasoningEffort {
		return false
	}
	request.ReasoningEffort = accepted
	return true
}

// reasoningEffortSource is where the effort a request was sent with came
// from: the client, when the request kept the client's effort or was sent the
// effort the client set, else the route.
func reasoningEffortSource(ctx *RequestContext) string {
	if ctx.keptClientEffort || ctx.clientReasoningEffort != "" && ctx.dispatchReasoningEffort == ctx.clientReasoningEffort {
		return "client"
	}
	return "route"
}
