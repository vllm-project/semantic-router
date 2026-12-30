package extproc

import (
	"cmp"
	"encoding/json"
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// clientReasoningEffort is the effort a client request sets for its answer: a
// Chat or Responses reasoning effort, a Messages output_config.effort, a chat
// template reasoning_effort, "budget" for a thinking budget alone, or "none"
// for thinking turned off alone, as Claude Code's housekeeping calls do. One set in the
// conversation comes before the request's own. It is ""
// for a request that sets none.
func clientReasoningEffort(request llmprotocol.Request) string {
	if effort := llmprotocol.EffortInForce(request); effort != "" {
		return effort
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

// keepsClientReasoning reports whether a request goes to its model with the reasoning
// that its client set or left open: no decision chose the model, or the policy says so.
func (r *OpenAIRouter) keepsClientReasoning(ctx *RequestContext, dispatch *providerDispatch) bool {
	return dispatch.decisionName == "" || r.keepsClientEffort(ctx) || r.passesReasoningThrough(ctx)
}

// decisionSetsReasoning reports whether model gets the reasoning of the decision that
// chose it, whatever its client asked for.
func (r *OpenAIRouter) decisionSetsReasoning(ctx *RequestContext, model string) bool {
	return ctx != nil && ctx.VSRSelectedDecision != nil && !r.keepsClientEffort(ctx) && !r.passesReasoningThrough(ctx) &&
		r.getModelReasoningFamily(model) != nil
}

// noneIsASwitch reports a Chat or a Responses client's effort none that a request
// keeps, to a model whose reasoning family turns thinking off in another way, such as
// by enable_thinking. The model gets that then, as for a Messages client's thinking
// off: it can take the effort none and think all the same.
func (r *OpenAIRouter) noneIsASwitch(ctx *RequestContext, dispatch *providerDispatch) bool {
	return ctx != nil && dispatch != nil && ctx.clientReasoningEffort == "none" && dispatch.targetFormat != llmprotocol.AnthropicMessagesV1 &&
		r.keepsClientReasoning(ctx, dispatch) && r.hasSwitch(dispatch.effectiveBackendModel())
}

// hasSwitch reports a model whose thinking its reasoning family turns off by
// something else than an effort of none.
func (r *OpenAIRouter) hasSwitch(model string) bool {
	if !r.canTurnReasoningOff(model) {
		return false
	}
	family := r.getModelReasoningFamily(model)
	effort := family.Type == config.ReasoningFamilyTypeReasoningEffort || family.Type == config.ReasoningFamilyTypeTopLevelReasoningEffort
	return !effort || family.ActivationParameter != "" || family.Disabled != "" && family.Disabled != "none"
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
	dropped := dropPerMessageEfforts(request)
	if request.ReasoningEffort == "" && request.ReasoningMode == llmprotocol.ReasoningModeDisabled &&
		request.ReasoningBudgetTokens == nil && request.ReasoningDisplay == "" && request.ReasoningPrefixMismatch == "" {
		return dropped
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

// nearestEffort is what a model that takes only some efforts gets for another: the
// nearest of them, and of two the higher, as DeepSeek takes medium for high. None
// is below them all, and no other effort becomes none, unless the model takes
// nothing else. A model with no list takes any.
func nearestEffort(takes []string, effort string) string {
	if effort == "" || len(takes) == 0 || slices.Contains(takes, effort) {
		return effort
	}
	asked, nearest, distance := slices.Index(effortOrder, effort), takes[0], len(effortOrder)+1
	for rank, other := range effortOrder {
		if away := max(rank-asked, asked-rank); away <= distance && slices.Contains(takes, other) {
			nearest, distance = other, away
		}
	}
	return nearest
}

// knownEfforts are the efforts above none that model is known to take: those of its own
// list, or else of its reasoning family, or of the Messages API.
func (r *OpenAIRouter) knownEfforts(model string, target llmprotocol.WireFormat) []string {
	takes := r.Config.ModelConfig[model].ReasoningEfforts
	if len(takes) == 0 {
		takes = r.acceptedEfforts(model)
	}
	if len(takes) == 0 && target == llmprotocol.AnthropicMessagesV1 {
		takes = messagesEfforts
	}
	return aboveNone(takes)
}

// aboveNone are the efforts of takes that ask for thinking.
func aboveNone(takes []string) []string {
	return slices.DeleteFunc(slices.Clone(takes), func(effort string) bool { return effort == "none" })
}

// messagesEfforts are those of the Messages API, which turns thinking off by
// its mode and not by an effort.
var messagesEfforts = []string{"low", "medium", "high", "xhigh", "max"}

// fitReasoningEffort asks model only for efforts its backends take, for the request
// and in its conversation, where they are known to refuse any other: by its own
// list (config.ModelParams.ReasoningEfforts), or by that of the Messages API.
// Whoever refuses none has a model that always thinks, and would think at its
// default without an effort, so it gets its lowest. Anthropic says the same of a
// Claude that refuses thinking disabled: "Use "thinking.type.adaptive" and to
// minimize thinking, set "output_config.effort" to "low"."
func (r *OpenAIRouter) fitReasoningEffort(request llmprotocol.Request, model string, target llmprotocol.WireFormat) llmprotocol.Request {
	if r == nil || r.Config == nil {
		return request
	}
	effort, takes := request.ReasoningEffort, r.Config.ModelConfig[model].ReasoningEfforts
	if target == llmprotocol.AnthropicMessagesV1 {
		switch family := r.getModelReasoningFamily(model); {
		case thinkingIsOff(&request) && alwaysThinks(family):
			request.ReasoningMode = llmprotocol.ReasoningModeAdaptive
			request.Generation++
			effort = cmp.Or(effort, "none")
		// With its thinking off Claude refuses an effort in the conversation.
		case effort == "none" && !request.KeepMessageEfforts && claudeCanStopThinking(family, takes):
			keepThinkingOff(&request)
			request.Generation++
			return request
		}
		if takes = aboveNone(takes); len(takes) == 0 {
			takes = messagesEfforts
		}
	} else if r.turnsThinkingOffByEffort(request, model) {
		effort, request.ReasoningMode = "none", ""
		request.Generation++
	}
	request = llmprotocol.WithMessageEfforts(request, func(effort string) string { return nearestEffort(takes, effort) })
	if effort == "none" && target != llmprotocol.AnthropicMessagesV1 && r.hasSwitch(model) {
		return request // which takes its place (noneIsASwitch)
	}
	if effort = nearestEffort(takes, effort); effort != request.ReasoningEffort {
		request.ReasoningEffort = effort
		request.Generation++
	}
	return request
}

// claudeCanStopThinking reports a Claude that is known to take its thinking off: by its
// family, or without one by a none among the efforts it takes.
func claudeCanStopThinking(family *config.ReasoningFamilyConfig, takes []string) bool {
	if family == nil {
		return slices.Contains(takes, "none")
	}
	return reasoningFamilySupportsMode(family, string(llmprotocol.ReasoningModeDisabled))
}

// alwaysThinks reports a family of Claudes that can't be told not to think.
func alwaysThinks(family *config.ReasoningFamilyConfig) bool {
	return reasoningFamilySupportsMode(family, string(llmprotocol.ReasoningModeAdaptive)) &&
		!reasoningFamilySupportsMode(family, string(llmprotocol.ReasoningModeDisabled))
}

// thinksAnyway tells a client that wanted no thinking that the model was asked for
// some, by the name its API has for that.
func thinksAnyway(asked, sent llmprotocol.Request, target llmprotocol.WireFormat) llmprotocol.Diagnostics {
	off := func(request llmprotocol.Request) bool {
		return thinkingIsOff(&request) || llmprotocol.EffortInForce(request) == "none"
	}
	if !off(asked) || off(sent) {
		return nil
	}
	field := map[llmprotocol.WireFormat]string{
		llmprotocol.AnthropicMessagesV1: "thinking.type", llmprotocol.OpenAIResponsesV1: "reasoning.effort", llmprotocol.OpenAIChatV1: "reasoning_effort",
	}[asked.Trusted.SourceFormat]
	return llmprotocol.Diagnostics{{
		Source: asked.Trusted.SourceFormat, Target: target, Field: field, Action: llmprotocol.DiagnosticApproximated,
		Reason: "no way is known to turn the model's thinking off",
	}}
}

// turnsThinkingOffByEffort reports whether a Messages client's thinking off is an
// effort to model: its reasoning family has no switch for it, or it has no
// family, but the efforts it takes are known.
func (r *OpenAIRouter) turnsThinkingOffByEffort(request llmprotocol.Request, model string) bool {
	return request.ReasoningMode == llmprotocol.ReasoningModeDisabled && r != nil && r.Config != nil &&
		len(r.Config.ModelConfig[model].ReasoningEfforts) > 0 && !anthropicBackendCanDisableReasoning(r.getModelReasoningFamily(model))
}

// reasoningEffortSource is where the effort a request was sent with came
// from: the client, when the request kept the client's effort or was sent the
// effort the client set, else the route. It is empty for a request without one.
func reasoningEffortSource(ctx *RequestContext) string {
	if ctx.dispatchReasoningEffort == "" {
		return ""
	}
	if ctx.keptClientEffort || ctx.clientReasoningEffort != "" && ctx.dispatchReasoningEffort == ctx.clientReasoningEffort ||
		ctx.dispatchReasoningEffort == "none" && thinkingIsOff(ctx.SemanticRequest) {
		return "client"
	}
	return "route"
}
