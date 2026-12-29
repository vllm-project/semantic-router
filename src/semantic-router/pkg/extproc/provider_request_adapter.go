package extproc

import (
	"slices"
	"strings"

	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"

	modelcatalog "github.com/vllm-project/semantic-router/src/semantic-router/pkg/catalog"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// chatMemberNames are the members of a Chat Completions request that a provider,
// by its catalog id, knows under a name of its own.
//
// Ollama's OpenAI layer reads the output limit only from max_tokens:
// https://github.com/ollama/ollama/blob/6383a0fa9cbf97494b847226e189f6e36b401a08/docs/api/openai-compatibility.mdx?plain=1#L224-L243
//
// The LongCat API reference lists max_tokens as its only output limit:
// https://longcat.ai/platform/docs/api/chat
//
// Mistral refuses a request with a member it doesn't define, and defines neither
// max_completion_tokens nor seed: https://docs.mistral.ai/api/endpoint/chat
var chatMemberNames = map[string]map[string]string{
	"ollama":  {"max_completion_tokens": "max_tokens"},
	"longcat": {"max_completion_tokens": "max_tokens"},
	"mistral": {"max_completion_tokens": "max_tokens", "seed": "random_seed"},
}

const vllmProviderType = "vllm"

// adaptProviderRequest applies backend-dialect extensions after the standard
// wire codec has rendered the request. Official protocol semantics stay in
// llmprotocol/protocolcodec; model-server extensions such as vLLM
// chat_template_kwargs remain isolated at this final provider boundary.
func (r *OpenAIRouter) adaptProviderRequest(
	body []byte,
	dispatch *providerDispatch,
	ctx *RequestContext,
) ([]byte, error) {
	encoded := body
	body, mutation, err := r.projectProviderRequest(body, dispatch, ctx)
	if err != nil {
		return body, err
	}
	body, err = r.adaptChatReasoningBudget(body, dispatch)
	if err != nil {
		return nil, err
	}
	if explicitAnthropicReasoningDisabled(ctx, dispatch) && !r.turnsThinkingOffByEffort(*ctx.SemanticRequest, dispatch.effectiveBackendModel()) &&
		(mutation == nil || !mutation.reasoningApplied) {
		return nil, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_capability",
			"the selected backend has no effective reasoning-off control", nil)
	}
	enabled := dispatch != nil && dispatch.useReasoning && !explicitAnthropicReasoningDisabled(ctx, dispatch)
	if mutation != nil {
		ctx.observeProjection(func() { r.observeReasoningMutation(mutation, enabled) })
	}
	if dispatch != nil {
		dispatch.reasoningMode = r.sentReasoningMode(dispatch, mutation, enabled)
		if mutation == nil && r.passesReasoningThrough(ctx) {
			dispatch.reasoningMode = ""
		}
		dispatch.reasoningEffort = sentReasoningEffort(body, mutation, enabled)
		if ctx != nil && ctx.placedEffort != nil {
			dispatch.placedEffort, dispatch.reasoningEffort = ctx.placedEffort, ctx.placedEffort.effort
		}
		body, err = adaptChatMemberNames(body, dispatch.targetFormat, dispatch.profile)
		if err != nil {
			return body, err
		}
		body, err = r.namePromptCache(body, dispatch, ctx)
		if err != nil {
			return body, err
		}
	}
	reportDroppedReasoningSummary(ctx, dispatch, encoded, body)
	r.reportApproximatedReasoningDisplay(ctx, dispatch)
	return body, nil
}

// sentReasoningMode is on or off where the Router wrote reasoning for the
// dispatched model: the reasoning projection rewrote the request, or the
// decision's controls went to a model with a reasoning family. A request passed
// through with its reasoning as the client sent it, such as one to a model
// without a reasoning family, carries no mode of the Router's.
func (r *OpenAIRouter) sentReasoningMode(dispatch *providerDispatch, mutation *reasoningRequestMutation, enabled bool) string {
	if mutation == nil && (dispatch.decisionName == "" || r.getModelReasoningFamily(dispatch.effectiveBackendModel()) == nil) {
		return ""
	}
	if enabled {
		return "on"
	}
	return "off"
}

// sentReasoningEffort is the reasoning effort a provider request carries:
// the one the reasoning projection wrote when it rewrote the request's
// reasoning, none when it turned reasoning off, and otherwise the effort the
// request was encoded with, which reaches the backend as the client sent it.
func sentReasoningEffort(body []byte, mutation *reasoningRequestMutation, enabled bool) string {
	if mutation != nil {
		if !enabled {
			return ""
		}
		return mutation.appliedEffort
	}
	for _, path := range [...]string{"reasoning_effort", "reasoning.effort", "output_config.effort"} {
		if effort := gjson.GetBytes(body, path); effort.Type == gjson.String {
			return effort.String()
		}
	}
	return ""
}

// reportApproximatedReasoningDisplay records an Anthropic summarized or updates
// display sent to a Chat or Responses backend whose reasoning is on: a model
// with a reasoning family the decision does not turn reasoning off for. The
// Router knows nothing of the reasoning of a model without a family.
func (r *OpenAIRouter) reportApproximatedReasoningDisplay(ctx *RequestContext, dispatch *providerDispatch) {
	if ctx == nil || ctx.SemanticRequest == nil || dispatch == nil ||
		ctx.SourceFormat != llmprotocol.AnthropicMessagesV1 || dispatch.targetFormat == llmprotocol.AnthropicMessagesV1 ||
		(ctx.SemanticRequest.ReasoningDisplay != "summarized" && ctx.SemanticRequest.ReasoningDisplay != "updates") ||
		r.getModelReasoningFamily(dispatch.effectiveBackendModel()) == nil ||
		(dispatch.decisionName != "" && !dispatch.useReasoning) {
		return
	}
	diagnostic := llmprotocol.Diagnostic{
		Source: llmprotocol.AnthropicMessagesV1, Target: dispatch.targetFormat, Field: "thinking.display",
		Action: llmprotocol.DiagnosticApproximated, Reason: "the backend's reasoning is returned as it is, not summarized",
	}
	if !slices.Contains(ctx.ProtocolDiagnostics, diagnostic) {
		ctx.ProtocolDiagnostics = append(ctx.ProtocolDiagnostics, diagnostic)
	}
}

// adaptChatReasoningBudget projects the Router-neutral Chat budget to vLLM's
// native field. Other providers should have been rejected or projected by the
// shared request projection before encoding. A null budget is equivalent to
// an omitted field. An existing non-null native budget in the provider-bound
// body takes precedence; public Chat ingress rejects client-supplied
// thinking_token_budget.
func (r *OpenAIRouter) adaptChatReasoningBudget(body []byte, dispatch *providerDispatch) ([]byte, error) {
	if dispatch == nil || dispatch.targetFormat != llmprotocol.OpenAIChatV1 {
		return body, nil
	}
	neutralBudget := gjson.GetBytes(body, "reasoning_budget_tokens")
	if !neutralBudget.Exists() {
		return body, nil
	}
	if neutralBudget.Type == gjson.Null {
		return sjson.DeleteBytes(body, "reasoning_budget_tokens")
	}

	providerType := ""
	if dispatch.profile != nil {
		providerType, _ = dispatch.profile.ProviderType()
	}
	if providerType == "" {
		var err error
		providerType, err = r.providerTypeForModel(dispatch.effectiveBackendModel())
		if err != nil {
			return nil, err
		}
	}
	if providerType != vllmProviderType {
		field := llmprotocol.LossyFieldReasoningBudget
		return nil, llmprotocol.NewError(
			llmprotocol.ErrorUnsupportedFeature,
			"lossy_translation",
			"translation would lose "+field+llmprotocol.OptInHint(field),
			nil,
		)
	}

	nativeBudget := gjson.GetBytes(body, "thinking_token_budget")
	if nativeBudget.Exists() && nativeBudget.Type != gjson.Null {
		return sjson.DeleteBytes(body, "reasoning_budget_tokens")
	}
	body, err := sjson.SetRawBytes(body, "thinking_token_budget", []byte(neutralBudget.Raw))
	if err != nil {
		return nil, err
	}
	return sjson.DeleteBytes(body, "reasoning_budget_tokens")
}

// reportDroppedReasoningSummary records a Responses summary or reasoning
// context request removed by provider adaptation. A chat_template_kwargs
// backend has neither control, and fallback can adapt the same request more
// than once.
func reportDroppedReasoningSummary(ctx *RequestContext, dispatch *providerDispatch, encoded, adapted []byte) {
	if dispatch == nil || dispatch.targetFormat != llmprotocol.OpenAIResponsesV1 ||
		resolveProviderReasoningTransport(dispatch.profile) != modelcatalog.ReasoningTransportChatTemplate ||
		ctx == nil || ctx.SemanticRequest == nil {
		return
	}
	for _, dropped := range []struct {
		requested     bool
		field, reason string
	}{
		{ctx.SemanticRequest.ReasoningSummary != "", "reasoning.summary", "chat_template_kwargs cannot request a reasoning summary"},
		{ctx.SemanticRequest.ReasoningContext != "", "reasoning.context", "chat_template_kwargs cannot choose which turns' reasoning a model reads"},
	} {
		if !dropped.requested || !gjson.GetBytes(encoded, dropped.field).Exists() || gjson.GetBytes(adapted, dropped.field).Exists() {
			continue
		}
		diagnostic := llmprotocol.Diagnostic{
			Source: ctx.SourceFormat, Field: dropped.field, Action: llmprotocol.DiagnosticDropped, Reason: dropped.reason,
		}
		if !slices.Contains(ctx.ProtocolDiagnostics, diagnostic) {
			ctx.ProtocolDiagnostics = append(ctx.ProtocolDiagnostics, diagnostic)
		}
	}
}

// adaptChatMemberNames gives the members of an encoded Chat request the names
// the provider knows them by (chatMemberNames).
func adaptChatMemberNames(body []byte, format llmprotocol.WireFormat, profile *config.ProviderProfile) ([]byte, error) {
	if format != llmprotocol.OpenAIChatV1 || profile == nil {
		return body, nil
	}
	for ours, theirs := range chatMemberNames[strings.ToLower(strings.TrimSpace(profile.Type))] {
		member := gjson.GetBytes(body, ours)
		if !member.Exists() {
			continue
		}
		var err error
		if body, err = sjson.SetRawBytes(body, theirs, []byte(member.Raw)); err != nil {
			return nil, err
		}
		if body, err = sjson.DeleteBytes(body, ours); err != nil {
			return nil, err
		}
	}
	return body, nil
}

// projectProviderRequest shares the exact provider dialect with dispatch while
// leaving live reasoning observations to the actual dispatch adapter.
func (r *OpenAIRouter) projectProviderRequest(
	body []byte,
	dispatch *providerDispatch,
	ctx *RequestContext,
) ([]byte, *reasoningRequestMutation, error) {
	if dispatch == nil || ctx == nil {
		return body, nil, nil
	}
	explicitDisable := explicitAnthropicReasoningDisabled(ctx, dispatch)
	if (dispatch.decisionName == "" || r.keepsClientEffort(ctx) || r.passesReasoningThrough(ctx)) && !explicitDisable {
		return body, nil, nil
	}
	model := dispatch.effectiveBackendModel()
	if explicitDisable && r.turnsThinkingOffByEffort(*ctx.SemanticRequest, model) {
		return body, nil, nil // The request has the effort for it.
	}
	if dispatch.targetFormat == llmprotocol.OpenAIChatV1 && !explicitDisable && model != "" {
		if _, hasFamily := r.Config.GetModelReasoningFamilyName(model); !hasFamily {
			return body, nil, nil
		}
	}
	if dispatch.targetFormat != llmprotocol.OpenAIChatV1 && !explicitDisable {
		family := r.getModelReasoningFamily(model)
		transport := resolveProviderReasoningTransport(dispatch.profile)
		if dispatch.targetFormat != llmprotocol.OpenAIResponsesV1 || family == nil ||
			transport != modelcatalog.ReasoningTransportChatTemplate {
			return body, nil, nil
		}
	}
	return r.projectReasoningRequest(
		body,
		model,
		dispatch.useReasoning && !explicitDisable,
		ctx.decisionForBackend(dispatch.logicalModel),
		dispatch.profile,
	)
}
