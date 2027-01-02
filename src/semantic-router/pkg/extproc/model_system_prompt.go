package extproc

import (
	"fmt"
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// Where the prompt the system_prompt step applied came from: the request's
// system_prompt plugin, or the system_prompt of the dispatched model's ref,
// merged over it.
const (
	systemPromptSourcePlugin   = "plugin"
	systemPromptSourceModelRef = "model_ref"
)

// appliedSystemPrompt is what the system_prompt step wrote into a request, so
// that a request prepared for one candidate can carry another's prompt.
type appliedSystemPrompt struct {
	text   string
	mode   string
	source string
	// created: insert found no system instruction and started one.
	created bool
}

// candidateSystemPrompt is the system prompt of the request dispatched to
// model: the request's system_prompt plugin, with the system_prompt of the
// selected decision's ref for model merged over it, and where it came from.
func (r *OpenAIRouter) candidateSystemPrompt(ctx *RequestContext, model string) (*config.SystemPromptPluginConfig, string) {
	plugin := config.SystemPromptPluginOf(requestPlugins(r.Config, ctx))
	decision := ctx.VSRSelectedDecision
	if !decision.HasModelSystemPrompts() {
		return plugin, systemPromptSourcePlugin
	}
	view := ctx.decisionForCandidate(model)
	if view == nil || len(view.ModelRefs) != 1 || view.ModelRefs[0].SystemPrompt == nil ||
		candidateModelIdentity(view.ModelRefs[0]) != model {
		return plugin, systemPromptSourcePlugin
	}
	return config.CandidateSystemPrompt(plugin, &view.ModelRefs[0]), systemPromptSourceModelRef
}

// applySystemPrompt writes text into request in mode. replace keeps the
// blocks the context plugin put at the front of the first system
// instruction.
func applySystemPrompt(ctx *RequestContext, request *llmprotocol.Request, text, mode, source string) *appliedSystemPrompt {
	created := mode == config.SystemPromptModeInsert && firstSystemInstruction(request) < 0
	routerContext := contextPromptBlocks(ctx, request, mode)
	llmprotocol.SetSystemInstruction(request, text, mode)
	if len(routerContext) > 0 {
		request.Instructions[0].Content = append(request.Instructions[0].Content, routerContext...)
	}
	return &appliedSystemPrompt{text: text, mode: mode, source: source, created: created}
}

func firstSystemInstruction(request *llmprotocol.Request) int {
	return slices.IndexFunc(request.Instructions, func(instruction llmprotocol.InstructionBlock) bool {
		return instruction.Role == llmprotocol.RoleSystem
	})
}

// swapCandidateSystemPrompt makes request, which the system_prompt step
// prepared for another candidate and applied recorded, carry model's prompt
// instead. It returns what request now carries. A decision whose model refs
// set no prompt gives every candidate the same one, and request is left as it
// is, byte for byte.
//
// The step puts its prompt first in the first system instruction, so the
// swap takes it out there: insert added it as the first block, or started
// the instruction, and replace wrote the instruction, with the context
// plugin's blocks after the prompt. Masking has run on the prepared request,
// so the prompt swapped in is masked the same way.
func (r *OpenAIRouter) swapCandidateSystemPrompt(
	ctx *RequestContext, request *llmprotocol.Request, applied *appliedSystemPrompt, model string,
) (*appliedSystemPrompt, error) {
	if request == nil || ctx == nil || !ctx.VSRSelectedDecision.HasModelSystemPrompts() {
		return applied, nil
	}
	target, source := r.candidateSystemPrompt(ctx, model)
	if !target.Applies() {
		target = nil
	}
	if applied == nil && target == nil ||
		applied != nil && target != nil && applied.text == target.SystemPrompt && applied.mode == target.EffectiveMode() {
		if applied != nil && applied.source != source {
			swapped := *applied
			swapped.source = source
			return &swapped, nil
		}
		return applied, nil
	}
	var text, mode string
	if target != nil {
		mode = target.EffectiveMode()
		masked, err := r.maskSwappedSystemPrompt(ctx, target.SystemPrompt)
		if err != nil {
			return nil, err
		}
		text = masked
	}
	request.Instructions = slices.Clone(request.Instructions)
	request.Generation++
	if applied != nil {
		index := firstSystemInstruction(request)
		if index < 0 || len(request.Instructions[index].Content) == 0 {
			return nil, fmt.Errorf("the request carries no system prompt for model %q to replace", model)
		}
		instruction := &request.Instructions[index]
		if applied.mode != config.SystemPromptModeInsert {
			// Validation lets a replace prompt be followed only by another.
			if mode != config.SystemPromptModeReplace {
				return nil, fmt.Errorf("model %q keeps the client's instructions, which the system prompt of the request dropped", model)
			}
			instruction.Content = slices.Clone(instruction.Content)
			instruction.Content[0] = llmprotocol.Content{Kind: llmprotocol.ContentText, Text: text}
			return &appliedSystemPrompt{text: target.SystemPrompt, mode: mode, source: source}, nil
		}
		instruction.Content = slices.Clone(instruction.Content[1:])
		if applied.created && len(instruction.Content) == 0 {
			request.Instructions = slices.Delete(request.Instructions, index, index+1)
		}
	}
	if target == nil {
		return nil, nil
	}
	swapped := applySystemPrompt(ctx, request, text, mode, source)
	swapped.text = target.SystemPrompt
	return swapped, nil
}

// maskSwappedSystemPrompt masks a prompt swapped into a request that masking
// already ran on, with the request's placeholders.
func (r *OpenAIRouter) maskSwappedSystemPrompt(ctx *RequestContext, text string) (string, error) {
	if cfg := requestMasking(ctx); cfg == nil || !cfg.Enabled {
		return text, nil
	}
	view := *ctx
	view.SemanticRequest = &llmprotocol.Request{Instructions: []llmprotocol.InstructionBlock{{
		Role: llmprotocol.RoleSystem, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: text}},
	}}}
	if err := r.applyMaskingBeforeDispatch(&view); err != nil {
		return "", err
	}
	ctx.Masking = view.Masking
	return view.SemanticRequest.Instructions[0].Content[0].Text, nil
}

// candidatePromptDecision is decision as model, one of its candidates, sees
// it when model's ref sets a system prompt of its own: decision with only that
// ref, and with the ref's system_prompt merged into its system_prompt plugin.
// Estimates of the request model receives count it from this view. Without
// such a ref it is decision.
func candidatePromptDecision(decision *config.Decision, model string) *config.Decision {
	if !decision.HasModelSystemPrompts() {
		return decision
	}
	index := slices.IndexFunc(decision.ModelRefs, func(ref config.ModelRef) bool {
		return candidateModelIdentity(ref) == model
	})
	if index < 0 {
		index = slices.IndexFunc(decision.ModelRefs, func(ref config.ModelRef) bool { return ref.Model == model })
	}
	if index < 0 || decision.ModelRefs[index].SystemPrompt == nil {
		return decision
	}
	ref := decision.ModelRefs[index]
	view := *decision
	view.ModelRefs = []config.ModelRef{ref}
	view.Plugins = slices.Clone(decision.Plugins)
	prompt := config.DecisionPlugin{
		Type:          config.DecisionPluginSystemPrompt,
		Configuration: config.MustStructuredPayload(config.CandidateSystemPrompt(decision.GetSystemPromptConfig(), &ref)),
	}
	if at := slices.IndexFunc(view.Plugins, func(plugin config.DecisionPlugin) bool {
		return config.NormalizeDecisionPluginType(plugin.Type) == config.DecisionPluginSystemPrompt
	}); at >= 0 {
		view.Plugins[at] = prompt
	} else {
		view.Plugins = append(view.Plugins, prompt)
	}
	return &view
}

// promptMayReplace reports whether the system prompt of any of decision's
// candidates replaces the client's instructions.
func promptMayReplace(decision *config.Decision) bool {
	replaces := func(prompt *config.SystemPromptPluginConfig) bool {
		return prompt != nil && prompt.IsEnabled() && prompt.EffectiveMode() != config.SystemPromptModeInsert
	}
	plugin := decision.GetSystemPromptConfig()
	if replaces(plugin) {
		return true
	}
	return slices.ContainsFunc(decision.ModelRefs, func(ref config.ModelRef) bool {
		return replaces(config.CandidateSystemPrompt(plugin, &ref))
	})
}
