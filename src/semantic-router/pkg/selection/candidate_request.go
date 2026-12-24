package selection

import (
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/pluginruntime"
)

// EffectiveCandidateRequest returns a detached text-edit view with deterministic
// decision mutations. Tool schemas and metadata remain immutable shared values.
// The ingress request stays untouched for signals, retention and actual plugins.
func EffectiveCandidateRequest(request *llmprotocol.Request, decision *config.Decision) (*llmprotocol.Request, error) {
	return EffectiveCandidateRequestForRef(request, decision, nil)
}

// EffectiveCandidateRequestForRef returns EffectiveCandidateRequest with
// candidate-specific request_params layered over the decision's policy.
func EffectiveCandidateRequestForRef(request *llmprotocol.Request, decision *config.Decision, ref *config.ModelRef) (*llmprotocol.Request, error) {
	if request == nil {
		return nil, nil
	}
	view := *request
	view.Instructions = append([]llmprotocol.InstructionBlock(nil), request.Instructions...)
	for i := range view.Instructions {
		view.Instructions[i].Content = cloneCandidateContents(request.Instructions[i].Content)
	}
	view.Messages = append([]llmprotocol.Message(nil), request.Messages...)
	for i := range view.Messages {
		view.Messages[i].Content = cloneCandidateContents(request.Messages[i].Content)
	}
	return CandidateViewForRef(&view, decision, ref)
}

// CandidateView is EffectiveCandidateRequest to be read and not edited: what the decision
// leaves as it is, it shares with request, which for a long conversation is nearly all.
func CandidateView(request *llmprotocol.Request, decision *config.Decision) (*llmprotocol.Request, error) {
	return CandidateViewForRef(request, decision, nil)
}

// CandidateViewForRef is CandidateView with candidate-specific request_params
// layered over the decision's policy.
func CandidateViewForRef(request *llmprotocol.Request, decision *config.Decision, ref *config.ModelRef) (*llmprotocol.Request, error) {
	if request == nil {
		return nil, nil
	}
	view := *request
	view.Instructions = append([]llmprotocol.InstructionBlock(nil), request.Instructions...)
	if decision != nil {
		if prompt := decision.GetSystemPromptConfig(); prompt != nil && decision.IsSystemPromptEnabled() {
			llmprotocol.SetSystemInstruction(&view, prompt.SystemPrompt, decision.GetSystemPromptMode())
		}
		if policy := decision.GetToolsConfig().ActivePolicy(); policy.EffectiveMode() == config.ToolsPolicyModeNone {
			llmprotocol.StripTools(&view, policy.StripToolHistory)
		}
		ApplyDecisionOutput(&view, decision)
		if params := decision.EffectiveRequestParams(ref); params != nil {
			if _, err := pluginruntime.ApplyRequestParams(&view, params); err != nil {
				return nil, err
			}
		}
	} else if ref != nil && ref.RequestParams != nil {
		if _, err := pluginruntime.ApplyRequestParams(&view, ref.RequestParams); err != nil {
			return nil, err
		}
	}
	return &view, nil
}

func cloneCandidateContents(contents []llmprotocol.Content) []llmprotocol.Content {
	cloned := append([]llmprotocol.Content(nil), contents...)
	for i := range cloned {
		if result := cloned[i].ToolResult; result != nil {
			detached := *result
			detached.Content = cloneCandidateContents(result.Content)
			cloned[i].ToolResult = &detached
		}
	}
	return cloned
}
