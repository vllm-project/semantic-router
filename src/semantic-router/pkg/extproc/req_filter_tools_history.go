package extproc

import (
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// applyPreDispatchToolsPolicy mutates only neutral semantic state. Every client
// and backend format observes the same decision policy through its codec.
func (r *OpenAIRouter) applyPreDispatchToolsPolicy(
	ctx *RequestContext,
) (bool, error) {
	policy := resolveDecisionToolsConfig(r.Config, ctx).ActivePolicy()
	request := ctx.SemanticRequest
	if request == nil || policy.EffectiveMode() != config.ToolsPolicyModeNone {
		return false, nil
	}
	before := slices.Clone(request.Tools)
	changed, removed := stripSemanticToolPolicy(request, policy.StripToolHistory)
	if changed {
		request.Generation++
	}
	// This runs before the plugin, which could no longer see the definitions.
	keepCalledTools(request, before)
	if removed > 0 {
		logging.Infof("[ToolsPlugin] Request %q stripped %d prior tool-history messages or blocks", ctx.RequestID, removed)
	}
	return changed, nil
}

func stripSemanticToolPolicy(request *llmprotocol.Request, stripHistory bool) (bool, int) {
	return llmprotocol.StripTools(request, stripHistory)
}

// cloneMessagesForToolStrip detaches exactly what StripTools overwrites. That
// filter compacts each Content slice in place, so a preview needs its own
// message and content backing arrays; it never mutates a block's own fields,
// and drops tool blocks whole, so the deep memory-snapshot clone is not needed.
func cloneMessagesForToolStrip(messages []llmprotocol.Message) []llmprotocol.Message {
	result := slices.Clone(messages)
	for index := range result {
		result[index].Content = slices.Clone(messages[index].Content)
	}
	return result
}

func clearSemanticToolChoiceWhenNoTools(request *llmprotocol.Request) bool {
	if request == nil || len(request.Tools) > 0 || request.ImageGeneration != nil || request.ToolChoice.Mode == "" {
		return false
	}
	request.ToolChoice = llmprotocol.ToolChoice{}
	request.ParallelToolCalls = nil
	request.Generation++
	return true
}

// keepCalledTools gives a request the plugin left without tools the
// definitions its history still calls, with tool_choice none: a Messages
// backend refuses tool_use blocks without a tools list. A Chat backend gets
// them dropped again by ProjectToolChoiceNone.
func keepCalledTools(request *llmprotocol.Request, before []llmprotocol.Tool) {
	if request == nil || len(request.Tools) > 0 || len(before) == 0 {
		return
	}
	called := calledToolNames(request.Messages)
	for _, tool := range before {
		if called[tool.Name] {
			request.Tools = append(request.Tools, tool)
		}
	}
	if len(request.Tools) > 0 {
		request.ToolChoice = llmprotocol.ToolChoice{Mode: llmprotocol.ToolChoiceNone}
		request.Generation++
	}
}

func calledToolNames(messages []llmprotocol.Message) map[string]bool {
	called := map[string]bool{}
	for _, message := range messages {
		for _, content := range message.Content {
			if content.Kind == llmprotocol.ContentToolCall && content.ToolCall != nil {
				called[content.ToolCall.Name] = true
			}
		}
	}
	return called
}
