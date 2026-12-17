package extproc

import (
	"fmt"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

// A request made for its hosted tools (llmprotocol.ServerToolPurpose) whose
// decision has no candidate that runs them goes to a hosted tool executor:
// the first model of the decision's hosted_tool_executors that runs every
// hosted tool of the request, as written or as the other vendor's web
// search, and passes the checks a candidate passes. The capable executors
// after it are its fallback chain. Its answer reaches the client in the
// client's own protocol, and it never becomes the session's model. With no
// such executor, a web search is answered as unavailable (searchUnavailable)
// and any other tool keeps its refusal.

// hostedToolExecution is the hosted tool executor routing sent a request to,
// and why. A fallback after it is the record's to tell.
type hostedToolExecution struct {
	model  string
	reason string
}

// hostedToolExecutorRefs are the executors of the request's decision that
// run every hosted tool of request and pass the checks a candidate passes,
// in their order.
func (r *OpenAIRouter) hostedToolExecutorRefs(ctx *RequestContext, request *llmprotocol.Request, requirements *config.CandidateRequirements) []config.ModelRef {
	executors := r.Config.HostedToolExecutorsFor(ctx.Routing.SelectedRecipe(), ctx.VSRSelectedDecision)
	refs := make([]config.ModelRef, 0, len(executors))
	for _, model := range executors {
		ref := config.ModelRef{Model: model}
		if _, known := r.Config.ModelConfig[model]; !known || modelRefInEligibility(ref, refs) ||
			len(r.lostServerTools(*request, model)) > 0 ||
			r.modelRefExceedsContextWindow(ctx, ref, ctx.VSRContextTokenCount) ||
			r.candidateCapabilityMismatch(ctx, ref, request, ctx.VSRSelectedDecision, requirements, nil, contextReservesCounted(ctx)) != nil {
			continue
		}
		refs = append(refs, ref)
	}
	return refs
}

// hostedToolExecutorSelection hands selection the first of executors, with
// all of them as the fallback chain, for a request made for the hosted tools
// no candidate of decisionName runs.
func hostedToolExecutorSelection(ctx *RequestContext, input *selection.SelectionContext, executors []config.ModelRef, request *llmprotocol.Request) *selection.SelectionContext {
	ctx.hostedToolExecution = &hostedToolExecution{
		model:  executors[0].Model,
		reason: fmt.Sprintf("no model of decision %q runs the request's %s", input.DecisionName, describeServerTools(serverTools(request))),
	}
	ctx.VSREligibleModelRefs = cloneModelRefs(executors)
	if ctx.VSRPolicyEligibleModelRefs != nil {
		ctx.VSRPolicyEligibleModelRefs = cloneModelRefs(executors)
	}
	filtered := *input
	filtered.CandidateModels = cloneModelRefs(executors[:1])
	return &filtered
}

func serverTools(request *llmprotocol.Request) []llmprotocol.Tool {
	var tools []llmprotocol.Tool
	for _, tool := range request.Tools {
		if tool.Kind == llmprotocol.ToolKindServer {
			tools = append(tools, tool)
		}
	}
	return tools
}

// hostedToolExecutorWarnings is the x-vsr-warnings member of a request routed
// to a hosted tool executor, with the executor and why.
func hostedToolExecutorWarnings(ctx *RequestContext) []headers.Item {
	if ctx.hostedToolExecution == nil {
		return nil
	}
	return []headers.Item{headers.Token(headers.WarningHostedToolExecutor).
		With("model", headers.String(ctx.hostedToolExecution.model)).
		With("reason", headers.String(ctx.hostedToolExecution.reason))}
}

// replayHostedToolExecution is the same, for the Replay record.
func replayHostedToolExecution(ctx *RequestContext) *routerreplay.HostedToolExecution {
	if ctx.hostedToolExecution == nil {
		return nil
	}
	return &routerreplay.HostedToolExecution{Model: ctx.hostedToolExecution.model, Reason: ctx.hostedToolExecution.reason}
}
