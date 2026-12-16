package extproc

import (
	"fmt"
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
)

// A request that carries hosted tools, such as the web search Codex declares
// on every call, goes to its decision's candidates that run them, as written
// or as the other vendor's web search, in the decision's order. A candidate
// that would leave a tool out answers only when none of them can, and never
// a request made for the tool (llmprotocol.ServerToolPurpose).

// hostedToolPassOver is a candidate selection passed over for one that runs
// the request's hosted tools: its model, the field it could not carry and why.
type hostedToolPassOver struct {
	model  string
	field  string
	reason string
}

// preferHostedToolRunners keeps, of eligible, the candidates that run every
// server tool the request carries, in their order, when any does and they are
// enough for the decision. It notes each candidate of considered, those the
// other checks left, passed over for its tools: one left out here, or one
// whose projection refused them.
func (r *OpenAIRouter) preferHostedToolRunners(
	ctx *RequestContext,
	request *llmprotocol.Request,
	decision *config.Decision,
	considered, eligible []config.ModelRef,
) []config.ModelRef {
	if request == nil || !carriesServerTools(*request) {
		return eligible
	}
	capable := make([]config.ModelRef, 0, len(eligible))
	for _, ref := range eligible {
		if len(r.lostServerTools(*request, ref.Model)) == 0 {
			capable = append(capable, ref)
		}
	}
	if len(capable) == 0 || validateMinimumEligibleDecisionModels(decision, capable, ctx.VSRContextTokenCount) != nil {
		return eligible
	}
	for _, ref := range considered {
		if modelRefInEligibility(ref, capable) {
			continue
		}
		lost := r.lostServerTools(*request, ref.Model)
		if len(lost) == 0 {
			continue
		}
		ctx.notePassOver(hostedToolPassOver{
			model: candidateModelIdentity(ref), field: serverToolField(lost[0]),
			reason: fmt.Sprintf("runs no %s, which %s runs", describeServerTools(lost), candidateModelIdentity(capable[0])),
		})
	}
	return capable
}

func carriesServerTools(request llmprotocol.Request) bool {
	return slices.ContainsFunc(request.Tools, func(tool llmprotocol.Tool) bool { return tool.Kind == llmprotocol.ToolKindServer })
}

func (ctx *RequestContext) notePassOver(passOver hostedToolPassOver) {
	if !slices.Contains(ctx.hostedToolPassOvers, passOver) {
		ctx.hostedToolPassOvers = append(ctx.hostedToolPassOvers, passOver)
	}
}

// passedOverWarnings are the x-vsr-warnings members of the candidates passed
// over for the request's hosted tools, each with its model, field and reason.
func passedOverWarnings(ctx *RequestContext) []headers.Item {
	warnings := make([]headers.Item, 0, len(ctx.hostedToolPassOvers))
	for _, passOver := range ctx.hostedToolPassOvers {
		warnings = append(warnings, headers.Token(headers.WarningPassedOver).
			With("model", headers.String(passOver.model)).
			With("field", headers.String(passOver.field)).
			With("reason", headers.String(passOver.reason)))
	}
	return warnings
}

// replayPassOvers are the same candidates, for the Replay record.
func replayPassOvers(ctx *RequestContext) []routerreplay.PassedOverCandidate {
	if len(ctx.hostedToolPassOvers) == 0 {
		return nil
	}
	passOvers := make([]routerreplay.PassedOverCandidate, 0, len(ctx.hostedToolPassOvers))
	for _, passOver := range ctx.hostedToolPassOvers {
		passOvers = append(passOvers, routerreplay.PassedOverCandidate{Model: passOver.model, Field: passOver.field, Reason: passOver.reason})
	}
	return passOvers
}
