package extproc

import (
	"cmp"
	"net/http"
	"regexp"
	"sync"

	"github.com/tidwall/sjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// A Claude and a GPT keep what they think to themselves unless they are asked for
// a summary. A Messages client asks in thinking.display, a Responses client in
// reasoning.summary, a Chat client in the Router's own reasoning_display. It is one
// wish, and the Router puts it into the words of the backend's API.

// projectReasoningDisplay asks the backend for what the client wants to see of the
// model's thinking. A Chat backend can't be asked and shows all it has to show, and
// nobody sees what a shadow thinks. No model is passed over for it, and nothing is
// lost but where a backend refuses.
func (r *OpenAIRouter) projectReasoningDisplay(request llmprotocol.Request, model string, target llmprotocol.WireFormat, shadow bool) (llmprotocol.Request, llmprotocol.Diagnostics) {
	display, summary := request.ReasoningDisplay, request.ReasoningSummary
	switch {
	case shadow:
		display, summary = "", ""
	case target == llmprotocol.AnthropicMessagesV1:
		if summary != "" && r.hidesThinking(request, model, target) {
			display = "summarized"
		}
		summary = ""
	case target == llmprotocol.OpenAIResponsesV1:
		if (display == "summarized" || display == "updates") && r.hidesThinking(request, model, target) {
			summary = "auto"
		}
		display = ""
	default:
		display, summary = "", ""
	}
	var diagnostics llmprotocol.Diagnostics
	if _, refused := reasoningDisplayRefusals.Load(r.promptCacheBackend(model)); refused && display+summary != "" && target != request.Trusted.SourceFormat {
		display, summary, diagnostics = "", "", refusedDisplay(request, target)
	}
	if display == request.ReasoningDisplay && summary == request.ReasoningSummary {
		return request, diagnostics
	}
	request.ReasoningDisplay, request.ReasoningSummary = display, summary
	request.Generation++
	return request, diagnostics
}

// refusedDisplay says that the client sees nothing of the thinking it asked for, by
// the name its API has for that.
func refusedDisplay(request llmprotocol.Request, target llmprotocol.WireFormat) llmprotocol.Diagnostics {
	field := map[llmprotocol.WireFormat]string{
		llmprotocol.AnthropicMessagesV1: "thinking.display", llmprotocol.OpenAIResponsesV1: "reasoning.summary", llmprotocol.OpenAIChatV1: "reasoning_display",
	}[request.Trusted.SourceFormat]
	return llmprotocol.Diagnostics{{
		Source: request.Trusted.SourceFormat, Target: target, Field: field, Action: llmprotocol.DiagnosticDropped,
		Reason: "the backend refuses to give a summary of its reasoning",
	}}
}

// hidesThinking reports whether model thinks in request and shows it only when
// asked, as far as its reasoning family says. On the Messages API those are the
// models with adaptive thinking. Where the request says nothing of thinking, such
// a model does so if that is its default, and is told to think as it would anyway;
// asking any other would turn its thinking on.
func (r *OpenAIRouter) hidesThinking(request llmprotocol.Request, model string, target llmprotocol.WireFormat) bool {
	family := r.getModelReasoningFamily(model)
	if family == nil || request.ReasoningEffort == "none" {
		return false
	}
	return target == llmprotocol.OpenAIResponsesV1 ||
		reasoningFamilySupportsMode(family, string(llmprotocol.ReasoningModeAdaptive)) &&
			cmp.Or(string(request.ReasoningMode), family.DefaultMode) != string(llmprotocol.ReasoningModeDisabled)
}

// reasoningDisplayRefusals are the backends that refused a request because the
// Router had asked for a summary in it. OpenAI does that to an organization it
// hasn't verified:
// https://developers.openai.com/api/docs/guides/reasoning#reasoning-summaries.
var reasoningDisplayRefusals sync.Map

// reasoningDisplays is where either API is asked for a summary, and how a refusal
// speaks of it.
var reasoningDisplays = map[llmprotocol.WireFormat]struct {
	member string
	named  *regexp.Regexp
}{
	llmprotocol.AnthropicMessagesV1: {"thinking.display", regexp.MustCompile(`\bdisplay\b`)},
	llmprotocol.OpenAIResponsesV1:   {"reasoning.summary", regexp.MustCompile(`\bsummar(y|ies)\b`)},
}

// noteDisplayRefusal reports a reply that refuses the summary asked of model in the
// request sent, and asks that backend for none from then on. When the client asked
// in the words of the backend's API, it is the client's to read.
func (r *OpenAIRouter) noteDisplayRefusal(ctx *RequestContext, model string, format llmprotocol.WireFormat, status int, reply []byte, sent *llmprotocol.Request) bool {
	if status != http.StatusBadRequest && status != http.StatusUnprocessableEntity || format == ctx.SourceFormat ||
		sent == nil || sent.ReasoningDisplay == "" && sent.ReasoningSummary == "" || !reasoningDisplays[format].named.Match(reply) {
		return false
	}
	reasoningDisplayRefusals.Store(r.promptCacheBackend(model), true)
	logging.ComponentWarnEvent("extproc", "reasoning_summary_refused", map[string]interface{}{
		"request_id": ctx.RequestID, "model": model, "status": status,
	})
	return true
}

// withoutRefusedDisplay is the failed call again, without the summary the Router
// asked for in it, when its provider refuses that, and nil after any other failure.
// Like withoutRefusedName, it spends no candidate and no breaker hears of it.
func (f *sessionFallback) withoutRefusedDisplay(outcome routing.Outcome) *routing.Call {
	r, ctx := f.session.router, f.session.ctx
	sent, format := &ctx.responseGroundingRequest, ctx.TargetFormat
	if f.current != nil {
		sent, format = &f.current.projectedRequest, f.current.dispatch.targetFormat
	}
	if outcome.Call == nil || !r.noteDisplayRefusal(ctx, ctx.backendModelForCandidate(f.model()), format, outcome.Status, failedReplyBody(outcome), *sent) {
		return nil
	}
	body, err := sjson.DeleteBytes(outcome.Call.Request.Body, reasoningDisplays[format].member)
	if err != nil {
		return nil
	}
	ctx.ProtocolDiagnostics = append(ctx.ProtocolDiagnostics, refusedDisplay(**sent, format)...)
	unasked := **sent
	unasked.ReasoningDisplay, unasked.ReasoningSummary = "", ""
	*sent = &unasked
	again := *outcome.Call
	again.Request.Body = body
	return &again
}
