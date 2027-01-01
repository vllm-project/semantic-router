package extproc

import (
	"errors"
	"fmt"
	"net/http"
	"time"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/looper"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/spendbudget"
)

// sessionBudgetExceededCode is the code a session token budget refuses with.
const sessionBudgetExceededCode = "session_budget_exceeded"

// sessionTokenHold is the reservation a turn holds in its session's token
// budget until its usage arrives or the turn ends.
type sessionTokenHold struct {
	session        string
	reservation    uint64
	prompt, output int
	// recorded is the usage that the turn added to its session while the hold
	// stayed open.
	recorded int64
}

// reserveSessionTokens holds what a turn may use against its recipe's
// session_token_budget before the turn's first model call: its prompt, counted
// as the request demand is, and the output it allows. The hold covers the
// whole turn, fallback attempts and Looper hops included. Only a session the
// client or its harness declares is budgeted: a derived id can join unrelated
// conversations, and one would use up the other's budget.
func (r *OpenAIRouter) reserveSessionTokens(ctx *RequestContext, model string, request *llmprotocol.Request) *budgetRefusal {
	recipe := ctx.Routing.SelectedRecipe()
	if recipe == nil || recipe.Profile.SessionTokenBudget == nil || ctx.LooperRequest || ctx.sessionTokens != nil ||
		!isTrustedStickySessionProvenance(ctx.SessionProvenance) {
		return nil
	}
	limit, root := recipe.Profile.SessionTokenBudget.Limit, chainRootTokens(ctx)
	prompt, _ := r.requestDemandTokens(ctx, request, model, nil)
	hold := &sessionTokenHold{session: routingSessionStateKey(ctx), prompt: prompt, output: int(r.dispatchOutputReserve(model, request))}
	tokens := int64(hold.prompt) + int64(hold.output)
	reservation, err := uint64(0), sessiontelemetry.ErrSessionBudgetExceeded
	if root < limit {
		reservation, err = sessiontelemetry.ReserveSessionTokens(sessiontelemetry.SessionReservationParams{
			SessionID: hold.session, Tokens: tokens, Limit: limit - root, Timestamp: time.Now(),
		})
	}
	if errors.Is(err, sessiontelemetry.ErrSessionBudgetExceeded) {
		return refuseSessionTokens(hold.session, limit, root, tokens)
	}
	if err != nil {
		// Any other failure lets the turn go on: it holds nothing, and its
		// usage still counts.
		logging.ComponentWarnEvent("extproc", "session_token_reservation_failed", map[string]interface{}{
			"request_id": ctx.RequestID, "error": err.Error(),
		})
		return nil
	}
	hold.reservation = reservation
	ctx.sessionTokens = hold
	return nil
}

// chainRootTokens is what the first turn of a stored Responses chain used
// outside the chain's session, read from the stored response. The session is
// named after that turn's response, and the turn itself runs in it only when
// its request sets store to true and names no session.
func chainRootTokens(ctx *RequestContext) int64 {
	state := ctx.ResponseObjectState
	if ctx.SessionProvenance != SessionProvenanceResponseAPI || state == nil || len(state.ConversationHistory) == 0 {
		return 0
	}
	root := state.ConversationHistory[0]
	if root == nil || root.Usage == nil || root.InChainSession {
		return 0
	}
	return int64(root.Usage.InputTokens) + int64(root.Usage.OutputTokens)
}

// largestLooperCall is the model of a Looper run that may write the most
// output, whose call the turn holds: the request names an entrypoint, which
// has no output limit of its own.
func (r *OpenAIRouter) largestLooperCall(run *looper.Request, request *llmprotocol.Request) string {
	model, most := request.Model, int64(0)
	for _, candidate := range run.PermittedModels {
		if _, ok := r.Config.ModelConfig[candidate]; !ok {
			continue // no backend model, such as a LoRA adapter listed beside its base
		}
		if output := r.dispatchOutputReserve(candidate, request); output > most {
			model, most = candidate, output
		}
	}
	return model
}

// refuseSessionTokens says what the session has left, used being what it used
// outside its session memory. A turn that fits beside what the session used is
// refused only for what its other turns hold, so it may fit once they end.
func refuseSessionTokens(session string, limit, used, tokens int64) *budgetRefusal {
	if snapshot, ok := sessiontelemetry.PeekRouterSessionSnapshot(session, time.Now()); ok {
		used += snapshot.CumulativePromptTokens + snapshot.CumulativeCompletionTokens
	}
	left := max(limit-used, 0)
	refusal := &budgetRefusal{
		code: sessionBudgetExceededCode, estimate: float64(tokens), inFlight: tokens <= left,
		status:  spendbudget.Status{Limit: float64(limit), Spent: float64(used), Remaining: float64(left)},
		message: fmt.Sprintf("out of budget: the session token budget of %d has %d left, and this call may use %d", limit, left, tokens),
	}
	if refusal.inFlight {
		refusal.message = fmt.Sprintf("the session token budget of %d has %d left, but calls in flight hold it, and this call may use %d: retry once they finish", limit, left, tokens)
	}
	return refusal
}

// respondSessionTokensRefused answers a refused turn and records it as failed
// with the refusal's code.
func (r *OpenAIRouter) respondSessionTokensRefused(ctx *RequestContext, requested, selected string, refusal *budgetRefusal) *ext_proc.ProcessingResponse {
	response := r.budgetRefusalResponse(ctx, refusal)
	return r.recordRejection(ctx, requested, selected, http.StatusTooManyRequests, response, refusal.code)
}

// takeSessionReservation hands the turn's hold to the usage that settles it;
// zero without one. The usage of a streamed Looper run that was cut short or
// whose calls left usage out does not settle it: the turn keeps what that usage
// leaves of its hold, and its end charges the rest.
func (ctx *RequestContext) takeSessionReservation(usage responseUsageMetrics) uint64 {
	hold := ctx.sessionTokens
	if hold == nil {
		return 0
	}
	if ctx.LooperStreamingActive && (ctx.StreamingAborted || ctx.LooperIntermediateUsage.Unreported) {
		hold.prompt = max(hold.prompt-usage.promptTokens, 0)
		hold.output = max(hold.output-usage.completionTokens, 0)
		hold.recorded += int64(usage.promptTokens) + int64(usage.completionTokens)
		return 0
	}
	ctx.sessionTokens = nil
	return hold.reservation
}

// finishSessionTokens ends a hold no usage settled. A turn a provider answered
// is charged what it held, since its usage never arrived, as for a stream its
// client cut short; any other turn is charged nothing.
func finishSessionTokens(ctx *RequestContext) {
	if ctx != nil {
		endSessionHold(ctx, ctx.UpstreamStatusCode >= http.StatusOK && ctx.UpstreamStatusCode < http.StatusMultipleChoices)
	}
}

// endLooperHold ends the hold of a Looper run that no usage settled. When a call
// that answered left its usage out, the session is charged the hold, or what the
// other calls reported where that is more.
func endLooperHold(ctx *RequestContext, usage looper.TokenUsage, charge bool) {
	if hold := ctx.sessionTokens; hold != nil {
		hold.prompt = max(hold.prompt, int(usage.PromptTokens))
		hold.output = max(hold.output, int(usage.CompletionTokens))
	}
	endSessionHold(ctx, charge)
}

// endSessionHold ends the turn's hold, if it still has one: the session is
// charged all of it or nothing. What the turn recorded before reaches the
// shared store here.
func endSessionHold(ctx *RequestContext, charge bool) {
	hold := ctx.sessionTokens
	if hold == nil {
		return
	}
	ctx.sessionTokens = nil
	if !charge {
		if hold.recorded == 0 {
			sessiontelemetry.ReleaseSessionTokens(hold.session, hold.reservation)
			return
		}
		hold.prompt, hold.output = 0, 0
	}
	sessiontelemetry.RecordSessionUsage(sessiontelemetry.SessionUsageParams{
		SessionID: hold.session, Model: ctx.RequestModel, PromptTokens: hold.prompt, CompletionTokens: hold.output,
		// The estimate must not become the receipt that prices a model switch.
		Apart: true, Reservation: hold.reservation, SettledBefore: hold.recorded, Timestamp: time.Now(),
	})
}
