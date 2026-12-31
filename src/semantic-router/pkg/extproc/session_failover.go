package extproc

import (
	"cmp"
	"encoding/json"
	"slices"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessionpolicy"
)

// A request that one vendor's upstream answers with a server error tends to
// fail alike on that vendor's other models, as an empty 500 from one model
// behind a gateway route does on the others behind it. Under the session
// policy's failover, the request's fallback tries the candidates on other
// vendors first, nearest in rung to the step that failed, and the session
// keeps off the vendor for a cool-down: a later selection that lands on it
// moves to the nearest-rung candidate elsewhere on the decision's ladder, and
// the model an instruction was held on is not put back while it cools down.
// A model's vendor is its card's publisher, so one vendor's error leaves the
// others behind the same gateway route alone; a model whose card names no
// publisher counts its backend, the one its circuit breaker counts. An
// adapter's card is its base model's, read from the candidate that names
// both, and an attempt keeps the publisher of the card that served it:
// adapter names are not unique across cards.

// sessionFailoverTrace is what the session's failover did in one request,
// for Replay: the vendors it started keeping off, whether it reordered the
// fallback, and the selection it moved.
type sessionFailoverTrace struct {
	Avoided   []sessionpolicy.Avoid `json:"avoided,omitempty"`
	Reordered bool                  `json:"reordered,omitempty"`
	Moved     *failoverMove         `json:"moved,omitempty"`
}

// failoverMove is a selection moved off a vendor the session keeps off.
type failoverMove struct {
	Vendor string `json:"vendor"`
	From   string `json:"from"`
	To     string `json:"to"`
}

// failoverNow is the failover's clock: when a vendor failed, and whether its
// cool-down has ended.
var failoverNow = time.Now

func (r *OpenAIRouter) failoverPolicy() (config.SessionPolicy, bool) {
	policy := r.Config.RouterLearning.Protection.EffectiveSessionPolicy()
	return policy, policy.Enabled && policy.Failover
}

func serverError(status int) bool {
	return status >= 500 && status <= 599
}

func (request *routingMemoryRequest) failoverTrace() *sessionFailoverTrace {
	if request.failover == nil {
		request.failover = &sessionFailoverTrace{}
	}
	return request.failover
}

// avoidedInRequest reports whether the request already started keeping the
// session off vendor, which a second error of the same request does not
// escalate.
func (request *routingMemoryRequest) avoidedInRequest(vendor string) bool {
	if request.failover == nil {
		return false
	}
	return slices.ContainsFunc(request.failover.Avoided, func(avoid sessionpolicy.Avoid) bool { return avoid.Vendor == vendor })
}

// candidateVendor is a candidate's vendor for the failover: the publisher of
// the card it names, an adapter's base model's, or, when the card names none,
// the backend that card's requests reach.
func (r *OpenAIRouter) candidateVendor(ctx *RequestContext, ref config.ModelRef) string {
	card := ref.Model
	if card == "" {
		card = candidateModelIdentity(ref)
	}
	if publisher := r.Config.ModelPublisher(card); publisher != "" {
		return publisher
	}
	return r.fallbackBackendName(ctx, card)
}

// dispatchPublisher is the publisher of the card a dispatch reaches, an
// adapter's base model's, for the attempt it makes.
func (r *OpenAIRouter) dispatchPublisher(dispatch *providerDispatch) string {
	return r.Config.ModelPublisher(dispatch.effectiveBackendModel())
}

// primaryPublisher is the publisher of the card the request's primary call
// reached: the selected candidate's, an adapter's base model's.
func (r *OpenAIRouter) primaryPublisher(ctx *RequestContext, primaryModel string) string {
	return r.Config.ModelPublisher(ctx.backendModelForCandidate(primaryModel))
}

// attemptVendor is a fallback attempt's vendor: the publisher of the card
// that served it, or, when the card names none, the backend that received it.
func attemptVendor(attempt fallback.AttemptOutcome) string {
	if attempt.Publisher != "" {
		return attempt.Publisher
	}
	if attempt.Backend != "" {
		return attempt.Backend
	}
	return attempt.Model
}

// sessionAvoids reports whether the request's session keeps off vendor.
func sessionAvoids(ctx *RequestContext, vendor string, now time.Time) bool {
	return ctx.routingMemory != nil && ctx.routingMemory.memory.Avoiding(vendor, now)
}

// failoverOrder is the order the request's fallback walks its eligible
// candidates in. After a server error, the candidates on a vendor that
// neither failed the request nor is kept off by the session come first,
// nearest in rung to the step that failed; the rest keep the decision's
// order, as does every chain without a server error. Among its likes, a
// candidate whose window cannot hold the client's whole output limit comes last.
func (r *OpenAIRouter) failoverOrder(ctx *RequestContext, record *fallback.ExecutionRecord) []int {
	refs, decision := ctx.VSREligibleModelRefs, contextDecision(ctx)
	limit := moveOutputLimit(ctx, decision)
	order, crowded := make([]int, len(refs)), make([]int, len(refs))
	for index, ref := range refs {
		order[index] = index
		if r.outputLimitOverruns(ctx, decision, ref.Model, limit) {
			crowded[index] = 1
		}
	}
	slices.SortStableFunc(order, func(a, b int) int { return crowded[a] - crowded[b] })
	if _, on := r.failoverPolicy(); !on || record == nil || len(record.Attempts) == 0 {
		return order
	}
	last := record.Attempts[len(record.Attempts)-1]
	if !serverError(last.StatusCode) {
		return order
	}
	failed := map[string]bool{}
	for _, attempt := range record.Attempts {
		if vendor := attemptVendor(attempt); serverError(attempt.StatusCode) && vendor != "" {
			failed[vendor] = true
		}
	}
	failedRung := 0
	for _, ref := range refs {
		if candidateModelIdentity(ref) == last.Model {
			failedRung = ref.Rung
			break
		}
	}
	now := failoverNow()
	elsewhere, distance := make([]bool, len(refs)), make([]int, len(refs))
	for index, ref := range refs {
		vendor := r.candidateVendor(ctx, ref)
		elsewhere[index] = !failed[vendor] && !sessionAvoids(ctx, vendor, now)
		distance[index] = abs(ref.Rung - failedRung)
	}
	slices.SortStableFunc(order, func(a, b int) int {
		switch {
		case elsewhere[a] && !elsewhere[b]:
			return -1
		case elsewhere[b] && !elsewhere[a]:
			return 1
		case elsewhere[a]:
			return cmp.Or(crowded[a]-crowded[b], distance[a]-distance[b])
		}
		return 0
	})
	if !slices.IsSorted(order) && ctx.routingMemory != nil {
		ctx.routingMemory.failoverTrace().Reordered = true
	}
	return order
}

// nextFallbackCandidate is the index in ctx.VSREligibleModelRefs of the next
// candidate the fallback tries, in failoverOrder. Those that read no images follow
// when no other is left.
func (r *OpenAIRouter) nextFallbackCandidate(
	orch *fallback.Orchestrator, ctx *RequestContext, record *fallback.ExecutionRecord, backend func(string) (string, error),
) (int, error) {
	order := r.failoverOrder(ctx, record)
	index, err := orch.SelectNextCandidateIndex(record, len(order),
		func(i int) string { return candidateModelIdentity(ctx.VSREligibleModelRefs[order[i]]) }, backend)
	if err != nil && ctx.goOnWithoutImages() {
		return r.nextFallbackCandidate(orch, ctx, record, backend)
	}
	if err != nil || index < 0 || index >= len(order) {
		return index, err
	}
	return order[index], nil
}

// noteFailedVendor keeps the session off the vendor of each attempt of the
// chain that answered a server error the fallback policy retries.
func (r *OpenAIRouter) noteFailedVendor(ctx *RequestContext, record *fallback.ExecutionRecord) {
	request := ctx.routingMemory
	if request == nil || record == nil {
		return
	}
	for _, attempt := range record.Attempts[min(request.failoverNoted, len(record.Attempts)):] {
		if attempt.Retryable {
			r.noteServerError(ctx, attempt, true)
		}
	}
	request.failoverNoted = len(record.Attempts)
}

// noteServerError notes the vendor of an attempt that ended in a server error,
// once a request, and keeps the session off it: for the short cool-down after
// its first error, and for the configured one when it already failed the
// session within the failure window (sessionpolicy.Cooldown), which it reports.
// A first error that nothing has retried yet only counts.
func (r *OpenAIRouter) noteServerError(ctx *RequestContext, attempt fallback.AttemptOutcome, retried bool) bool {
	policy, on := r.failoverPolicy()
	request, vendor := ctx.routingMemory, attemptVendor(attempt)
	if !on || request == nil || policy.FailoverCooldown <= 0 || !serverError(attempt.StatusCode) || vendor == "" || request.avoidedInRequest(vendor) {
		return false
	}
	now := failoverNow()
	again, until := request.memory.FailedWithin(vendor, now), now
	if again || retried {
		until = now.Add(sessionpolicy.Cooldown(policy.FailoverCooldown, again))
	}
	request.memory.AvoidVendor(vendor, attempt.StatusCode, now, until)
	if until.After(now) {
		trace := request.failoverTrace()
		trace.Avoided = append(trace.Avoided, sessionpolicy.Avoid{Vendor: vendor, Until: until.Unix(), Status: attempt.StatusCode, At: now.Unix()})
	}
	request.store()
	return again
}

// noteBrokenAnswer counts an answer that its backend broke off, or that failed in
// its stream (serverFailure), as a failure of that backend with status: its circuit
// breaker learns of it, and so does the
// session's failover. The client has the start of the answer, so it is the
// client that tries again. Its first try goes to the same model, as the retry
// of a server error does; when that vendor fails the session a second time, the
// rest of the instruction, a held tool loop included, goes to another one.
func (r *OpenAIRouter) noteBrokenAnswer(ctx *RequestContext, status int) {
	orch := r.fallbackOrchestratorForContext(ctx)
	if orch == nil || !orch.Policy().Enabled || ctx.LooperRequest || ctx.Hop != nil {
		return
	}
	model := cmp.Or(ctx.VSRSelectedModel, ctx.RequestModel)
	backend := r.primaryBackendForAccounting(ctx, model)
	orch.CircuitBreaker().RecordSessionFailure(backend, breakerSessionKey(ctx))
	attempt := fallback.AttemptOutcome{Model: model, Backend: backend, Publisher: r.primaryPublisher(ctx, model), StatusCode: status}
	if !r.noteServerError(ctx, attempt, false) {
		return
	}
	if other := r.handOver(ctx, model, attemptVendor(attempt), false); other != nil {
		logging.ComponentEvent("extproc", "session_handed_over", map[string]interface{}{
			"request_id": ctx.RequestID, "reason": "broken_answer", "from": model, "to": other.Model,
		})
	}
}

// avoidFailedVendor moves a selection off a vendor the session keeps off, to
// the candidate on another vendor nearest in rung to the selected step. With
// no such candidate the selection stands.
func (r *OpenAIRouter) avoidFailedVendor(ctx *RequestContext, selected *config.ModelRef, candidates []config.ModelRef) *config.ModelRef {
	if selected == nil || ctx.routingMemory == nil {
		return selected
	}
	if _, on := r.failoverPolicy(); !on {
		return selected
	}
	now := failoverNow()
	vendor := r.candidateVendor(ctx, *selected)
	if !sessionAvoids(ctx, vendor, now) {
		return selected
	}
	request, err := r.selectionCapabilityRequest(ctx)
	if err != nil {
		return selected
	}
	var moved *config.ModelRef
	for index := range candidates {
		candidate := &candidates[index]
		if sessionAvoids(ctx, r.candidateVendor(ctx, *candidate), now) || !r.servesIfChosen(ctx, request, *candidate) {
			continue
		}
		if moved == nil || abs(candidate.Rung-selected.Rung) < abs(moved.Rung-selected.Rung) {
			moved = candidate
		}
	}
	if moved == nil {
		return selected
	}
	ctx.routingMemory.failoverTrace().Moved = &failoverMove{Vendor: vendor, From: selected.Model, To: moved.Model}
	return moved
}

// moveOffFailedVendor applies avoidFailedVendor to the request's selection
// as final admission moves one: the selected candidate and the session's
// pending decision follow it. A hard-locked selection does not move.
func (r *OpenAIRouter) moveOffFailedVendor(ctx *RequestContext, selected *config.ModelRef, candidates []config.ModelRef) *config.ModelRef {
	if selected == nil || failoverHardLocked(ctx) {
		return selected
	}
	moved := r.avoidFailedVendor(ctx, selected, candidates)
	if moved == selected {
		return selected
	}
	ctx.VSRSelectedCandidate = (&selection.SelectionResult{}).WithCandidate(*moved).SelectedCandidate
	if pending := ctx.pendingSessionDecision; pending != nil {
		pending.SelectedModel, pending.SelectedCandidate = moved.Model, ctx.VSRSelectedCandidate
	}
	return moved
}

func failoverHardLocked(ctx *RequestContext) bool {
	if policy, ok := protectionLearningPolicyForContext(ctx); ok && policy.Mode == config.DecisionAdaptationModeApply && policy.HardLocked() {
		return true
	}
	pending := ctx.pendingSessionDecision
	return pending != nil && pending.Policy["hard_locked"] == true
}

// heldModelCoolsDown reports whether the session keeps off the vendor of the
// model an instruction was held on, which then stays with the model that
// answered in its place.
func (r *OpenAIRouter) heldModelCoolsDown(ctx *RequestContext, held config.ModelRef) bool {
	if _, on := r.failoverPolicy(); !on {
		return false
	}
	return sessionAvoids(ctx, r.candidateVendor(ctx, held), failoverNow())
}

func abs(value int) int {
	if value < 0 {
		return -value
	}
	return value
}

// sessionFailoverForReplay is what the session's failover did in the
// request, as Replay records it under session_policy.failover.
func sessionFailoverForReplay(ctx *RequestContext) map[string]interface{} {
	if ctx == nil || ctx.routingMemory == nil || ctx.routingMemory.failover == nil {
		return nil
	}
	encoded, err := json.Marshal(ctx.routingMemory.failover)
	if err != nil {
		return nil
	}
	var trace map[string]interface{}
	if json.Unmarshal(encoded, &trace) != nil {
		return nil
	}
	return trace
}
