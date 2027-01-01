package extproc

import (
	"cmp"
	"math"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/cache"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/latency"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

func selectionDecisionStateKey(selCtx *selection.SelectionContext) string {
	if selCtx == nil {
		return ""
	}
	return config.RoutingDecisionKey(selCtx.RecipeName, selCtx.DecisionName)
}

// selectionDecisionDrift reports whether the session was last routed under a
// different decision state than the one now admitting the request. Drift is a
// continuity boundary: locks created under the previous decision state do not
// outlive it.
func selectionDecisionDrift(selCtx *selection.SelectionContext) bool {
	if selCtx == nil || selCtx.AgenticSession == nil {
		return false
	}
	session := selCtx.AgenticSession
	return session.LastDecisionName != "" && session.LastDecisionName != selCtx.SessionDecisionKey()
}

func requestDecisionStateKey(ctx *RequestContext) string {
	if ctx == nil {
		return ""
	}
	return config.RoutingDecisionKey(ctx.Routing.RecipeName(), ctx.VSRSelectedDecisionName)
}

func routingSessionStateKey(ctx *RequestContext) string {
	if ctx == nil {
		return ""
	}
	if ctx.Routing.IsPassthrough() {
		return ""
	}
	return routingSessionKey(ctx, ctx.SessionID)
}

// sessionStateKey is where the state of a session, or of a conversation in it,
// is kept by its unscoped key: with that of the recipe's other versions
// (config.RoutingRecipe.SessionScope).
func sessionStateKey(ctx *RequestContext, key string) string {
	return config.RoutingNamespaceKey(ctx.Routing.SessionScope(), key)
}

// routingSessionKey is where the state of the routing session sessionID names
// is kept.
func routingSessionKey(ctx *RequestContext, sessionID string) string {
	var scope config.RecipeName
	if ctx != nil {
		scope = ctx.Routing.SessionScope()
	}
	return sessionKey(ctx, scope, routingSessionComponents(ctx, sessionID)...)
}

// routingSessionComponents are the components of the routing session a
// request routes in: its session, and the agent inside it that sent the
// request (requestAgentID). Each subagent thus routes in a session of its own
// and neither reads nor moves the main conversation's model, as protection
// holds it under a key of its own. The marker component gives agent keys a
// component count no session key has.
func routingSessionComponents(ctx *RequestContext, sessionID string) []string {
	if sessionID == "" {
		return []string{sessionID}
	}
	if agentID := ctx.requestAgentID(); agentID != "" {
		return []string{sessionID, "agent", agentID}
	}
	return []string{sessionID}
}

// sessionKey is the routing session key of components, namespaced by the
// request's authenticated user, so two users that send the same ids never
// share session state. A request without one keeps the plain key.
func sessionKey(ctx *RequestContext, recipe config.RecipeName, components ...string) string {
	key := sessiontelemetry.RoutingSessionKey(recipe, components...)
	namespace := cache.UserScopeNamespace(authHeaderUserID(ctx))
	if key == "" || namespace == "" {
		return key
	}
	return sessiontelemetry.RoutingSessionKey(recipe, append(append([]string(nil), components...), "principal", namespace)...)
}

func selectionSessionStateKey(selCtx *selection.SelectionContext) string {
	if selCtx == nil {
		return ""
	}
	if selCtx.SessionStateKey != "" {
		return selCtx.SessionStateKey
	}
	return sessiontelemetry.RoutingSessionKey(cmp.Or(selCtx.SessionScope, selCtx.RecipeName), selCtx.SessionID)
}

func protectionSessionStateKey(ctx *RequestContext) string {
	if ctx == nil || requestBypassesRouting(ctx) {
		return ""
	}
	// VSRLearningSessionID is already the encoded, unscoped protection tuple.
	return sessionStateKey(ctx, ctx.VSRLearningSessionID)
}

// routingLearningStateKey returns the single key Router Learning stores under:
// decision state (current model, last switch, switch history) and the progress
// gate's evidence window. Keying evidence any wider would let one conversation
// spend or suppress another's whenever both share a session id.
func routingLearningStateKey(ctx *RequestContext) string {
	if ctx == nil || ctx.Routing.IsPassthrough() {
		return ""
	}
	sessionID := ctx.VSRLearningSessionID
	if sessionID == "" || protectionMode(ctx) == config.DecisionAdaptationModeObserve {
		sessionID = ctx.SessionID
	}
	if sessionID == "" {
		return ""
	}
	return sessionStateKey(ctx, sessionID)
}

func requestBypassesRouting(ctx *RequestContext) bool {
	return ctx != nil && ctx.Routing.IsPassthrough()
}

func currentLearningModel(selCtx *selection.SelectionContext) string {
	if selCtx == nil || selCtx.AgenticSession == nil {
		return ""
	}
	return strings.TrimSpace(selCtx.AgenticSession.PreviousModel)
}

func currentLearningModelRef(selCtx *selection.SelectionContext) *config.ModelRef {
	if selCtx == nil || selCtx.AgenticSession == nil {
		return nil
	}
	current := currentLearningModel(selCtx)
	if current == "" {
		return nil
	}
	base := &selection.SelectionResult{SelectedModel: current}
	base.SelectedCandidate = selCtx.AgenticSession.PreviousCandidate
	return selection.CurrentSessionCandidate(selCtx, base, current)
}

func selectionContextContainsModel(selCtx *selection.SelectionContext, model string) bool {
	if selCtx == nil || model == "" {
		return false
	}
	for _, candidate := range selCtx.CandidateModels {
		if candidate.Model == model || candidate.LoRAName == model {
			return true
		}
	}
	return false
}

func (r *OpenAIRouter) configuredBackendModel(model string) bool {
	if r == nil || r.Config == nil || strings.TrimSpace(model) == "" {
		return false
	}
	if _, ok := r.Config.ModelConfig[model]; ok {
		return true
	}
	return model == r.Config.DefaultModel
}

func (r *OpenAIRouter) eligibleLearningModelRefs(refs []config.ModelRef, ctx *RequestContext) []config.ModelRef {
	if len(refs) == 0 {
		return nil
	}
	request, err := r.selectionCapabilityRequest(ctx)
	if err != nil {
		return nil
	}
	eligible := make([]config.ModelRef, 0, len(refs))
	for _, ref := range refs {
		if strings.TrimSpace(ref.Model) == "" ||
			!r.configuredBackendModel(ref.Model) ||
			(ctx != nil && !decisionUsesAutomaticOutput(request, ctx.VSRSelectedDecision) && !selection.CandidateRequirementsEnabled(r.candidateRequirements(ctx)) && r.modelRefExceedsContextWindow(ctx, ref, ctx.VSRContextTokenCount)) ||
			(ctx != nil && ctx.VSRPolicyEligibleModelRefs != nil && !modelRefInEligibility(ref, ctx.VSRPolicyEligibleModelRefs)) ||
			(ctx != nil && r.candidateCapabilityMismatch(ctx, ref, request, ctx.VSRSelectedDecision, r.candidateRequirements(ctx), ctx.AutomaticCandidateDemands, contextReservesCounted(ctx)) != nil) {
			continue
		}
		eligible = append(eligible, ref)
	}
	return eligible
}

func cloneSelectionScores(scores map[string]float64) map[string]float64 {
	if scores == nil {
		return nil
	}
	clone := make(map[string]float64, len(scores))
	for key, value := range scores {
		clone[key] = value
	}
	return clone
}

// estimateGateCacheWarmth produces a request-time cache warmth prior for model.
// It estimates ambient cache warmth from TTFT update freshness, which is the
// only cache signal available before the current request executes.
func estimateGateCacheWarmth(model string, now time.Time) (float64, bool) {
	if model == "" {
		return 0, false
	}
	lastUpdated, ok := latency.GetTTFTLastUpdated(model)
	if !ok {
		return 0, false
	}
	if now.IsZero() {
		now = time.Now()
	}
	age := now.Sub(lastUpdated).Seconds()
	if age < 0 {
		age = 0
	}
	warmth := math.Exp(-math.Ln2 * age / latency.FreshnessHalfLifeSeconds)
	if warmth < 0 {
		warmth = 0
	}
	if warmth > 1 {
		warmth = 1
	}
	return warmth, true
}
