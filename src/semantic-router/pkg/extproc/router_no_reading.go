package extproc

import (
	"slices"
	"strings"

	"go.opentelemetry.io/otel/trace"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/decision"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/utils/entropy"
)

// When the decision model's call fails or times out, or it answers nothing
// at or above a rule's threshold, every condition on its rules is left
// unmatched and an instruction matches only its recipe's catch-all decision,
// which routes it as that decision's kind of work. A recipe's no_reading
// policy keeps such an instruction on the step its session holds instead, or
// starts a session that holds none on the policy's start.

const (
	// decisionUnavailableReason is protection's reason for an instruction
	// the decision model gave no reading, which its recipe's no_reading
	// policy routed.
	decisionUnavailableReason = "decision_unavailable"
	// noReadingBelowThreshold is why the decision model gave no reading when
	// each rule it was asked answered with nothing that matched.
	noReadingBelowThreshold = "below_threshold"
)

// noReadingCause is why the decision model gave a request no reading: the
// error one of its rules failed with, or below_threshold when they all
// answered with nothing that matched. It reports false when one of them gave
// a reading, an answer that matched other than by a fail-closed policy, or
// when the request asked none of them. only names the rules that count;
// empty, every request-stage systemone rule among rules does.
func noReadingCause(signals *classification.SignalResults, rules []config.SystemOneRule, only []string) (string, bool) {
	if signals == nil {
		return "", false
	}
	cause, asked := "", 0
	for _, rule := range rules {
		if rule.EffectiveStage() != config.SystemOneStageRequest || (len(only) > 0 && !slices.Contains(only, rule.Name)) {
			continue
		}
		key := config.SignalTypeSystemOne + ":" + rule.Name
		failure, failed := signals.SignalErrors[key]
		_, answered := signals.SignalValues[key]
		if !failed && !answered {
			continue
		}
		asked++
		if systemOneRuleMatched(signals, rule.Name) && !signals.SignalErrorMatches[key] {
			return "", false
		}
		if failed && cause == "" {
			cause = failure
		}
	}
	if asked == 0 {
		return "", false
	}
	if cause == "" {
		cause = noReadingBelowThreshold
	}
	return cause, true
}

// systemOneRuleMatched reports whether a systemone rule, or one of its
// options, matched.
func systemOneRuleMatched(signals *classification.SignalResults, rule string) bool {
	return slices.ContainsFunc(signals.MatchedSystemOneRules, func(reference string) bool {
		return reference == rule || strings.HasPrefix(reference, rule+":")
	})
}

// noReadingHold is how a user instruction the decision model gave no reading
// is routed under its recipe's no_reading hold, when it matched only a
// catch-all decision: on the step protection holds for its session, else on
// the policy's start step. It reports false for any other request, and for
// one whose session holds no step and whose policy's start names no step or
// one that cannot serve it, which routes as the start decision
// (noReadingStartDecision).
func (r *OpenAIRouter) noReadingHold(
	originalModel string,
	ctx *RequestContext,
	result *decision.DecisionResult,
	signals *classification.SignalResults,
	facts classification.ConversationFacts,
	candidates []config.Decision,
) (toolTurnHold, bool) {
	recipe := ctx.Routing.SelectedRecipe()
	if recipe == nil || !recipe.Profile.NoReading.Holds() || result == nil || result.Decision == nil ||
		!result.Decision.Rules.IsCatchAll() || conversationFactsIndicateActiveToolLoop(facts) ||
		ctx.LooperRequest || ctx.Hop != nil || !r.requestModelActsAsAuto(originalModel) {
		return toolTurnHold{}, false
	}
	policy := recipe.Profile.NoReading
	cause, ok := noReadingCause(signals, recipe.Profile.Signals.SystemOneRules, policy.Rules)
	if !ok {
		return toolTurnHold{}, false
	}
	ctx.noReadingCause = cause
	if hold, ok := r.sessionHeldStep(ctx, candidates); ok {
		hold.unavailable = true
		return hold, true
	}
	if start := policy.Start; start != nil {
		listed := decisionNamed(start.Decision, candidates)
		if ref := start.StartRef(listed); ref != nil {
			if held, rung, ok := r.holdOn(listed, *ref); ok && r.heldCandidateServes(ctx, held, *ref) {
				return toolTurnHold{decision: held, candidate: *ref, rung: rung, start: true}, true
			}
		}
	}
	return toolTurnHold{}, false
}

// noReadingStartDecision is the decision an instruction the decision model
// gave no reading starts on when noReadingHold held it on no step: its
// policy's start decision, which selects as when it matches; nil when the
// policy names none.
func noReadingStartDecision(ctx *RequestContext, candidates []config.Decision) *config.Decision {
	recipe := ctx.Routing.SelectedRecipe()
	if ctx.noReadingCause == "" || recipe == nil || recipe.Profile.NoReading.Start == nil {
		return nil
	}
	return decisionNamed(recipe.Profile.NoReading.Start.Decision, candidates)
}

// decisionNamed is the candidate decision named name, nil when none is.
func decisionNamed(name string, candidates []config.Decision) *config.Decision {
	for index := range candidates {
		if candidates[index].Name == name {
			return &candidates[index]
		}
	}
	return nil
}

// sessionHeldStep is the step protection's key holds for the request, on the
// decision it was held under, for the same user: protection runs, the key
// holds a model, and that decision is still a candidate, selects a model in
// apply or bypass mode, lists the model, and the model can serve the request.
func (r *OpenAIRouter) sessionHeldStep(ctx *RequestContext, candidates []config.Decision) (toolTurnHold, bool) {
	cfg := r.Config.RouterLearning.Protection
	if !r.Config.RouterLearning.Enabled || !cfg.EffectiveEnabled() {
		return toolTurnHold{}, false
	}
	identity, ok := r.protectionIdentity(ctx, cfg)
	if !ok {
		return toolTurnHold{}, false
	}
	snapshot, ok := routerSessionSnapshotForKey(ctx, config.RoutingNamespaceKey(ctx.Routing.RecipeName(), identity.memoryKey))
	if !ok || strings.TrimSpace(snapshot.CurrentModel) == "" || snapshot.UserID != extractUserID(ctx) {
		return toolTurnHold{}, false
	}
	return r.holdOnSnapshot(ctx, snapshot.LastDecisionName, heldCandidate(snapshot), candidates)
}

// noteDecisionUnavailable records decision_unavailable as protection's
// reason for an instruction the no_reading policy routed without a hold: on
// its start decision, or on the catch-all decision when it names no start.
func noteDecisionUnavailable(ctx *RequestContext) {
	policy, ok := ctx.VSRLearningPolicies.Policy(routerLearningMethodProtection)
	if !ok || ctx.toolTurnHold != nil {
		return
	}
	policy.Reason = decisionUnavailableReason
	ctx.VSRLearningPolicies.Set(policy)
	ctx.VSRLearningPolicy = &policy
}

// applyNoReadingHold routes an instruction the decision model gave no reading
// on hold: its decision as if it had matched, with its plugins, and the held
// or start step, which the decision's other models back as its failover.
func (r *OpenAIRouter) applyNoReadingHold(
	hold toolTurnHold,
	originalModel string,
	userContent string,
	ctx *RequestContext,
) (string, float64, entropy.ReasoningDecision, string, error) {
	ctx.toolTurnHold = &hold
	observeDecisionIdentity(ctx, trace.SpanFromContext(ctx.TraceContext), hold.decision)
	logging.ComponentEvent("extproc", "no_reading_decision_held", map[string]interface{}{
		"request_id": ctx.RequestID,
		"decision":   hold.decision.Name,
		"model":      hold.candidate.Model,
		"cause":      ctx.noReadingCause,
		"start":      hold.start,
	})
	return r.finalizeDecisionEvaluation(&decision.DecisionResult{Decision: hold.decision}, originalModel, userContent, ctx)
}
