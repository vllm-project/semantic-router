package extproc

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

const toolTurnHoldReasonWindow = "tool_turn_hold_window"

// heldWindowToolTurn reports the hold a decision's tool_turn_hold takes on the
// tool turns that follow the one it matched. The decision took over a repair
// the recipe escalated to it, and a recipe that routes by tool results would
// judge every following turn again and drop back to the model the failure
// escalated from before the repair is done. The hold serves those turns from
// the decision instead, within the bound it records, and stops at the repair.
func (r *OpenAIRouter) heldWindowToolTurn(
	originalModel string,
	facts classification.ConversationFacts,
	ctx *RequestContext,
	candidates []config.Decision,
) (toolTurnHold, bool) {
	if ctx.LooperRequest || ctx.Hop != nil || !r.requestModelActsAsAuto(originalModel) ||
		!conversationFactsIndicateActiveToolLoop(facts) {
		return toolTurnHold{}, false
	}
	window, ok := r.instructionEscalationWindow(facts, ctx)
	if !ok || window.HeldClosed {
		return toolTurnHold{}, false
	}
	listed := decisionWithStateKey(ctx.Routing.RecipeName(), window.HeldDecisionName, candidates)
	if listed == nil || listed.ToolTurnHoldSteps() <= 0 || listed.GetFastResponseConfig() != nil ||
		listed.Action != nil || r.shouldUseLooper(listed) {
		return toolTurnHold{}, false
	}
	if !r.withinToolTurnLimit(&window, listed.ToolTurnHold, ctx) {
		return toolTurnHold{}, false
	}
	if reason := toolWindowExit(window, listed, ctx.toolEvidence()); reason != "" {
		ctx.noteWindowExit(reason)
		return toolTurnHold{}, false
	}
	candidate := *window.HeldCandidate
	held, rung, ok := r.holdOn(listed, candidate)
	if !ok || !r.heldCandidateServes(ctx, held, candidate) {
		return toolTurnHold{}, false
	}
	step := window.HeldSteps + 1
	if window.HeldBatch == ctx.toolEvidence().Progress().BatchKey {
		step = window.HeldSteps
	}
	hold := toolTurnHold{
		decision:    held,
		candidate:   candidate,
		rung:        rung,
		windowStep:  step,
		windowLimit: window.HeldLimit,
		windowStart: window.HeldStartBatch,
	}
	logging.ComponentEvent("extproc", "tool_turn_window_held", map[string]interface{}{
		"request_id": ctx.RequestID,
		"decision":   held.Name,
		"model":      candidate.Model,
		"step":       hold.windowStep,
		"limit":      hold.windowLimit,
	})
	return hold, true
}

// The first committed reserve step persists the increased limit. It can
// never renew itself, and it ends as soon as its own evidence disappears.
func (r *OpenAIRouter) withinToolTurnLimit(
	window *sessiontelemetry.RouterSessionSnapshot,
	hold *config.DecisionToolTurnHold,
	ctx *RequestContext,
) bool {
	if hold.RetrySteps > 0 && window.HeldSteps >= hold.Steps {
		evidence := ctx.toolEvidence()
		pending := evidence.RetryPending(window.HeldStartBatch)
		if d := ctx.toolWindowTrace; d != nil {
			d.RetryPending = pending
		}
		if pending && window.HeldLimit == hold.Steps && window.HeldSteps == hold.Steps &&
			evidence.Progress().BatchKey != window.HeldBatch {
			window.HeldLimit += hold.RetrySteps
		}
		if window.HeldLimit > hold.Steps && window.HeldSteps < window.HeldLimit && !pending {
			ctx.noteWindowExit("retry_end")
			return false
		}
	}
	if window.HeldSteps >= window.HeldLimit {
		ctx.noteWindowExit("limit")
		r.observeToolTurnWindow("tool_turn_window_exhausted", *window, ctx)
		return false
	}
	return true
}

// instructionEscalationWindow reads the hold an escalation of this instruction
// opened, whatever step it reached.
func (r *OpenAIRouter) instructionEscalationWindow(
	facts classification.ConversationFacts,
	ctx *RequestContext,
) (sessiontelemetry.RouterSessionSnapshot, bool) {
	key := r.toolTurnHoldKey(ctx)
	if key == "" {
		return sessiontelemetry.RouterSessionSnapshot{}, false
	}
	snapshot, ok := routerSessionSnapshotForKey(ctx, key)
	if !ok || snapshot.HeldLimit <= 0 || snapshot.HeldCandidate == nil || strings.TrimSpace(snapshot.HeldCandidate.Model) == "" {
		return sessiontelemetry.RouterSessionSnapshot{}, false
	}
	if snapshot.HeldUserTurn != facts.TurnIndex+1 {
		if !snapshot.HeldClosed {
			ctx.noteWindowExit("instruction")
		}
		return sessiontelemetry.RouterSessionSnapshot{}, false
	}
	if ctx.toolEvidence == nil || !ctx.toolEvidence().IncludesBatch(snapshot.HeldStartBatch) ||
		!ctx.toolEvidence().IncludesBatch(snapshot.HeldBatch) {
		if !snapshot.HeldClosed {
			ctx.noteWindowExit("prefix")
		}
		return sessiontelemetry.RouterSessionSnapshot{}, false
	}
	if d := ctx.toolWindowTrace; d != nil {
		d.Previous = snapshot.HeldBatch
		d.Origin = snapshot.HeldStartBatch
		if !snapshot.HeldClosed {
			d.Step = snapshot.HeldSteps
			d.Limit = snapshot.HeldLimit
		}
	}
	return snapshot, true
}

// Suppress only consumed positive observations on the decision which held
// them. Other OR alternatives and other decisions still see their own facts.
func (r *OpenAIRouter) freshToolTurnCandidates(candidates []config.Decision, facts classification.ConversationFacts, ctx *RequestContext) []config.Decision {
	window, ok := r.instructionEscalationWindow(facts, ctx)
	if !ok && ctx.consumedSweep.Pair == "" {
		return candidates
	}
	var stale map[string]bool
	if ok {
		stale = consumedToolSignals(ctx, window.HeldBatch)
	}
	out := make([]config.Decision, 0, len(candidates))
	for _, candidate := range candidates {
		key := config.RoutingDecisionKey(ctx.Routing.RecipeName(), candidate.Name)
		var consumed map[string]bool
		if ok && candidate.ToolTurnHoldSteps() > 0 && key == window.HeldDecisionName {
			consumed = stale
		}
		if key == ctx.consumedSweep.Decision && ctx.consumedSweep.Signal != "" {
			if consumed == nil {
				consumed = make(map[string]bool)
			}
			consumed[ctx.consumedSweep.Signal] = true
		}
		if len(consumed) > 0 {
			ctx.noteSuppressedSignals(candidate.Rules, consumed)
			rule, keep := freshToolRule(candidate.Rules, consumed)
			if !keep {
				continue
			}
			candidate.Rules = rule
		}
		out = append(out, candidate)
	}
	return out
}

// A new tool call ID proves a new dispatch, not a new cause. Compare the
// last served prefix with the current run, without changing raw signal counts
// for other decisions. A threshold first crossed after the bound is fresh.
func consumedToolSignals(ctx *RequestContext, batch string) map[string]bool {
	evidence := ctx.toolEvidence()
	p := evidence.Progress()
	same := batch == p.BatchKey
	repeats, reply, failedRetry := evidence.RepetitionAt(batch)
	signals := ctx.Routing.SelectedRecipe().Profile.Signals
	stale := make(map[string]bool)
	for _, rule := range signals.ConversationRules {
		if classification.ConversationCountMatches(rule, 0) {
			continue
		}
		key := config.SignalTypeConversation + ":" + rule.Name
		switch rule.Feature.Source.Type {
		case "failed_tool_result", "recent_tool_error":
			stale[key] = repeats >= 0 || p.NewFailures == 0
		case "failed_test_result", "unresolved_test_failure":
			stale[key] = repeats >= 0 || p.NewTestFailures == 0
		case "invalid_tool_call":
			stale[key] = same
		case "tool_failure_event", "tool_failure_candidate", "tool_timeout", "tool_failure_recurred":
			stale[key] = repeats >= 0
		case "tool_repair_failure":
			stale[key] = same || (repeats >= 0 && failedRetry)
		case "repeated_tool_result":
			stale[key] = same || (repeats > 0 && classification.ConversationCountMatches(rule, repeats))
		case "resumed_tool_repeat":
			stale[key] = same
		case "repeated_assistant_reply":
			stale[key] = same || reply
		case "tool_failure_review":
			stale[key] = same || repeats > 0
		}
	}
	// This input is exclusive. Ordinary semantic questions must remain
	// eligible, even when a conversation rule has the same name.
	if same || repeats > 0 {
		for _, rule := range signals.SystemOneRules {
			if rule.Input.ToolFailureReview || rule.Input.ToolFailureProbe != "" {
				stale[config.SignalTypeSystemOne+":"+rule.Name] = true
			}
		}
	}
	return stale
}

// A consumed positive leaf makes its conjunction false. Removing it from
// an OR leaves all independent alternatives intact. Never invert a guard.
func freshToolRule(node config.RuleNode, stale map[string]bool) (config.RuleNode, bool) {
	if node.IsLeaf() {
		return node, !stale[node.Type+":"+node.Name]
	}
	if len(node.Conditions) == 0 || strings.EqualFold(node.Operator, config.RuleOperatorNot) {
		return node, true
	}
	children := make([]config.RuleNode, 0, len(node.Conditions))
	for _, child := range node.Conditions {
		fresh, keep := freshToolRule(child, stale)
		if keep {
			children = append(children, fresh)
		} else if !strings.EqualFold(node.Operator, config.RuleOperatorOr) {
			return node, false
		}
	}
	node.Conditions = children
	return node, len(children) > 0
}

// The opening evidence determines what can end this window. A resend has
// no new evidence. A hard failure during a stall also needs a matching retry.
func toolWindowExit(window sessiontelemetry.RouterSessionSnapshot, listed *config.Decision, evidence *classification.ToolEvidence) string {
	p := evidence.Progress()
	if p.BatchKey == window.HeldBatch || p.Incomplete || p.NewFailures != 0 {
		return ""
	}
	feedback := evidence.FeedbackSince(window.HeldStartBatch)
	switch listed.ToolTurnHold.ExitMode() {
	case config.ToolTurnHoldExitProgress:
		// Another successful action cannot close an outstanding operation.
		// A stall alone needs new feedback, not just a new call identity.
		switch {
		case feedback.OpenFailure || feedback.OpenTimeout:
			return ""
		case feedback.Recovered:
			return "recovered"
		case feedback.NewObservation:
			return "changed_feedback"
		}
		return ""
	case config.ToolTurnHoldExitRepair:
		if feedback.Recovered && !p.HasOpenFailures {
			return "recovered"
		}
		return ""
	}
	switch {
	case feedback.OpenFailure:
		return ""
	case feedback.OpenTimeout:
		if feedback.Changed && feedback.Succeeded {
			return "timeout_alternative"
		}
	case feedback.Recovered:
		return "recovered"
	case feedback.Changed:
		return "changed_feedback"
	}
	return ""
}

func (r *OpenAIRouter) observeToolTurnWindow(event string, snapshot sessiontelemetry.RouterSessionSnapshot, ctx *RequestContext) {
	logging.ComponentEvent("extproc", event, map[string]interface{}{
		"request_id": ctx.RequestID,
		"decision":   snapshot.HeldDecisionName,
		"steps":      snapshot.HeldSteps,
		"limit":      snapshot.HeldLimit,
		"user_turn":  snapshot.HeldUserTurn,
	})
}

// toolTurnHoldKey is the session state a hold lives in: the key selection
// records the session's decisions under.
func (r *OpenAIRouter) toolTurnHoldKey(ctx *RequestContext) string {
	if ctx == nil || ctx.Routing.IsPassthrough() {
		return ""
	}
	if !explicitToolSession(ctx) {
		return ""
	}
	return routingSessionStateKey(ctx)
}

func explicitToolSession(ctx *RequestContext) bool {
	if ctx == nil || strings.TrimSpace(ctx.SessionID) == "" {
		return false
	}
	switch ctx.SessionProvenance {
	case SessionProvenanceHeader, SessionProvenanceResponseAPI, SessionProvenanceResponseChain:
		return true
	}
	return false
}

// Hash the decoded inference request, including prior messages, call IDs,
// tool results and generation options. Exclude per-dispatch tracking fields.
func requestFingerprint(req *llmprotocol.Request) string {
	if req == nil || len(req.Messages) == 0 {
		return ""
	}
	value := *req
	value.Generation = 0
	value.Trusted.CorrelationID = ""
	h := sha256.New()
	if err := json.NewEncoder(h).Encode(value); err != nil {
		return ""
	}
	return hex.EncodeToString(h.Sum(nil))
}

// identicalRequestRepeats is how many times in a row the session has received
// this request: zero for a new one, one for the first resend. A client that
// resends a request keeps the conversation unchanged, so no other signal moves.
func (r *OpenAIRouter) identicalRequestRepeats(ctx *RequestContext) int {
	if ctx == nil || ctx.requestFingerprint == "" {
		return 0
	}
	key := r.toolTurnHoldKey(ctx)
	if key == "" {
		return 0
	}
	snapshot, ok := routerSessionSnapshotForKey(ctx, key)
	if !ok || snapshot.RequestFingerprint != ctx.requestFingerprint {
		return 0
	}
	return snapshot.RequestRepeats + 1
}

// stagedToolTurnWindow is the hold this request records: the step a held turn
// serves, or the hold a decision's tool_turn_hold opens on the tool turn it
// matched. A request outside a tool loop records none, and neither does a turn
// the recipe judged on its own signals.
func stagedToolTurnWindow(
	selCtx *selection.SelectionContext,
	selected *config.ModelRef,
	activeToolLoop bool,
	ctx *RequestContext,
) *sessiontelemetry.SessionHoldWindow {
	if !activeToolLoop || selected == nil || !explicitToolSession(ctx) || ctx.toolEvidence == nil ||
		(ctx.toolTurnHold == nil && ctx.VSRSelectedDecision.ToolTurnHoldSteps() <= 0) || ctx.toolEvidence().Progress().BatchKey == "" {
		return nil
	}
	userTurn := replayUserTurnIndex(ctx) + 1
	if hold := ctx.toolTurnHold; hold != nil {
		if !hold.holdsWindow() {
			return nil
		}
		return &sessiontelemetry.SessionHoldWindow{
			Decision:   selectionDecisionStateKey(selCtx),
			Candidate:  hold.candidate,
			StartBatch: hold.windowStart,
			Steps:      hold.windowStep,
			Limit:      hold.windowLimit,
			UserTurn:   userTurn,
			Batch:      ctx.toolEvidence().Progress().BatchKey,
		}
	}
	steps := ctx.VSRSelectedDecision.ToolTurnHoldSteps()
	if steps <= 0 {
		return nil
	}
	return &sessiontelemetry.SessionHoldWindow{
		Decision:  selectionDecisionStateKey(selCtx),
		Candidate: *selected,
		Limit:     steps,
		UserTurn:  userTurn,
		Batch:     ctx.toolEvidence().Progress().BatchKey,
	}
}

// holdsWindow reports whether the hold serves under a decision's
// tool_turn_hold rather than under protection.
func (h toolTurnHold) holdsWindow() bool { return h.windowLimit > 0 }

// windowHoldReason is the reason a hold records as protection's action.
func (h toolTurnHold) windowHoldReason() string {
	if h.holdsWindow() {
		return toolTurnHoldReasonWindow
	}
	return toolTurnHoldReason
}

func hasToolWindow(candidates []config.Decision) bool {
	for i := range candidates {
		if candidates[i].ToolTurnHoldSteps() > 0 {
			return true
		}
	}
	return false
}
