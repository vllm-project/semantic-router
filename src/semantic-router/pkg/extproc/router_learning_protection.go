package extproc

import (
	"context"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

const (
	protectionReasonMissingIdentity = "missing_identity"
	// protectionReasonKeepCurrentModel is why protection kept the model of a
	// decision whose retention sets keep_current_model.
	protectionReasonKeepCurrentModel = "retention_keep_current_model"
)

type routerLearningProtectionPreflight struct {
	enabled         bool
	mode            string
	scope           string
	samplingAllowed bool
	identity        routerLearningIdentity
	config          config.RouterLearningProtectionConfig
	policy          routerLearningPolicy
	// stays are the models a session that protection binds may be kept on: its
	// decision's selection, and its own unless the decision drifted. Without
	// such a session there are none.
	stays []string
}

func (r *OpenAIRouter) applyProtectionPreflight(input routerLearningInput) routerLearningProtectionPreflight {
	cfg, ok := r.protectionConfig(input.selCtx, input.baseResult, input.selectedModelRef, input.ctx)
	mode := protectionMode(input.ctx)
	scope := cfg.EffectiveScope()
	preflight := routerLearningProtectionPreflight{
		enabled: false,
		mode:    mode,
		scope:   scope,
		config:  cfg,
	}
	if !ok {
		return preflight
	}
	identity, identityOK := r.protectionIdentity(input.ctx, cfg)
	if identityOK {
		preflight.identity = identity
		if input.ctx != nil {
			input.ctx.VSRLearningSessionID = identity.memoryKey
			input.ctx.VSRLearningConversationID = identity.declaredConversationID()
			input.ctx.protectionKeyApart = identity.sideClass != ""
		}
	}
	if mode == config.DecisionAdaptationModeBypass {
		preflight.policy = newProtectionPolicy(input.ctx, cfg, mode, routerLearningActionBypass, "decision_bypass", scope)
		return preflight
	}
	if !identityOK {
		preflight.policy = newProtectionPolicy(input.ctx, cfg, mode, routerLearningActionSuppressSampling, protectionReasonMissingIdentity, scope)
		return preflight
	}
	if input.ctx != nil {
		configureProgressEvidence(input.ctx, progressGateConfig(cfg.Tuning), time.Now())
	}

	preflight.enabled = true
	if mode == config.DecisionAdaptationModeObserve {
		preflight.samplingAllowed = true
		preflight.policy = newProtectionPolicy(input.ctx, cfg, mode, routerLearningActionObserve, "observe_only", scope)
		return preflight
	}
	// Sampling and the switch guard must read the same scoped identity, not
	// the session-only state populated for the base selector.
	input.selCtx = r.protectionSelectionContext(input.selCtx, input.ctx, identity)
	preflight.stays = []string{input.selectedModelRef.Model}
	if session := input.selCtx.AgenticSession; session != nil && (session.HasNonPortableContext || !selectionDecisionDrift(input.selCtx)) {
		preflight.stays = append(preflight.stays, currentLearningModel(input.selCtx))
	}
	samplingAllowed, reason := protectionSamplingDecision(input, mode)
	preflight.samplingAllowed = samplingAllowed
	action := routerLearningActionSuppressSampling
	if preflight.samplingAllowed {
		action = routerLearningActionAllowSampling
	}
	preflight.policy = newProtectionPolicy(input.ctx, cfg, mode, action, reason, scope)
	preflight.policy.Details.Protection.samplingPolicy = samplingPolicyValue(preflight.samplingAllowed)
	return preflight
}

func protectionSamplingDecision(input routerLearningInput, mode string) (bool, string) {
	if mode != config.DecisionAdaptationModeApply {
		return false, "observe_or_bypass"
	}
	if input.ctx == nil {
		return true, "no_tool_or_protocol_state"
	}
	if decisionSuppressesSampling(input.ctx) {
		return false, "decision_mode_not_apply"
	}
	if facts := input.ctx.VSRConversationFacts; conversationFactsIndicateActiveToolLoop(facts) {
		return false, "tool_or_protocol_state"
	}
	return agenticSessionSamplingDecision(input.selCtx)
}

func decisionSuppressesSampling(ctx *RequestContext) bool {
	return ctx != nil &&
		ctx.VSRSelectedDecision != nil &&
		ctx.VSRSelectedDecision.Adaptations.AdaptationMode() != config.DecisionAdaptationModeApply
}

func agenticSessionSamplingDecision(selCtx *selection.SelectionContext) (bool, string) {
	if selCtx == nil || selCtx.AgenticSession == nil {
		return true, "no_tool_or_protocol_state"
	}
	session := selCtx.AgenticSession
	if session.ActiveToolLoop || session.HasNonPortableContext {
		return false, "tool_or_protocol_state"
	}
	if sessionHasWarmPreviousModel(session) {
		return false, "steady_state"
	}
	return true, "no_tool_or_protocol_state"
}

func sessionHasWarmPreviousModel(session *selection.AgenticSessionContext) bool {
	return session != nil &&
		strings.TrimSpace(session.PreviousModel) != "" &&
		session.CacheWarmthOK &&
		session.CacheWarmth >= 0.65
}

func samplingPolicyValue(allowed bool) string {
	if allowed {
		return "allowed"
	}
	return "suppressed"
}

func (r *OpenAIRouter) applyProtectionSwitch(
	input routerLearningInput,
	preflight routerLearningProtectionPreflight,
	proposal routerLearningDecision,
) (out routerLearningDecision, err error) {
	var release protectionReleaseVerdict
	defer func() {
		if err == nil {
			applyProtectionReleasePolicy(input.ctx, &out, release)
		}
	}()
	baseResult := firstNonNilSelectionResult(proposal.selectionResult, input.baseResult)
	baseCtx := firstNonNilSelectionContext(proposal.selectionContext, input.selCtx)
	baseRef := firstNonNilModelRef(proposal.selectedModelRef, input.selectedModelRef)
	decision := routerLearningDecision{
		selectionContext: baseCtx,
		selectionResult:  baseResult,
		selectedModelRef: baseRef,
	}
	if preflight.mode == config.DecisionAdaptationModeBypass {
		// Bypass disables learning policy, not conversation ownership. Stage the
		// selected hard-policy route under the same scoped key that a following
		// tool-loop hard lock will read.
		if preflight.identity.memoryKey != "" {
			decision.selectionContext = r.protectionSelectionContext(baseCtx, input.ctx, preflight.identity)
		}
		decision.changesModel = learningChangesModel(input.baseResult, baseResult)
		decision.policy = preflight.policy
		release = unavailableProtectionRelease(input.ctx, preflight.config, protectionReleaseReasonProtectionBypassed)
		recordProtectionReleaseWarning(input.ctx, release)
		return decision, nil
	}
	if !preflight.enabled {
		reason := protectionReleaseReasonProtectionDisabled
		if preflight.policy.Reason == protectionReasonMissingIdentity {
			reason = preflight.policy.Reason
		}
		release = unavailableProtectionRelease(input.ctx, preflight.config, reason)
		recordProtectionReleaseWarning(input.ctx, release)
		decision.changesModel = learningChangesModel(input.baseResult, baseResult)
		decision.policy = preflight.policy
		return decision, nil
	}
	learningCtx := r.protectionSelectionContext(baseCtx, input.ctx, preflight.identity)
	release = evaluateProtectionRelease(input.ctx, preflight.config, learningCtx.AgenticSession, preflight.mode)
	recordProtectionReleaseWarning(input.ctx, release)
	if release.honored {
		learningCtx.AgenticSession.ReleaseHonored = true
	}
	if progressGateConfig(preflight.config.Tuning).Enabled {
		learningCtx = r.progressEligibleContext(input.ctx, learningCtx)
		if learningCtx == nil || len(learningCtx.CandidateModels) == 0 {
			input.ctx.VSRProgressGateError = fmt.Errorf("%w: progress gate hard filters", selection.ErrNoEligibleCandidates)
			return decision, nil
		}
	}
	// A release asks for a fresh decision, so neither the session scope's
	// held-model shortcut nor rescue evidence applies to it. A decision that
	// keeps the current model is that fresh decision, and keeps it; a
	// retention move to another step is not held back by the shortcut.
	var rescue routerLearningDecision
	if !release.honored {
		var rescued bool
		rescue, rescued = r.protectionRescueDecision(input, learningCtx, preflight, proposal)
		if rescued {
			return rescue, nil
		}
	}
	if input.ctx.movesStep() {
		// A move to another step is protection's own action: it routes to its
		// step, whose failover can list the held model, and neither the held
		// model's shortcut nor the switch guard keeps the session from it.
		return r.protectionDecisionFromResult(input, learningCtx, baseResult, preflight, proposal), nil
	}
	if protected, ok := heldModelProtectedResult(preflight.config, baseResult, learningCtx, preflight.identity, release.honored, retentionKeepsCurrentModel(input.ctx)); ok {
		attachRejectedRescue(protected, rescue.selectionResult)
		return r.protectionDecisionFromResult(input, learningCtx, protected, preflight, proposal), nil
	}

	result, err := r.selectProtectionResultForContext(selectionRequestContext(input.ctx), preflight.config, baseResult, learningCtx, input.ctx)
	if err != nil {
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			return routerLearningDecision{}, err
		}
		hardOwnership := progressHardLock(learningCtx) != ""
		if preflight.mode == config.DecisionAdaptationModeApply && (errors.Is(err, selection.ErrNoEligibleCandidates) || hardOwnership) {
			return routerLearningDecision{}, fmt.Errorf("router learning protection: %w", err)
		}
		if preflight.mode == config.DecisionAdaptationModeObserve {
			return r.protectionDecisionFromResult(input, learningCtx, nil, preflight, proposal), nil
		}
		decision.selectionContext = input.selCtx
		decision.selectionResult = input.baseResult
		decision.selectedModelRef = input.selectedModelRef
		decision.policy = newProtectionPolicy(input.ctx, preflight.config, preflight.mode, routerLearningActionHoldCurrent, "protection_unavailable", preflight.scope)
		attachRejectedRescue(decision.selectionResult, rescue.selectionResult)
		decision.policy.Details.Protection.trace = protectionTraceFromResult(decision.selectionResult)
		if progressGateConfig(preflight.config.Tuning).Enabled && input.ctx != nil {
			baseCandidate := firstNonNilModelRef(
				input.selectedModelRef,
				selectedModelRefFromResult(learningCtx, input.baseResult),
			)
			if reason := r.progressCandidateReason(input.ctx, learningCtx, baseCandidate); reason != "" {
				input.ctx.VSRProgressGateError = fmt.Errorf("%w: %s", selection.ErrNoEligibleCandidates, reason)
			}
		}
		return decision, nil
	}
	attachRejectedRescue(result, rescue.selectionResult)
	return r.protectionDecisionFromResult(input, learningCtx, result, preflight, proposal), nil
}

func (r *OpenAIRouter) protectionRescueDecision(
	input routerLearningInput,
	learningCtx *selection.SelectionContext,
	preflight routerLearningProtectionPreflight,
	proposal routerLearningDecision,
) (routerLearningDecision, bool) {
	if preflight.mode != config.DecisionAdaptationModeApply || learningCtx == nil {
		return routerLearningDecision{}, false
	}
	// Experience can justify a rescue at a portable turn boundary, but cannot
	// transfer an in-flight tool loop or opaque provider state to another model.
	if session := learningCtx.AgenticSession; session != nil && (session.ActiveToolLoop || session.HasNonPortableContext) {
		return routerLearningDecision{}, false
	}
	current := currentLearningModel(learningCtx)
	proposalResult := protectionRescueProposalResult(input, proposal, current)
	proposalModel := selectedModelName(proposalResult)
	if current == "" || proposalModel == "" || current == proposalModel {
		return routerLearningDecision{}, false
	}
	currentRef := currentLearningModelRef(learningCtx)
	proposedRef := selectedModelRefFromResult(learningCtx, proposalResult)
	if !r.protectionRescueEvidence(preflight.config, learningCtx, input.ctx, current, proposalModel, proposalResult) {
		return routerLearningDecision{}, false
	}
	selected := selectedModelRefFromResult(learningCtx, proposalResult)
	if selected == nil {
		return routerLearningDecision{}, false
	}
	result := *proposalResult
	result.AllScores = cloneSelectionScores(proposalResult.AllScores)
	result.Reasoning = "router_learning protection: rescue switch"
	result.SessionPolicy = rescueProtectionTrace(
		preflight.config,
		input.baseResult,
		proposalResult,
		learningCtx,
		preflight.identity,
		current,
		proposalModel,
	)
	selector := selection.NewSessionAwareSelector(protectionSelectionConfig(preflight.config))
	selector.InitializeFromConfig(r.Config.ModelConfig)
	gateDecision, gateTrace, gateRan := r.switchGateVerdict(
		preflight.config, input.ctx, learningCtx, current, proposalModel,
		selector.IsDowngrade(currentRef, proposedRef),
	)
	if gateRan {
		gateTrace.Source = "rescue"
		attachSwitchGateTrace(&result, gateTrace)
		hardReason := progressHardLock(learningCtx)
		if hardReason == "" {
			hardReason = r.progressCandidateReason(input.ctx, learningCtx, selected)
		}
		if hardReason != "" {
			gateTrace.Decision, gateTrace.Reason = selection.GateDecisionSuppress, hardReason
		}
		if gateDecision.Suppressed() || hardReason != "" {
			finishProgressTrace(gateTrace, current, true, "rescue_rejected")
			return routerLearningDecision{selectionResult: &result}, false
		}
		finishProgressTrace(gateTrace, proposalModel, false, "proposal_accepted")
	}
	policy := protectionRescuePolicyFromSelectionResult(
		&result,
		preflight.identity,
		preflight.mode,
		selectedModelName(input.baseResult),
		proposalModel,
		proposalModel,
		preflight.config,
	)
	return routerLearningDecision{
		selectionContext: learningCtx,
		selectionResult:  &result,
		selectedModelRef: selected,
		changesModel:     learningChangesModel(input.baseResult, &result),
		policy:           policy,
	}, true
}

func protectionRescueProposalResult(
	input routerLearningInput,
	proposal routerLearningDecision,
	current string,
) *selection.SelectionResult {
	proposalResult := firstNonNilSelectionResult(proposal.selectionResult, input.baseResult)
	if selectedModelName(proposalResult) != current {
		return proposalResult
	}
	if selectedModelName(input.baseResult) != current {
		return input.baseResult
	}
	return proposalResult
}

func (r *OpenAIRouter) protectionRescueEvidence(
	cfg config.RouterLearningProtectionConfig,
	learningCtx *selection.SelectionContext,
	ctx *RequestContext,
	current string,
	proposal string,
	proposalResult *selection.SelectionResult,
) bool {
	tier := decisionTier(ctx)
	decision := selectionDecisionStateKey(learningCtx)
	currentExp := r.learningExperience(ctx, decision, tier, current)
	proposalExp := r.learningExperience(ctx, decision, tier, proposal)
	currentWeak := currentExp.UnderpoweredCount >= 2 && currentExp.UnderpoweredCount > currentExp.GoodFitCount
	currentUnreliable := currentExp.FailedCount >= 2
	if !currentWeak && !currentUnreliable {
		return false
	}
	if proposalExp.GoodFitCount > proposalExp.UnderpoweredCount {
		return true
	}
	proposalScore, proposalKnown := scoreFromSelectionResult(proposalResult, proposal)
	currentScore, currentKnown := scoreFromSelectionResult(proposalResult, current)
	advantage := proposalScore - currentScore
	if proposalResult != nil && proposalResult.ScoreDirection == selection.LowerIsBetter {
		advantage = -advantage
	}
	return proposalKnown && currentKnown && advantage >= learningSwitchMargin(cfg)
}

func (r *OpenAIRouter) protectionDecisionFromResult(
	input routerLearningInput,
	learningCtx *selection.SelectionContext,
	result *selection.SelectionResult,
	preflight routerLearningProtectionPreflight,
	proposal routerLearningDecision,
) routerLearningDecision {
	enteredCtx := firstNonNilSelectionContext(proposal.selectionContext, input.selCtx)
	enteredResult := firstNonNilSelectionResult(proposal.selectionResult, input.baseResult)
	enteredRef := firstNonNilModelRef(proposal.selectedModelRef, input.selectedModelRef)
	baseModel := selectedModelName(input.baseResult)
	proposalModel := selectedModelName(enteredResult)
	if preflight.mode == config.DecisionAdaptationModeObserve {
		if result != nil && result.SessionPolicy != nil {
			finishProgressTrace(result.SessionPolicy.SwitchGate, proposalModel, false, "protection_observe")
		}
		policy := protectionPolicyFromSelectionResult(
			result,
			preflight.identity,
			preflight.mode,
			baseModel,
			proposalModel,
			proposalModel,
			preflight.config,
		)
		policy.Action = routerLearningActionObserve
		policy.Reason = "observe_only"
		return routerLearningDecision{
			selectionContext: enteredCtx,
			selectionResult:  enteredResult,
			selectedModelRef: enteredRef,
			changesModel:     learningChangesModel(input.baseResult, enteredResult),
			policy:           policy,
		}
	}
	selected := selectedModelRefFromResult(learningCtx, result)
	if selected == nil {
		logging.Warnf("[RouterLearning] protection selected %s but no model ref was available", result.SelectedModel)
		return routerLearningDecision{
			selectionContext: input.selCtx,
			selectionResult:  input.baseResult,
			selectedModelRef: input.selectedModelRef,
			policy:           newProtectionPolicy(input.ctx, preflight.config, preflight.mode, routerLearningActionHoldCurrent, "selected_model_missing", preflight.scope),
		}
	}
	finalModel := selectedModelName(result)
	logLoopRelease(input.ctx, result)
	policy := protectionPolicyFromSelectionResult(
		result,
		preflight.identity,
		preflight.mode,
		baseModel,
		proposalModel,
		finalModel,
		preflight.config,
	)
	return routerLearningDecision{
		selectionContext: learningCtx,
		selectionResult:  result,
		selectedModelRef: selected,
		changesModel:     learningChangesModel(input.baseResult, result),
		policy:           policy,
	}
}

func (r *OpenAIRouter) protectionConfig(
	selCtx *selection.SelectionContext,
	baseResult *selection.SelectionResult,
	selectedModelRef *config.ModelRef,
	ctx *RequestContext,
) (config.RouterLearningProtectionConfig, bool) {
	if r == nil || r.Config == nil || selCtx == nil || baseResult == nil || selectedModelRef == nil || ctx == nil {
		return config.RouterLearningProtectionConfig{}, false
	}
	learningCfg := r.Config.RouterLearning
	cfg := learningCfg.Protection
	if ctx.VSRSelectedDecision != nil {
		cfg.Tuning = ctx.VSRSelectedDecision.Adaptations.ApplyProtectionTuning(cfg.Tuning)
	}
	return cfg, learningCfg.Enabled && cfg.EffectiveEnabled()
}

func protectionMode(ctx *RequestContext) string {
	if ctx != nil && ctx.VSRSelectedDecision != nil {
		return ctx.VSRSelectedDecision.Adaptations.ProtectionMode()
	}
	return config.DecisionAdaptationModeApply
}

// selectProtectionResultForContext runs the session-aware selector and then
// gates any proposed switch on recent-outcome evidence. The gate can only
// suppress: a suppressed switch holds the current model and records why.
func (r *OpenAIRouter) selectProtectionResultForContext(
	ctx context.Context,
	cfg config.RouterLearningProtectionConfig,
	baseResult *selection.SelectionResult,
	learningCtx *selection.SelectionContext,
	requestCtx *RequestContext,
) (*selection.SelectionResult, error) {
	selector := selection.NewSessionAwareSelector(protectionSelectionConfig(cfg))
	selector.SetBaseSelector(learningSelectionResult{result: baseResult})
	if r.Config.ModelConfig != nil {
		selector.InitializeFromConfig(r.Config.ModelConfig)
	}
	if requestCtx != nil && requestCtx.learningPreview != nil {
		selector.SetLookupTable(requestCtx.learningPreview.lookup)
	} else if r.LookupTable != nil {
		selector.SetLookupTable(r.LookupTable)
	}

	result, err := selector.Select(ctx, learningCtx)
	if err != nil {
		return nil, err
	}
	if err := selection.ValidateSelectionResult(learningCtx, result); err != nil {
		return nil, err
	}
	r.applySwitchGateToResult(cfg, requestCtx, learningCtx, selector, result)
	return result, nil
}

// applySwitchGateToResult gates a proposed switch and rewrites the result to
// hold the current model when the gate enforces a suppression. The trace is
// attached in both modes so replay explains allowed and suppressed switches
// alike.
func (r *OpenAIRouter) applySwitchGateToResult(
	cfg config.RouterLearningProtectionConfig,
	ctx *RequestContext,
	learningCtx *selection.SelectionContext,
	selector *selection.SessionAwareSelector,
	result *selection.SelectionResult,
) {
	if result == nil {
		return
	}
	current := currentLearningModelRef(learningCtx)
	currentModel := currentLearningModel(learningCtx)
	proposedModel := selectedModelName(result)
	proposed := selectedModelRefFromResult(learningCtx, result)
	downgrade := selector.IsDowngrade(current, proposed)

	decision, trace, ran := r.switchGateVerdict(cfg, ctx, learningCtx, currentModel, proposedModel, downgrade)
	if !ran {
		return
	}
	attachSwitchGateTrace(result, trace)
	hardReason := progressHardLock(learningCtx)
	if hardReason == "" {
		hardReason = r.progressCandidateReason(ctx, learningCtx, proposed)
	}
	if hardReason != "" {
		trace.Decision, trace.Reason = selection.GateDecisionSuppress, hardReason
	}
	if !decision.Suppressed() && hardReason == "" {
		finishProgressTrace(trace, proposedModel, false, "proposal_accepted")
		return
	}
	// A client release replaces the evidence and oscillation rules with its own
	// user-turn interval; hard eligibility above still applies.
	if hardReason == "" && learningCtx.AgenticSession != nil && learningCtx.AgenticSession.ReleaseHonored {
		trace.Decision, trace.Reason = selection.GateDecisionSwitch, switchGateReasonRelease
		finishProgressTrace(trace, proposedModel, false, "proposal_accepted")
		return
	}
	if reason := r.progressCandidateReason(ctx, learningCtx, current); reason != "" {
		finishProgressTrace(trace, proposedModel, false, "current_ineligible:"+reason)
		if hardReason != "" && ctx != nil {
			ctx.VSRProgressGateError = fmt.Errorf("%w: %s", selection.ErrNoEligibleCandidates, hardReason)
		}
		return
	}
	if holdCurrentModelInResult(learningCtx, result, current) {
		finishProgressTrace(trace, currentModel, true, "switch_suppressed")
		logSwitchGateSuppression(ctx, currentModel, proposedModel, decision)
	}
}

// holdCurrentModelInResult rewrites result to keep currentModel, but only when
// that model is still a valid candidate for this request.
func holdCurrentModelInResult(
	learningCtx *selection.SelectionContext,
	result *selection.SelectionResult,
	current *config.ModelRef,
) bool {
	if result == nil || current == nil {
		return false
	}
	if !selectionContextContainsCandidate(learningCtx, *current) {
		return false
	}
	held := *current
	if held.UseReasoning != nil {
		enabled := *held.UseReasoning
		held.UseReasoning = &enabled
	}
	result.SelectedCandidate = &held
	result.SelectedModel = held.Model
	result.LoRAName = held.LoRAName
	result.Reasoning = "router_learning protection: progress gate suppressed switch"
	if result.SessionPolicy != nil {
		result.SessionPolicy.SelectedModel = held.Model
		result.SessionPolicy.DecisionReason = "progress_gate_suppressed"
	}
	return true
}

// protectionConversationID is the conversation id protection keys on, the
// header it came from and whether the Router derived it: the configured
// conversation header, else, under scope conversation and only beside a
// session id, the thread Codex names, the conversation Antigravity names or
// the request's conversation start. A
// session that sends no conversation header thus keeps each of its
// conversations, such as an agent's main thread and its side calls, under its
// own key instead of sharing one.
func protectionConversationID(
	ctx *RequestContext,
	cfg config.RouterLearningProtectionConfig,
	sessionID string,
) (string, string, bool) {
	header := cfg.HeaderName("conversation")
	if conversationID := strings.TrimSpace(headerValueCI(ctx, header)); conversationID != "" {
		return conversationID, header, false
	}
	if sessionID == "" || cfg.EffectiveScope() != config.RouterLearningScopeConversation {
		return "", header, false
	}
	if thread, threadHeader := codexConversationThread(ctx); thread != "" {
		return thread, threadHeader, false
	}
	if conversation := ctx.antigravity().conversation; conversation != "" {
		return conversation, "", false
	}
	if root := ctx.responseChainRoot(); root != "" {
		return root, header, true
	}
	conversationID := ctx.conversationStart()
	return conversationID, header, conversationID != ""
}

// protectionSessionOrSynthesized is the session protection keys on and the
// header it reads it from. A request that names none, under
// identity.synthesize: conversation_start, is keyed on its conversation: the
// one it names, else a Responses chain's root, else the fingerprint of how it
// starts. The last two are marked synthesized.
func protectionSessionOrSynthesized(ctx *RequestContext, cfg config.RouterLearningProtectionConfig) (string, string, bool) {
	sessionID, header := protectionSessionID(ctx, cfg)
	if sessionID != "" || cfg.Identity.Synthesize != config.RouterLearningIdentitySynthesizeConversationStart {
		return sessionID, header, false
	}
	if conversationID, conversationHeader, _ := protectionConversationID(ctx, cfg, ""); conversationID != "" {
		return conversationID, conversationHeader, false
	}
	if root := ctx.responseChainRoot(); root != "" {
		return root, header, true
	}
	if start := ctx.conversationStart(); start != "" {
		return start, header, true
	}
	return "", header, false
}

// derivedConversationSource is where a derived conversation id came from: a
// Responses chain's root, or the conversation's start.
func derivedConversationSource(ctx *RequestContext, conversationID string, derived bool) SessionProvenance {
	switch {
	case !derived:
		return ""
	case conversationID != "" && conversationID == ctx.responseChainRoot():
		return SessionProvenanceResponseChain
	}
	return SessionProvenanceMessageHash
}

// responseChainRoot is the conversation of a Responses request whose turns
// are tied by retained lineage, which carries no conversation start of its
// own: the root of its previous_response_id chain, or, for the request that
// starts a stored chain, the response it creates. It is derived, keyed with
// the deployment's secret as a conversation start is, and never the client's
// own id.
func (ctx *RequestContext) responseChainRoot() string {
	state := ctx.ResponseObjectState
	if state == nil || state.CarriesWholeConversation() {
		return ""
	}
	root := state.GeneratedResponseID
	if state.PreviousResponseID != "" {
		root = ""
		if len(state.ConversationHistory) > 0 && state.ConversationHistory[0] != nil {
			root = state.ConversationHistory[0].ID
		}
	}
	if root == "" {
		return ""
	}
	return "resp-root-" + hex.EncodeToString(conversationStartDigest("response-root\n" + root))[:16]
}

func (r *OpenAIRouter) protectionIdentity(
	ctx *RequestContext,
	cfg config.RouterLearningProtectionConfig,
) (routerLearningIdentity, bool) {
	scope := cfg.EffectiveScope()
	sessionID, sessionHeader, synthesized := protectionSessionOrSynthesized(ctx, cfg)
	agentID, agentHeader := protectionAgentID(ctx, cfg)
	conversationID, conversationHeader, conversationDerived := protectionConversationID(ctx, cfg, sessionID)
	if sessionID == "" && scope == config.RouterLearningScopeConversation && conversationID != "" && !conversationDerived {
		// A client that names its conversation and no session, such as a
		// browser chat, holds that conversation as a session of its own.
		sessionID, sessionHeader = conversationID, conversationHeader
	}
	if sessionID == "" {
		return routerLearningIdentity{}, false
	}
	components := []string{sessionID}
	if scope == config.RouterLearningScopeConversation {
		if conversationID == "" {
			return routerLearningIdentity{}, false
		}
		components = append(components, conversationID)
	}
	if agentID != "" {
		// The marker component gives agent keys a component count no session
		// or conversation key has, so the two can never collide.
		components = append(components, "agent", agentID)
	}
	sideClass, agentKey := protectionSideRequestClass(ctx), ""
	if sideClass != "" {
		agentKey = sessionKey(ctx, config.DefaultRecipeName, components...)
		components = append(components, "class", sideClass)
	}
	identity := routerLearningIdentity{
		sessionID:           sessionID,
		conversationID:      conversationID,
		conversationDerived: conversationDerived,
		conversationSource:  derivedConversationSource(ctx, conversationID, conversationDerived),
		sessionSynthesized:  synthesized,
		memoryKey:           sessionKey(ctx, config.DefaultRecipeName, components...),
		scope:               scope,
		sessionHeader:       sessionHeader,
		conversationHeader:  conversationHeader,
		agentID:             agentID,
		agentHeader:         agentHeader,
		sideClass:           sideClass,
		agentKey:            agentKey,
	}
	r.continueConversation(ctx, &identity)
	return identity, true
}

func (r *OpenAIRouter) protectionSelectionContext(
	selCtx *selection.SelectionContext,
	ctx *RequestContext,
	identity routerLearningIdentity,
) *selection.SelectionContext {
	learningReqCtx := *ctx
	learningReqCtx.responseThread = nil
	learningReqCtx.SessionID = identity.sessionID
	learningReqCtx.PreviousModel = ""
	learningReqCtx.SessionIdleKnown = false
	learningReqCtx.SessionIdleSeconds = 0

	learningCtx := *selCtx
	learningCtx.SessionID = identity.sessionID
	learningCtx.SessionStateKey = sessionStateKey(ctx, identity.memoryKey)
	learningCtx.AgenticSession = r.buildAgenticSessionContextForKey(
		&learningReqCtx,
		learningCtx.CandidateModels,
		identity.sessionID,
		learningCtx.UserID,
		learningCtx.SessionStateKey,
	)
	learningCtx.CacheAffinityCtx = r.buildCacheAffinityContext(&learningReqCtx, learningCtx.CandidateModels)
	return &learningCtx
}

func protectionSelectionConfig(cfg config.RouterLearningProtectionConfig) *selection.SessionAwareConfig {
	result := selection.DefaultSessionAwareConfig()
	tuning := cfg.Tuning
	if tuning.IdleTimeoutSeconds != nil {
		result.IdleTimeoutSeconds = *tuning.IdleTimeoutSeconds
	}
	if tuning.MinTurnsBeforeSwitch != nil {
		result.MinTurnsBeforeSwitch = *tuning.MinTurnsBeforeSwitch
	}
	if tuning.SwitchMargin != nil {
		result.SwitchMargin = *tuning.SwitchMargin
	}
	result.CacheEconomics = tuning.CacheEconomics.EffectiveConfig()
	applyProtectionStabilityWeight(result, learningProtectionStabilityWeight(cfg))
	return result
}

func applyProtectionStabilityWeight(result *selection.SessionAwareConfig, stabilityWeight float64) {
	if result == nil || stabilityWeight == 1 {
		return
	}
	if stabilityWeight < 0 {
		stabilityWeight = 1
	}
	result.PrefixCacheWeight *= stabilityWeight
	result.HandoffPenaltyWeight *= stabilityWeight
	result.SwitchHistoryWeight *= stabilityWeight
	result.ToolLoopStayBias *= stabilityWeight
}

// retentionKeepsCurrentModel reports whether the matched decision's
// retention keeps the current model.
func retentionKeepsCurrentModel(ctx *RequestContext) bool {
	return ctx != nil && ctx.Retention != nil && ctx.Retention.KeepCurrentModel != nil && *ctx.Retention.KeepCurrentModel
}

// heldModelProtectedResult keeps the model the key holds when it is still a
// candidate: under scope session until the idle timeout or a release, and
// under either scope, past both, when the decision's retention keeps the
// current model.
func heldModelProtectedResult(
	cfg config.RouterLearningProtectionConfig,
	baseResult *selection.SelectionResult,
	learningCtx *selection.SelectionContext,
	identity routerLearningIdentity,
	released bool,
	keepCurrent bool,
) (*selection.SelectionResult, bool) {
	sessionScope := identity.scope == config.RouterLearningScopeSession && !released
	if (!sessionScope && !keepCurrent) ||
		baseResult == nil ||
		learningCtx == nil ||
		learningCtx.AgenticSession == nil {
		return nil, false
	}
	session := learningCtx.AgenticSession
	current := strings.TrimSpace(session.PreviousModel)
	if current == "" || !selectionContextContainsModel(learningCtx, current) {
		return nil, false
	}
	if !keepCurrent && sessionScopeIdleExpired(cfg, session) {
		return nil, false
	}
	ref := selection.CurrentSessionCandidate(learningCtx, baseResult, current)
	if ref == nil {
		return nil, false
	}
	scores := baseResult.ScoresFor(learningCtx.CandidateModels)
	score, _ := scores.Get(*ref)
	allScores := scores.Diagnostics()
	trace := sessionScopeProtectionTrace(cfg, baseResult, learningCtx, identity, current, score)
	reasoning := "router_learning protection: session scope protects current model"
	if keepCurrent {
		trace.DecisionReason = protectionReasonKeepCurrentModel
		trace.HardLocked = true
		trace.HardLockReason = protectionReasonKeepCurrentModel
		reasoning = "router_learning protection: decision retention keeps current model"
	}
	return &selection.SelectionResult{
		SelectedModel:     current,
		SelectedCandidate: ref,
		CandidateScores:   scores,
		LoRAName:          ref.LoRAName,
		Score:             score,
		Confidence:        1,
		Method:            baseResult.Method,
		Tier:              selection.TierSupported,
		Reasoning:         reasoning,
		AllScores:         allScores,
		SessionPolicy:     trace,
	}, true
}

func protectionCandidateModels(learningCtx *selection.SelectionContext) []string {
	if learningCtx == nil {
		return nil
	}
	models := make([]string, len(learningCtx.CandidateModels))
	for index, candidate := range learningCtx.CandidateModels {
		models[index] = candidate.Model
	}
	return models
}

func sessionScopeProtectionTrace(
	cfg config.RouterLearningProtectionConfig,
	baseResult *selection.SelectionResult,
	learningCtx *selection.SelectionContext,
	identity routerLearningIdentity,
	current string,
	score float64,
) *selection.SessionPolicyTrace {
	session := learningCtx.AgenticSession
	trace := &selection.SessionPolicyTrace{
		Algorithm:                   string(routerLearningMethodProtection),
		BaseMethod:                  string(baseResult.Method),
		SessionID:                   identity.memoryKey,
		UserID:                      learningCtx.UserID,
		Phase:                       session.Phase,
		CurrentModel:                current,
		BaseSelectedModel:           baseResult.SelectedModel,
		SelectedModel:               current,
		TurnIndex:                   session.TurnIndex,
		MemoryTurnCount:             session.MemoryTurnCount,
		SwitchCount:                 session.MemorySwitchCount,
		LastDecisionName:            session.LastDecisionName,
		MemoryPromptTokens:          session.MemoryPromptTokens,
		MemoryCachedTokens:          session.MemoryCachedTokens,
		MemoryEstimatedCachedTokens: session.MemoryEstimatedCachedTokens,
		MemoryEstimatedCacheSavings: session.MemoryEstimatedCacheSavings,
		LastCacheAccountingSource:   session.MemoryCacheAccountingSource,
		ActiveToolLoop:              session.ActiveToolLoop,
		IdleKnown:                   session.IdleKnown,
		IdleForSeconds:              session.IdleFor.Seconds(),
		IdleExpired:                 false,
		HasNonPortableContext:       session.HasNonPortableContext,
		NonPortableContextReason:    session.NonPortableContextReason,
		DecisionDrift:               selectionDecisionDrift(learningCtx),
		DecisionReason:              "session_scope_protect",
		CacheWarmth:                 session.CacheWarmth,
		CacheWarmthOK:               session.CacheWarmthOK,
		SwitchMargin:                learningSwitchMargin(cfg),
		CandidateModels:             protectionCandidateModels(learningCtx),
		BaseScores:                  cloneSelectionScores(baseResult.AllScores),
		FinalScores:                 cloneSelectionScores(baseResult.AllScores),
		CandidateTraces:             map[string]selection.SessionCandidateTrace{},
	}
	if trace.FinalScores == nil {
		trace.FinalScores = map[string]float64{}
	}
	trace.FinalScores[current] = score
	trace.CandidateTraces[current] = selection.SessionCandidateTrace{
		Current:    true,
		BaseScore:  score,
		FinalScore: score,
	}
	return trace
}

func rescueProtectionTrace(
	cfg config.RouterLearningProtectionConfig,
	baseResult *selection.SelectionResult,
	proposalResult *selection.SelectionResult,
	learningCtx *selection.SelectionContext,
	identity routerLearningIdentity,
	current string,
	proposal string,
) *selection.SessionPolicyTrace {
	session := learningCtx.AgenticSession
	baseMethod := ""
	baseSelected := ""
	var baseScores map[string]float64
	if baseResult != nil {
		baseMethod = string(baseResult.Method)
		baseSelected = selectedModelName(baseResult)
		baseScores = cloneSelectionScores(baseResult.AllScores)
	}
	finalScores := cloneSelectionScores(nil)
	if proposalResult != nil {
		finalScores = cloneSelectionScores(proposalResult.AllScores)
	}
	if finalScores == nil {
		finalScores = map[string]float64{}
	}
	currentScore, _ := scoreFromSelectionResult(proposalResult, current)
	proposalScore, _ := scoreFromSelectionResult(proposalResult, proposal)
	finalScores[current] = currentScore
	finalScores[proposal] = proposalScore
	trace := &selection.SessionPolicyTrace{
		Algorithm:         string(routerLearningMethodProtection),
		BaseMethod:        baseMethod,
		SessionID:         identity.memoryKey,
		UserID:            learningCtx.UserID,
		CurrentModel:      current,
		BaseSelectedModel: baseSelected,
		SelectedModel:     proposal,
		DecisionReason:    "rescue_underpowered_model",
		SwitchMargin:      learningSwitchMargin(cfg),
		CandidateModels:   protectionCandidateModels(learningCtx),
		BaseScores:        baseScores,
		FinalScores:       finalScores,
		CandidateTraces: map[string]selection.SessionCandidateTrace{
			current: {
				Current:    true,
				BaseScore:  currentScore,
				FinalScore: currentScore,
			},
			proposal: {
				BaseScore:          proposalScore,
				FinalScore:         proposalScore,
				NetSwitchAdvantage: proposalScore - currentScore,
			},
		},
	}
	if session == nil {
		return trace
	}
	trace.Phase = session.Phase
	trace.TurnIndex = session.TurnIndex
	trace.MemoryTurnCount = session.MemoryTurnCount
	trace.SwitchCount = session.MemorySwitchCount
	trace.LastDecisionName = session.LastDecisionName
	trace.MemoryPromptTokens = session.MemoryPromptTokens
	trace.MemoryCachedTokens = session.MemoryCachedTokens
	trace.MemoryEstimatedCachedTokens = session.MemoryEstimatedCachedTokens
	trace.MemoryEstimatedCacheSavings = session.MemoryEstimatedCacheSavings
	trace.LastCacheAccountingSource = session.MemoryCacheAccountingSource
	trace.ActiveToolLoop = session.ActiveToolLoop
	trace.IdleKnown = session.IdleKnown
	trace.IdleForSeconds = session.IdleFor.Seconds()
	trace.IdleExpired = sessionScopeIdleExpired(cfg, session)
	trace.HasNonPortableContext = session.HasNonPortableContext
	trace.NonPortableContextReason = session.NonPortableContextReason
	trace.DecisionDrift = selectionDecisionDrift(learningCtx)
	trace.CacheWarmth = session.CacheWarmth
	trace.CacheWarmthOK = session.CacheWarmthOK
	return trace
}

func sessionScopeIdleExpired(cfg config.RouterLearningProtectionConfig, session *selection.AgenticSessionContext) bool {
	if session == nil || !session.IdleKnown {
		return false
	}
	timeoutSeconds := selection.DefaultSessionAwareConfig().IdleTimeoutSeconds
	if cfg.Tuning.IdleTimeoutSeconds != nil {
		timeoutSeconds = *cfg.Tuning.IdleTimeoutSeconds
	}
	if timeoutSeconds <= 0 {
		return false
	}
	return session.IdleFor >= time.Duration(timeoutSeconds)*time.Second
}

func learningSwitchMargin(cfg config.RouterLearningProtectionConfig) float64 {
	if cfg.Tuning.SwitchMargin != nil {
		return *cfg.Tuning.SwitchMargin
	}
	return selection.DefaultSessionAwareConfig().SwitchMargin
}

func learningProtectionStabilityWeight(cfg config.RouterLearningProtectionConfig) float64 {
	if cfg.Tuning.StabilityWeight != nil {
		return *cfg.Tuning.StabilityWeight
	}
	return 1
}

func scoreFromSelectionResult(result *selection.SelectionResult, model string) (float64, bool) {
	if result == nil || strings.TrimSpace(model) == "" {
		return 0, false
	}
	if result.SelectedModel == model {
		return result.Score, true
	}
	if result.CandidateScores != nil {
		refs := make([]config.ModelRef, len(result.CandidateScores))
		for i, row := range result.CandidateScores {
			refs[i] = row.Candidate
		}
		ref := selection.CandidateForModel(refs, model, nil)
		if ref == nil {
			return 0, false
		}
		return result.CandidateScores.Get(*ref)
	}
	// Compatibility with model-level learning results predating typed scores.
	score, ok := result.AllScores[model]
	return score, ok
}
