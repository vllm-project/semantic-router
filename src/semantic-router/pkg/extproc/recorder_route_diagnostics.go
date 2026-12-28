package extproc

import (
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/decision"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/turnselection"
)

const (
	replaySessionActionNone              = "none"
	replaySessionActionEstablishBaseline = "establish_baseline"
	replaySessionActionStay              = "stay"
	replaySessionActionSwitch            = "switch"
	replaySessionActionHardLock          = "hard_lock"
	replaySessionActionRestoreAnchor     = "restore_anchor"
	replaySessionReasonAnchorCoolingDown = "anchor_cooling_down"
)

func buildReplayRouteDiagnostics(
	ctx *RequestContext,
	originalModel string,
	selectedModel string,
	decisionName string,
	decisionTier int,
	decisionPriority int,
) *routerreplay.RouteDiagnostics {
	finalModel := replaySelectedModel(selectedModel)
	diagnostics := &routerreplay.RouteDiagnostics{
		Decision:                       decisionName,
		DecisionTier:                   decisionTier,
		DecisionPriority:               decisionPriority,
		SelectionMethod:                ctx.VSRSelectionMethod,
		SelectionReasoning:             ctx.VSRSelectionReasoning,
		SelectionTrace:                 ctx.VSRSelectionTrace.Clone(),
		FusionQuorum:                   ctx.VSRFusionQuorum,
		Looper:                         ctx.VSRLooperDiagnostics,
		OriginalModel:                  originalModel,
		ProposalModel:                  firstNonEmpty(ctx.admissionProposalModel, finalModel),
		SelectedModel:                  finalModel,
		SessionAction:                  replaySessionActionNone,
		MemoryBackend:                  ctx.MemoryBackend,
		MemoryStatus:                   ctx.MemoryStatus,
		MemoryReason:                   ctx.MemoryReason,
		MemoryFallbackReason:           ctx.MemoryFallbackReason,
		MemoryFailOpen:                 ctx.MemoryFailOpen,
		MemoryResultCount:              ctx.MemoryResultCount,
		ContextCompressionApplied:      ctx.ContextCompressionApplied,
		ContextCompressionBefore:       ctx.ContextCompressionBefore,
		ContextCompressionAfter:        ctx.ContextCompressionAfter,
		ContextCompressionMessages:     ctx.ContextCompressionMessages,
		ContextCompressionFormat:       ctx.ContextCompressionFormat,
		ContextCompressionOmitted:      ctx.ContextCompressionOmitted,
		ContextCompressionSkipReason:   ctx.ContextCompressionSkipReason,
		ContextCompressionStrategy:     ctx.ContextCompressionStrategy,
		ContextCompressionBudgetMode:   ctx.ContextCompressionBudgetMode,
		ContextCompressionTokenSource:  ctx.ContextCompressionTokenSource,
		ContextCompressionTrigger:      ctx.ContextCompressionTrigger,
		ContextCompressionRevision:     ctx.ContextCompressionRevision,
		ContextCompressionRecoveryKeys: len(ctx.ContextCompressionRecoveryKeys),
		ContextCompressionQuality:      ctx.ContextCompressionQuality,
		ContextCompressionFallback:     ctx.ContextCompressionFallback,
		ContextCompressionCostSaved:    ctx.ContextCompressionCostSaved,
		TurnSelection:                  replayTurnSelectionDiagnostics(ctx.TurnSelectionDiagnostics),
		RoutingInputSkippedMessages:    ctx.RoutingInput.SkippedMessages,
		RoutingInputStrippedBlocks:     ctx.RoutingInput.StrippedBlocks,
		RequestDemandSnapshots:         cloneRequestDemandSnapshots(ctx.RequestDemandSnapshots),
		FinalAdmission:                 ctx.finalAdmission.Clone(),
		SignalErrors:                   cloneReplayStringMap(ctx.VSRSignalErrors),
		SignalDeployments:              cloneReplayStringMap(ctx.VSRSignalDeployments),
		SignalErrorDeployments:         cloneReplayStringMap(ctx.VSRSignalErrorDeployments),
		AppliedUnknownPolicies:         ctx.VSRDecisionDiagnostics.AppliedUnknownPolicies,
		DecisionRanking:                replayDecisionRanking(ctx.VSRDecisionDiagnostics.Ranking),
		Retention:                      ctx.RetentionOutcome.Clone(),
		PassedOver:                     replayPassOvers(ctx),
		HostedToolExecutor:             replayHostedToolExecution(ctx),
	}
	if ctx.preparedDispatchReceipt != nil {
		receipt := *ctx.preparedDispatchReceipt
		diagnostics.PreparedDispatch = &receipt
	}
	if ctx.VSRSelectedDecision != nil {
		diagnostics.Annotations = ctx.VSRSelectedDecision.Annotations
	}

	if policy, ok := protectionLearningPolicyForContext(ctx); ok {
		diagnostics.SessionPolicyApplied = policy.Mode == config.DecisionAdaptationModeApply &&
			policy.Details.ProtectionTrace() != nil
		diagnostics.SessionPhase = policy.SessionPhase()
		diagnostics.PreviousModel = policy.CurrentModel()
		diagnostics.ProposalModel = firstNonEmpty(policy.BaseSelectedModel(), diagnostics.ProposalModel)
		diagnostics.DecisionReason = policy.DecisionReason()
		// The dispatch result is authoritative. Observe-mode traces describe a
		// counterfactual selection and must not turn a real switch into a hold.
		hardLocked := diagnostics.SessionPolicyApplied && policy.HardLocked() &&
			diagnostics.SelectedModel == diagnostics.PreviousModel
		if hardLocked {
			diagnostics.HardLockReason = policy.HardLockReason()
		}
		if policy.Details.ProtectionTrace() != nil {
			diagnostics.SessionAction = replaySessionAction(diagnostics, hardLocked)
		}
		if policy.Mode == config.DecisionAdaptationModeObserve {
			diagnostics.DecisionReason = "observe_only"
		}
		diagnostics.SessionReason = replaySessionReason(diagnostics, policy)
		applyReplayFailoverAnchor(ctx, diagnostics)
		return diagnostics
	}

	return diagnostics
}

// applyReplayFailoverAnchor names a failover's anchor in the session action:
// a new instruction given its anchor back and routed there is restore_anchor,
// and one kept off its anchor while the anchor's vendor cools down stays
// where the fallback served it, for anchor_cooling_down.
func applyReplayFailoverAnchor(ctx *RequestContext, diagnostics *routerreplay.RouteDiagnostics) {
	switch {
	case ctx.anchorRestored != nil && diagnostics.SelectedModel == ctx.anchorRestored.model:
		diagnostics.SessionAction, diagnostics.SessionReason = replaySessionActionRestoreAnchor, ctx.anchorRestored.reason
	case ctx.anchorCoolingDown != nil && diagnostics.SessionAction == replaySessionActionStay:
		diagnostics.SessionReason = replaySessionReasonAnchorCoolingDown
	}
}

func buildReplayLearningDiagnostics(ctx *RequestContext) *routerreplay.LearningDiagnostics {
	policies := learningPoliciesForReplay(ctx)
	if policies.Empty() && (ctx == nil || ctx.VSRLearningProtectionPreflight == nil) {
		return nil
	}
	diagnostics := &routerreplay.LearningDiagnostics{}
	if ctx != nil && ctx.VSRLearningProtectionPreflight != nil {
		diagnostics.ProtectionPreflight = ctx.VSRLearningProtectionPreflight
	}
	if policy, ok := policies.Policy(routerLearningMethodAdaptation); ok {
		diagnostics.Adaptation = policy.toReplayAdaptation()
	}
	if policy, ok := policies.Policy(routerLearningMethodProtection); ok {
		diagnostics.Protection = policy.toReplayProtection()
	}
	return diagnostics
}

func learningPoliciesForReplay(ctx *RequestContext) routerLearningPolicies {
	if ctx == nil {
		return routerLearningPolicies{}
	}
	if !ctx.VSRLearningPolicies.Empty() {
		return ctx.VSRLearningPolicies
	}
	if ctx.VSRLearningPolicy == nil || ctx.VSRLearningPolicy.Empty() {
		return routerLearningPolicies{}
	}
	method := ctx.VSRLearningPolicy.Method
	if method == "" {
		method = routerLearningMethodProtection
	}
	policies := routerLearningPolicies{}
	policy := *ctx.VSRLearningPolicy
	policy.Method = method
	policies.Set(policy)
	return policies
}

func replaySessionAction(diagnostics *routerreplay.RouteDiagnostics, hardLocked bool) string {
	if hardLocked {
		return replaySessionActionHardLock
	}
	if diagnostics.PreviousModel == "" {
		return replaySessionActionEstablishBaseline
	}
	if diagnostics.SelectedModel == diagnostics.PreviousModel {
		return replaySessionActionStay
	}
	return replaySessionActionSwitch
}

func replaySessionReason(diagnostics *routerreplay.RouteDiagnostics, policy routerLearningPolicy) string {
	if policyReason := strings.TrimSpace(policy.Reason); policyReason != "" {
		return policyReason
	}
	if diagnostics.SessionAction == replaySessionActionHardLock && diagnostics.HardLockReason != "" {
		return diagnostics.HardLockReason
	}
	if diagnostics.DecisionReason != "" {
		return diagnostics.DecisionReason
	}
	return diagnostics.SessionAction
}

func firstNonEmpty(values ...string) string {
	for _, value := range values {
		if strings.TrimSpace(value) != "" {
			return strings.TrimSpace(value)
		}
	}
	return ""
}

func sessionPolicyMapForReplay(ctx *RequestContext) map[string]interface{} {
	var mapped map[string]interface{}
	if policy, ok := protectionLearningPolicyForContext(ctx); ok {
		mapped = cloneReplayInterfaceMap(policy.ToMap())
	}
	for name, entry := range map[string]map[string]interface{}{
		"utility": sessionPolicyTraceForReplay(ctx), "failover": sessionFailoverForReplay(ctx),
	} {
		if entry == nil {
			continue
		}
		if mapped == nil {
			mapped = map[string]interface{}{}
		}
		mapped[name] = entry
	}
	return mapped
}

// replayDecisionRanking carries the ranking the engine recorded into the
// replay record, so a replayed request explains which key selected its
// decision the same way the eval API does.
func replayDecisionRanking(trace *decision.RankingTrace) *routerreplay.DecisionRanking {
	if trace == nil {
		return nil
	}
	return &routerreplay.DecisionRanking{
		Strategy:   trace.Strategy,
		Tiered:     trace.Tiered,
		Tier:       trace.Tier,
		Comparable: trace.Comparable,
		Fallback:   trace.Fallback,
		ScoreKind:  trace.ScoreKind,
		DecidedBy:  trace.DecidedBy,
		Winner:     trace.Winner,
		Candidates: trace.Candidates,
		RunnerUp:   trace.RunnerUp,
		Reason:     trace.Reason,
	}
}

func replayTurnSelectionDiagnostics(diag *turnselection.Diagnostics) *routerreplay.TurnSelectionDiagnostics {
	if diag == nil {
		return nil
	}
	out := &routerreplay.TurnSelectionDiagnostics{
		Strategy:               string(diag.Strategy),
		Outcome:                string(diag.Outcome),
		Reason:                 diag.Reason,
		BudgetStatus:           string(diag.BudgetStatus),
		ScoringSource:          string(diag.ScoringSource),
		FallbackReason:         diag.FallbackReason,
		TokenCounterSource:     diag.TokenCounterSource,
		RecoveryStatus:         string(diag.RecoveryStatus),
		ExaminedMessages:       diag.ExaminedMessages,
		ExaminedTurns:          diag.ExaminedTurns,
		ProtectedMessages:      diag.ProtectedMessages,
		ProtectedTurns:         diag.ProtectedTurns,
		EligibleTurns:          diag.EligibleTurns,
		ScoredTurns:            diag.ScoredTurns,
		CandidatesTruncated:    diag.CandidatesTruncated,
		ContinuityBoostedTurns: diag.ContinuityBoostedTurns,
		MinRecentRequested:     diag.MinRecentRequested,
		MinRecentRetained:      diag.MinRecentRetained,
		RetainedMessages:       diag.RetainedMessages,
		RetainedTurns:          diag.RetainedTurns,
		RemovedMessages:        diag.RemovedMessages,
		RemovedTurns:           diag.RemovedTurns,
		EffectiveInputBudget:   diag.EffectiveInputBudget,
		ReservedOutputTokens:   diag.ReservedOutputTokens,
		FixedOverheadTokens:    diag.FixedOverheadTokens,
		AvailableHistoryBudget: diag.AvailableHistoryBudget,
		RetainedHistoryTokens:  diag.RetainedHistoryTokens,
		RemovedHistoryTokens:   diag.RemovedHistoryTokens,
		DecisionsTruncated:     diag.DecisionsTruncated,
	}
	if len(diag.Decisions) > 0 {
		limit := min(len(diag.Decisions), turnselection.MaxReceiptTurns)
		if len(diag.Decisions) > limit {
			out.DecisionsTruncated = true
		}
		out.Decisions = make([]routerreplay.TurnSelectionDecision, limit)
		for i := 0; i < limit; i++ {
			entry := diag.Decisions[i]
			out.Decisions[i] = routerreplay.TurnSelectionDecision{
				TurnID:         entry.TurnID,
				FirstMessageID: entry.FirstMessageID,
				MessageCount:   entry.MessageCount,
				Tokens:         entry.Tokens,
				Outcome:        entry.Outcome,
				Reason:         entry.Reason,
			}
		}
	}
	return out
}
