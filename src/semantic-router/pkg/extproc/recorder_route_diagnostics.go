package extproc

import (
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/decision"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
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
		"utility":           sessionPolicyTraceForReplay(ctx),
		"failover":          sessionFailoverForReplay(ctx),
		"runtime_execution": runtimeExecutionForReplay(ctx),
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

func runtimeExecutionForReplay(ctx *RequestContext) map[string]interface{} {
	if ctx == nil || ctx.dispatchSelection == nil {
		return nil
	}
	sel := ctx.dispatchSelection
	if len(sel.RuntimeExecutionEstimates) == 0 && sel.RuntimeManifest == nil && sel.RuntimeDispatchPlan == nil {
		return nil
	}
	out := map[string]interface{}{}
	if sel.RuntimeManifest != nil {
		out["manifest"] = map[string]interface{}{
			"adapter_type":                sel.RuntimeManifest.AdapterType,
			"router_policy":               sel.RuntimeManifest.RouterPolicy,
			"multi_instance_router":       sel.RuntimeManifest.MultiInstanceRouter,
			"router_instances_configured": sel.RuntimeManifest.RouterInstancesConfigured,
			"router_instances_healthy":    sel.RuntimeManifest.RouterInstancesHealthy,
			"worker_scrape_enabled":       sel.RuntimeManifest.WorkerScrapeEnabled,
			"get_loads_enabled":           sel.RuntimeManifest.GetLoadsEnabled,
			"router_prometheus_enabled":   sel.RuntimeManifest.RouterPrometheusEnabled,
			"scheduling_enabled":          sel.RuntimeManifest.SchedulingEnabled,
			"feedback_loop_enabled":       sel.RuntimeManifest.FeedbackLoopEnabled,
		}
	}
	if sel.RuntimeDispatchPlan != nil {
		out["dispatch_plan"] = map[string]interface{}{
			"logical_model":            sel.RuntimeDispatchPlan.LogicalModel,
			"served_model_id":          sel.RuntimeDispatchPlan.ServedModelID,
			"model_id_mapped":          sel.RuntimeDispatchPlan.ModelIDMapped,
			"router_policy":            string(sel.RuntimeDispatchPlan.RouterPolicy),
			"affinity_strength":        string(sel.RuntimeDispatchPlan.AffinityStrength),
			"affinity_key":             sel.RuntimeDispatchPlan.AffinityKey,
			"prefix_hash":              sel.RuntimeDispatchPlan.PrefixHash,
			"disaggregated_pool":       sel.RuntimeDispatchPlan.DisaggregatedPool,
			"disaggregated_complete":   sel.RuntimeDispatchPlan.DisaggregatedComplete,
			"healthy_regular_replicas": sel.RuntimeDispatchPlan.HealthyRegularReplicas,
			"open_circuit_workers":     sel.RuntimeDispatchPlan.OpenCircuitWorkers,
			"continuity_preserved":     sel.RuntimeDispatchPlan.ContinuityPreserved,
			"worker_pinning_attempted": sel.RuntimeDispatchPlan.WorkerPinningAttempted,
		}
	}
	if len(sel.RuntimeExecutionEstimates) > 0 {
		estimates := make(map[string]interface{}, len(sel.RuntimeExecutionEstimates))
		for model, est := range sel.RuntimeExecutionEstimates {
			entry := map[string]interface{}{
				"logical_model":         est.LogicalModel,
				"served_model":          est.ServedModel,
				"state":                 string(est.State),
				"provenance_source":     string(est.Provenance.Source),
				"queue_saturation_risk": est.QueueSaturationRisk,
				"kv_saturation_risk":    est.KVSaturationRisk,
				"circuit_break_risk":    est.CircuitBreakRisk,
				"slo_violation_risk":    est.SLOViolationRisk,
				"composite_risk_score":  est.CompositeRiskScore,
				"uncertainty":           est.Uncertainty,
				"confidence":            est.Confidence,
				"calibration_applied":   est.CalibrationApplied,
			}
			if est.ExpectedTTFTMs != nil {
				entry["expected_ttft_ms"] = *est.ExpectedTTFTMs
			}
			if est.ExpectedTPOTMs != nil {
				entry["expected_tpot_ms"] = *est.ExpectedTPOTMs
			}
			if est.ExpectedCompletionMs != nil {
				entry["expected_completion_ms"] = *est.ExpectedCompletionMs
			}
			if est.EffectivePrefixReuseRatio != nil {
				entry["effective_prefix_reuse_ratio"] = *est.EffectivePrefixReuseRatio
			}
			if est.SwitchingCost != nil {
				entry["switching_cost"] = map[string]interface{}{
					"from_model":                    est.SwitchingCost.FromModel,
					"to_model":                      est.SwitchingCost.ToModel,
					"is_switch":                     est.SwitchingCost.IsSwitch,
					"estimated_lost_cached_tokens":  est.SwitchingCost.EstimatedLostCachedTokens,
					"cold_prefill_latency_ms":       est.SwitchingCost.ColdPrefillLatencyMs,
					"queue_contention_penalty_ms":   est.SwitchingCost.QueueContentionPenaltyMs,
					"warm_state_loss_score":         est.SwitchingCost.WarmStateLossScore,
					"context_transfer_overhead_ms":  est.SwitchingCost.ContextTransferOverheadMs,
					"expected_total_switch_cost_ms": est.SwitchingCost.ExpectedTotalSwitchCostMs,
					"normalized_switch_penalty":     est.SwitchingCost.NormalizedSwitchPenalty,
					"cache_loss_already_priced":     est.SwitchingCost.CacheLossAlreadyPriced,
					"non_cache_execution_penalty":   est.SwitchingCost.NonCacheExecutionPenalty,
				}
			}
			estimates[model] = entry
		}
		out["candidate_estimates"] = estimates
	}
	return out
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
