package extproc

import (
	"strings"
	"time"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"
	// Registers the vllm_router adapter named by runtime_metrics.type.
	_ "github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics/vllmrouter"
)

func runtimeMetricsOptions(cfg config.RuntimeMetricsConfig) runtimemetrics.Options {
	return runtimemetrics.Options{
		Type:                 cfg.Type,
		Endpoint:             cfg.Endpoint,
		TokenEnv:             cfg.BearerTokenEnv,
		AdditionalEndpoints:  cfg.AdditionalEndpoints,
		PrometheusEndpoints:  cfg.PrometheusEndpoints,
		WorkerPrometheusURLs: cfg.WorkerPrometheusURLs,
		SchedulingEndpoints:  cfg.SchedulingEndpoints,
		RouterPolicy:         cfg.RouterPolicy,
		ScrapeLoads:          cfg.ScrapeLoads,
		ScrapePrometheus:     cfg.ScrapePrometheus,
		ScrapeWorkerMetrics:  cfg.ScrapeWorkerMetrics,
		FeedbackEnabled:      cfg.FeedbackEnabled,
		Timeout:              time.Duration(cfg.TimeoutMillis) * time.Millisecond,
		Refresh:              time.Duration(cfg.RefreshMillis) * time.Millisecond,
	}
}

func (r *OpenAIRouter) runtimeMetricsSource(cfg config.RuntimeMetricsConfig) runtimemetrics.Source {
	return r.runtimeMetrics.Source(runtimeMetricsOptions(cfg))
}

func (r *OpenAIRouter) runtimeMetricsFeedback(cfg config.RuntimeMetricsConfig) *runtimemetrics.FeedbackObserver {
	return r.runtimeMetrics.Feedback(runtimeMetricsOptions(cfg))
}

func (r *OpenAIRouter) runtimeMetricsEstimator() *runtimemetrics.Estimator {
	return r.runtimeMetrics.Estimator()
}

func runtimeMetricsDispatchMapper(cfg config.RuntimeMetricsConfig) *runtimemetrics.DispatchMapper {
	dispatchCfg := runtimemetrics.DefaultDispatchConfig()
	dispatchCfg.ModelIDs = cfg.ModelIDs
	if strings.TrimSpace(cfg.RouterPolicy) != "" {
		dispatchCfg.RouterPolicy = runtimemetrics.ParseRouterPolicy(cfg.RouterPolicy)
	}
	if strings.TrimSpace(cfg.SessionAffinityHeader) != "" {
		dispatchCfg.SessionAffinityHeader = strings.TrimSpace(cfg.SessionAffinityHeader)
	}
	if strings.TrimSpace(cfg.PrefixHashHeader) != "" {
		dispatchCfg.PrefixHashHeader = strings.TrimSpace(cfg.PrefixHashHeader)
	}
	if cfg.EmitAffinityHeaders != nil {
		dispatchCfg.EmitAffinityHeaders = *cfg.EmitAffinityHeaders
	}
	return runtimemetrics.NewDispatchMapper(dispatchCfg)
}

func (r *OpenAIRouter) appendRuntimeDispatchHeaders(
	state *routeHeaderState,
	dispatch *providerDispatch,
	ctx *RequestContext,
) {
	if state == nil || dispatch == nil || ctx == nil || ctx.dispatchSelection == nil {
		return
	}
	plan := ctx.dispatchSelection.RuntimeDispatchPlan
	if plan == nil {
		return
	}
	if plan.LogicalModel != "" && plan.LogicalModel != dispatch.logicalModel {
		if cfg := activeRuntimeMetricsConfig(ctx); cfg != nil {
			mapper := runtimeMetricsDispatchMapper(*cfg)
			rebuilt, err := mapper.Plan(runtimemetrics.DispatchInput{
				LogicalModel:   dispatch.logicalModel,
				PreviousModel:  ctx.PreviousModel,
				DecisionName:   dispatch.decisionName,
				SessionID:      ctx.SessionID,
				UserID:         ctx.AuthenticatedPrincipal,
				TurnIndex:      ctx.TurnIndex,
				Switched:       ctx.PreviousModel != "" && ctx.PreviousModel != dispatch.logicalModel,
				Manifest:       ctx.dispatchSelection.RuntimeManifest,
			})
			if err == nil {
				plan = &rebuilt
				ctx.dispatchSelection.RuntimeDispatchPlan = plan
			}
		}
	}
	for headerName, value := range plan.Headers {
		if strings.TrimSpace(headerName) == "" || strings.TrimSpace(value) == "" {
			continue
		}
		state.setHeaders = append(state.setHeaders, overwriteRequestHeader(strings.ToLower(strings.TrimSpace(headerName)), value))
	}
}

func activeRuntimeMetricsConfig(ctx *RequestContext) *config.RuntimeMetricsConfig {
	if ctx == nil || ctx.VSRSelectedDecision == nil || ctx.VSRSelectedDecision.Algorithm == nil {
		return nil
	}
	mf := ctx.VSRSelectedDecision.Algorithm.MultiFactor
	if mf == nil {
		return nil
	}
	return mf.RuntimeMetrics
}

func (r *OpenAIRouter) observeRuntimeMetricsFeedback(
	ctx *RequestContext,
	completionLatency time.Duration,
	usage responseUsageMetrics,
) {
	if r == nil || ctx == nil || ctx.RequestModel == "" {
		return
	}
	cfg := activeRuntimeMetricsConfig(ctx)
	if cfg == nil {
		return
	}
	if cfg.FeedbackEnabled != nil && !*cfg.FeedbackEnabled {
		return
	}
	obs := r.runtimeMetricsFeedback(*cfg)
	if obs == nil {
		return
	}
	logicalModel := firstNonEmpty(strings.TrimSpace(ctx.VSRSelectedModel), strings.TrimSpace(ctx.RequestModel))
	servedModel := logicalModel
	if mapped := strings.TrimSpace(cfg.ModelIDs[logicalModel]); mapped != "" {
		servedModel = mapped
	} else if ctx.dispatchSelection != nil && ctx.dispatchSelection.RuntimeDispatchPlan != nil &&
		ctx.dispatchSelection.RuntimeDispatchPlan.LogicalModel == logicalModel &&
		strings.TrimSpace(ctx.dispatchSelection.RuntimeDispatchPlan.ServedModelID) != "" {
		servedModel = strings.TrimSpace(ctx.dispatchSelection.RuntimeDispatchPlan.ServedModelID)
	}

	var ttftSec, tpotSec, e2eSec *float64
	if ctx.TTFTRecorded && ctx.TTFTSeconds > 0 {
		v := ctx.TTFTSeconds
		ttftSec = &v
	}
	if completionLatency > 0 {
		v := completionLatency.Seconds()
		e2eSec = &v
		if usage.completionTokens > 0 {
			tpot := completionLatency.Seconds() / float64(usage.completionTokens)
			tpotSec = &tpot
		}
	}

	var estTTFT, estComp, estSwitch *float64
	var evidenceAt *time.Time
	if ctx.dispatchSelection != nil && len(ctx.dispatchSelection.RuntimeExecutionEstimates) > 0 {
		if est, ok := ctx.dispatchSelection.RuntimeExecutionEstimates[logicalModel]; ok {
			estTTFT = est.ExpectedTTFTMs
			estComp = est.ExpectedCompletionMs
			evidenceAt = est.Provenance.ObservedAt
			if est.SwitchingCost != nil && est.SwitchingCost.IsSwitch {
				cost := est.SwitchingCost.ExpectedTotalSwitchCostMs
				estSwitch = &cost
			}
		}
	}

	statusCode := ctx.UpstreamStatusCode
	if statusCode == 0 {
		statusCode = 200
	}
	obs.Record(runtimemetrics.FeedbackEvent{
		RequestID:                  ctx.RequestID,
		SessionID:                  ctx.SessionID,
		DecisionName:               ctx.VSRSelectedDecisionName,
		LogicalModel:               logicalModel,
		ServedModel:                servedModel,
		PreviousModel:              ctx.PreviousModel,
		Switched:                   ctx.PreviousModel != "" && ctx.PreviousModel != logicalModel,
		Streaming:                  ctx.IsStreamingResponse,
		PromptTokens:               usage.promptTokens,
		CachedPromptTokens:         usage.cachedPromptTokens,
		CachedPromptTokensReported: usage.cachedPromptTokensReported,
		CompletionTokens:           usage.completionTokens,
		TTFTSeconds:                ttftSec,
		TPOTSeconds:                tpotSec,
		E2ESeconds:                 e2eSec,
		PredictedTTFTMs:            estTTFT,
		PredictedCompletionMs:      estComp,
		PredictedSwitchCostMs:      estSwitch,
		StatusCode:                 statusCode,
		Succeeded:                  statusCode >= 200 && statusCode < 400,
		FallbackTriggered:          ctx.FallbackRecord != nil && len(ctx.FallbackRecord.Attempts) > 1,
		EvidenceObservedAt:         evidenceAt,
		CompletedAt:                time.Now(),
	})
}

func (r *OpenAIRouter) observeRuntimeMetricsStatusFailure(ctx *RequestContext, statusCode int) {
	if r == nil || ctx == nil || statusCode < 400 {
		return
	}
	cfg := activeRuntimeMetricsConfig(ctx)
	if cfg == nil {
		return
	}
	if cfg.FeedbackEnabled != nil && !*cfg.FeedbackEnabled {
		return
	}
	obs := r.runtimeMetricsFeedback(*cfg)
	if obs == nil {
		return
	}
	logicalModel := firstNonEmpty(strings.TrimSpace(ctx.VSRSelectedModel), strings.TrimSpace(ctx.RequestModel))
	if logicalModel == "" {
		return
	}
	servedModel := logicalModel
	if mapped := strings.TrimSpace(cfg.ModelIDs[logicalModel]); mapped != "" {
		servedModel = mapped
	}
	obs.Record(runtimemetrics.FeedbackEvent{
		RequestID:     ctx.RequestID,
		SessionID:     ctx.SessionID,
		DecisionName:  ctx.VSRSelectedDecisionName,
		LogicalModel:  logicalModel,
		ServedModel:   servedModel,
		PreviousModel: ctx.PreviousModel,
		Switched:      ctx.PreviousModel != "" && ctx.PreviousModel != logicalModel,
		Streaming:     ctx.IsStreamingResponse,
		StatusCode:    statusCode,
		Succeeded:     false,
		Timeout:       statusCode == 504 || statusCode == 408,
		CompletedAt:   time.Now(),
	})
}

var _ = (*core.HeaderValueOption)(nil)
