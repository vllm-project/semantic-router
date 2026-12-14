package looper

import (
	"context"
	"fmt"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

var _ StreamingLooper = (*WorkflowsLooper)(nil)

// PrepareStreamingSynthesis runs the planner and worker steps (buffered) and
// constructs the final synthesis request without calling the final model, so
// Envoy can stream it. ResolveFinalStageOwnership keeps tool use, tool resume
// turns, on_error: skip and algorithm budgets buffered; only the final
// producer is resolved here.
func (l *WorkflowsLooper) PrepareStreamingSynthesis(
	ctx context.Context,
	req *Request,
) (*StreamingSynthesisPlan, error) {
	if req == nil || req.OriginalRequest == nil {
		return nil, fmt.Errorf("workflows streaming synthesis requires a valid request and original params")
	}
	cfg := resolveWorkflowsExecutionConfig(req)
	if len(req.ModelRefs) == 0 {
		return nil, fmt.Errorf("workflows requires decision modelRefs")
	}
	if err := l.validateWorkflowControlModels(cfg); err != nil {
		return nil, err
	}

	workerModels := modelRefsToNames(req.ModelRefs)
	original := extractOriginalContent(req.OriginalRequest)
	var err error
	cfg, err = l.resolveDynamicWorkflowPlanner(req, cfg, original, workerModels)
	if err != nil {
		return nil, err
	}
	logging.ComponentEvent("looper", "workflows_streaming_synthesis_prepare_started", map[string]interface{}{
		"decision":     req.DecisionName,
		"mode":         cfg.Mode,
		"planner":      cfg.PlannerModel,
		"workers":      len(workerModels),
		"max_steps":    cfg.MaxSteps,
		"max_parallel": cfg.MaxParallel,
	})

	plan, plannerResp, err := l.buildWorkflowPlan(ctx, req, cfg, original, workerModels)
	if err != nil {
		return nil, err
	}
	stepResults, interrupt, err := l.executeWorkflowSteps(ctx, req, cfg, plan, plannerResp, workerModels)
	if err != nil {
		return nil, err
	}
	if interrupt != nil {
		return nil, fmt.Errorf("workflows streaming synthesis cannot pause a step for tool calls")
	}

	ownership := resolveWorkflowPlanFinalStage(req, cfg, plan, stepResults)
	if ownership.Eligibility != StreamingEligible {
		return nil, fmt.Errorf("workflows final stage cannot stream: %s", ownership.BufferingReason)
	}
	finalReq := workflowModelRequest(workflowFinalRequest(req, plan, original, stepResults), cfg, true)
	finalReq.Model = ownership.TargetModel
	if err := validateLooperStageContext(req, finalReq, ownership.TargetModel); err != nil {
		return nil, err
	}

	// The summary counts the final call; the dispatcher adds it back with the
	// target model once Envoy owns that call.
	summary := summarizeWorkflowExecution(cfg, plannerResp, stepResults, &ModelResponse{})
	streamingPlan := &StreamingSynthesisPlan{
		SynthesisParams:   finalReq,
		TargetModel:       ownership.TargetModel,
		IntermediateUsage: summary.usage,
		ModelsUsed:        summary.modelsUsed,
		Iterations:        summary.iterations - 1,
	}
	// Unlike the buffered extension, failed models never force the trace:
	// a step failure fails this run, and on_error: skip stays buffered.
	if cfg.IncludeIntermediateResponses {
		streamingPlan.Trace = buildWorkflowTrace(cfg, workerModels, plan, stepResults, summary.failed)
	}
	return streamingPlan, nil
}
