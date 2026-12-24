package looper

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

var _ StreamingLooper = (*ReMoMLooper)(nil)

// ReMoMExecutionEvidence preserves completed intermediate work when preparing
// the final native stream fails.
type ReMoMExecutionEvidence struct {
	ModelsUsed []string
	Iterations int
	Usage      TokenUsage
}

// ReMoMPartialExecutionError keeps paid intermediate execution evidence while
// preserving the original cancellation, deadline, or provider error.
type ReMoMPartialExecutionError struct {
	cause    error
	evidence ReMoMExecutionEvidence
}

func (e *ReMoMPartialExecutionError) Error() string {
	if e == nil || e.cause == nil {
		return "remom execution failed"
	}
	return e.cause.Error()
}

func (e *ReMoMPartialExecutionError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.cause
}

// Evidence returns a defensive copy of the intermediate execution evidence.
func (e *ReMoMPartialExecutionError) Evidence() ReMoMExecutionEvidence {
	if e == nil {
		return ReMoMExecutionEvidence{}
	}
	evidence := e.evidence
	evidence.ModelsUsed = append([]string(nil), evidence.ModelsUsed...)
	return evidence
}

// ReMoMEvidenceFromError extracts intermediate accounting from a failed ReMoM
// execution without exposing its concrete error implementation.
func ReMoMEvidenceFromError(err error) (ReMoMExecutionEvidence, bool) {
	var partial *ReMoMPartialExecutionError
	if !errors.As(err, &partial) {
		return ReMoMExecutionEvidence{}, false
	}
	return partial.Evidence(), true
}

func newReMoMPartialExecutionError(cause error, result *remomScheduleResult) error {
	if cause == nil || result == nil || result.totalIterations == 0 {
		return cause
	}
	return &ReMoMPartialExecutionError{
		cause: cause,
		evidence: ReMoMExecutionEvidence{
			ModelsUsed: remomModelsUsed(result.modelsUsed),
			Iterations: result.totalIterations,
			Usage:      result.usage,
		},
	}
}

// PrepareStreamingSynthesis buffers every candidate round and returns the
// final synthesis request for native streaming dispatch through Envoy.
func (l *ReMoMLooper) PrepareStreamingSynthesis(
	ctx context.Context,
	req *Request,
) (*StreamingSynthesisPlan, error) {
	if req == nil || req.OriginalRequest == nil {
		return nil, fmt.Errorf("remom streaming synthesis requires a valid request and original params")
	}

	cfg := getDefaultReMoMConfig()
	if req.Algorithm != nil && req.Algorithm.ReMoM != nil {
		cfg = req.Algorithm.ReMoM
	}
	if len(req.ModelRefs) == 0 {
		return nil, fmt.Errorf("no models configured")
	}
	if len(cfg.BreadthSchedule) == 0 {
		return nil, fmt.Errorf("breadth_schedule cannot be empty")
	}
	if err := config.ValidateReMoMAlgorithmConfig(cfg); err != nil {
		return nil, fmt.Errorf("invalid remom configuration: %w", err)
	}

	originalContent := extractOriginalContent(req.OriginalRequest)
	originalWithOutputContract := requestTextWithOutputContract(
		originalContent,
		req.OriginalRequest,
		req.OutputContract,
	)
	startedAt := time.Now()
	tracker, scheduleCtx, span := newAttemptTracker(ctx, config.DecisionAlgorithmReMoM)
	defer span.End()
	result, err := l.runReMoMSchedule(
		scheduleCtx,
		req,
		cfg,
		append([]int(nil), cfg.BreadthSchedule...),
		originalWithOutputContract,
		false,
	)
	if err != nil {
		return nil, newReMoMPartialExecutionError(err, result)
	}
	if len(result.allRoundResponses) != len(cfg.BreadthSchedule) {
		// on_error: skip deliberately ends the schedule after a failed later
		// round and serves the best prior answer. Preserve that established
		// success contract instead of turning streaming eligibility into a 502
		// or dispatching a new synthesis call the buffered path would not make.
		fallback, fallbackErr := l.formatReMoMScheduleResult(req, cfg, result)
		if fallbackErr != nil {
			return nil, newReMoMPartialExecutionError(fallbackErr, result)
		}
		fallback.LatencyMs = time.Since(startedAt).Milliseconds()
		fallback.ExecutionTrace = tracker.snapshot()
		return &StreamingSynthesisPlan{BufferedResponse: fallback}, nil
	}

	finalMessages, err := l.prepareReMoMRoundMessages(
		cfg,
		originalWithOutputContract,
		len(cfg.BreadthSchedule),
		result.allRoundResponses,
		result.currentMessages,
	)
	if err != nil {
		return nil, newReMoMPartialExecutionError(err, result)
	}

	defaultCalls := l.distributeCallsToModels(cfg, 1, req.ModelRefs)
	finalCalls := remomFinalRoundModelCalls(cfg, defaultCalls, req.ModelRefs)
	if len(finalCalls) != 1 {
		return nil, newReMoMPartialExecutionError(
			fmt.Errorf("remom final synthesis resolved %d model calls, want 1", len(finalCalls)),
			result,
		)
	}
	finalCall := finalCalls[0]
	targetModel := strings.TrimSpace(finalCall.Model)
	if finalCall.LoRAName != "" {
		targetModel = strings.TrimSpace(finalCall.LoRAName)
	}
	if targetModel == "" {
		return nil, newReMoMPartialExecutionError(
			fmt.Errorf("remom final synthesis resolved an empty target model"), result,
		)
	}

	finalReq := prepareReMoMModelRequest(finalMessages, cfg)
	finalReq.Model = targetModel
	var trace any
	if cfg.IncludeIntermediateResponses {
		trace = append([]RoundResponse(nil), result.allRoundResponses...)
	}

	return &StreamingSynthesisPlan{
		SynthesisParams:   finalReq,
		TargetModel:       targetModel,
		IntermediateUsage: result.usage,
		Trace:             trace,
		ModelsUsed:        remomModelsUsed(result.modelsUsed),
		Iterations:        result.totalIterations,
	}, nil
}

func remomModelsUsed(models map[string]bool) []string {
	result := make([]string, 0, len(models))
	for model := range models {
		if model != "" {
			result = append(result, model)
		}
	}
	sort.Strings(result)
	return result
}
