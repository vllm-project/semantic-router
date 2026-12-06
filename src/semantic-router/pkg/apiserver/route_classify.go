//go:build !windows

package apiserver

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/admission"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/decision"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelruntime/binding"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/services"
)

// writeClassificationError maps a classification service error to an HTTP
// status code: empty/whitespace input or a model input limit is a client error
// (400 INVALID_INPUT);
// an unavailable classifier or unresolved decision under fail_request is a
// service outage (503); anything else is treated as an
// internal error (500 CLASSIFICATION_ERROR).
func (s *ClassificationAPIServer) writeClassificationError(w http.ResponseWriter, err error) {
	if errors.Is(err, services.ErrConfigHashMismatch) {
		s.writeErrorResponse(w, http.StatusPreconditionFailed, "CONFIG_HASH_MISMATCH", err.Error())
		return
	}
	if errors.Is(err, services.ErrConfigHashUnavailable) {
		s.writeErrorResponse(w, http.StatusServiceUnavailable, "CONFIG_HASH_UNAVAILABLE", err.Error())
		return
	}
	if errors.Is(err, services.ErrInvalidClassificationInput) ||
		errors.Is(err, binding.ErrInvalidInput) ||
		errors.Is(err, services.ErrEmptyText) ||
		errors.Is(err, services.ErrInvalidRequestFacts) ||
		errors.Is(err, binding.ErrInputLimit) {
		s.writeErrorResponse(w, http.StatusBadRequest, "INVALID_INPUT", err.Error())
		return
	}
	if errors.Is(err, binding.ErrCapability) {
		s.writeErrorResponse(w, http.StatusBadRequest, "UNSUPPORTED_INPUT", "the selected task and prepared model do not support this input")
		return
	}
	if errors.Is(err, services.ErrUnknownDiagnosticRecipe) {
		s.writeErrorResponse(w, http.StatusBadRequest, "INVALID_RECIPE", err.Error())
		return
	}
	if errors.Is(err, services.ErrUnknownRoutingModel) {
		s.writeErrorResponse(w, http.StatusBadRequest, "INVALID_ROUTING_MODEL", err.Error())
		return
	}
	if errors.Is(err, services.ErrClassifierUnavailable) {
		s.writeErrorResponse(w, http.StatusServiceUnavailable, "CLASSIFIER_UNAVAILABLE", err.Error())
		return
	}
	if errors.Is(err, decision.ErrDecisionUnresolved) {
		s.writeErrorResponse(w, http.StatusServiceUnavailable, "DECISION_UNRESOLVED", err.Error())
		return
	}
	if errors.Is(err, admission.ErrQueueFull) {
		s.writeErrorResponse(w, http.StatusTooManyRequests, "OVERLOADED", err.Error())
		return
	}
	s.writeErrorResponse(w, http.StatusInternalServerError, "CLASSIFICATION_ERROR", err.Error())
}

// handleIntentClassification handles intent classification requests
func (s *ClassificationAPIServer) handleIntentClassification(w http.ResponseWriter, r *http.Request) {
	var req services.IntentRequest
	if err := parseIntentClassificationRequest(r, &req, false); err != nil {
		s.writeJSONRequestError(w, err)
		return
	}
	// Use signal-driven classification (always uses signal-driven architecture)
	response, err := s.classificationSvc.ClassifyIntent(r.Context(), req)
	if err != nil {
		s.writeClassificationError(w, err)
		return
	}

	s.writeJSONResponse(w, http.StatusOK, response)
}

// handleEvalClassification handles evaluation classification requests
// This endpoint is specifically designed for evaluation scenarios where all configured signals
// should be evaluated regardless of whether they are used in decisions
func (s *ClassificationAPIServer) handleEvalClassification(w http.ResponseWriter, r *http.Request) {
	var req services.IntentRequest
	expected := r.Header.Get(headers.VSRBenchExpectedConfigHash)
	if expected != "" && !headers.ValidConfigHash(expected) {
		s.writeErrorResponse(w, http.StatusBadRequest, "INVALID_CONFIG_HASH", "expected config hash must be a lowercase SHA-256 digest")
		return
	}
	if err := parseIntentClassificationRequest(r, &req, true); err != nil {
		s.writeJSONRequestError(w, err)
		return
	}
	req.ExpectedConfigHash = expected

	if r.URL.Query().Get("trace") == "true" {
		if req.Options == nil {
			req.Options = &services.IntentOptions{}
		}
		req.Options.Trace = true
	}
	s.runRoutingPreview(w, r, req)
}

// handlePIIDetection handles PII detection requests
func (s *ClassificationAPIServer) handlePIIDetection(w http.ResponseWriter, r *http.Request) {
	var req services.PIIRequest
	if err := s.parseJSONRequest(r, &req); err != nil {
		s.writeJSONRequestError(w, err)
		return
	}
	response, err := s.classificationSvc.DetectPII(r.Context(), req)
	if err != nil {
		s.writeClassificationError(w, err)
		return
	}

	s.writeJSONResponse(w, http.StatusOK, response)
}

// handleSecurityDetection handles security detection requests
func (s *ClassificationAPIServer) handleSecurityDetection(w http.ResponseWriter, r *http.Request) {
	var req services.SecurityRequest
	if err := s.parseJSONRequest(r, &req); err != nil {
		s.writeJSONRequestError(w, err)
		return
	}
	response, err := s.classificationSvc.CheckSecurity(r.Context(), req)
	if err != nil {
		s.writeClassificationError(w, err)
		return
	}

	s.writeJSONResponse(w, http.StatusOK, response)
}

func (s *ClassificationAPIServer) handleBatchClassification(w http.ResponseWriter, r *http.Request) {
	metrics.RecordBatchClassificationRequest("unified")
	start := time.Now()

	cfg, service, release := s.acquireClassificationRuntime()
	defer release()
	maxBatchSize := 0
	if cfg != nil {
		maxBatchSize = cfg.API.BatchClassification.MaxBatchSize
	}
	req, ok := s.parseBatchClassificationRequest(w, r, maxBatchSize)
	if !ok {
		return
	}

	selected, releaseRecipe, scopeErr := recipeDiagnosticService(service, req.Recipe)
	defer releaseRecipe()
	if scopeErr != nil {
		s.writeClassificationError(w, scopeErr)
		return
	}
	service = selected
	if len(req.Inputs) > 0 {
		s.handleTypedBatchClassification(w, r, service, req)
		return
	}
	metrics.RecordBatchClassificationTexts("unified", len(req.Texts))
	if !s.ensureUnifiedClassifierAvailable(w, service) {
		return
	}

	var unifiedResults *services.UnifiedBatchResponse
	var err error
	if contextual, ok := service.(interface {
		ClassifyBatchUnifiedContext(context.Context, []string, interface{}) (*services.UnifiedBatchResponse, error)
	}); ok {
		unifiedResults, err = contextual.ClassifyBatchUnifiedContext(r.Context(), req.Texts, req.Options)
	} else {
		unifiedResults, err = service.ClassifyBatchUnifiedWithOptions(req.Texts, req.Options)
	}
	if err != nil {
		metrics.RecordBatchClassificationError("unified", "classification_failed")
		s.writeClassificationError(w, err)
		return
	}

	duration := time.Since(start).Seconds()
	metrics.RecordBatchClassificationDuration("unified", len(req.Texts), duration)

	response := s.buildBatchClassificationResponse(unifiedResults, req)
	s.writeJSONResponse(w, http.StatusOK, response)
}

func (s *ClassificationAPIServer) parseBatchClassificationRequest(
	w http.ResponseWriter,
	r *http.Request,
	maxBatchSize int,
) (BatchClassificationRequest, bool) {
	body, err := readJSONRequestBody(r, defaultJSONRequestBodyLimit)
	if err != nil {
		metrics.RecordBatchClassificationError("unified", "read_body_failed")
		s.writeJSONRequestError(w, err)
		return BatchClassificationRequest{}, false
	}

	rawReq, duplicate, unmarshalErr := classificationEnvelopeFields(body)
	if unmarshalErr != nil {
		metrics.RecordBatchClassificationError("unified", "invalid_json")
		s.writeErrorResponse(w, http.StatusBadRequest, "INVALID_INPUT", "Invalid JSON format")
		return BatchClassificationRequest{}, false
	}

	_, hasTexts := rawReq["texts"]
	_, hasInputs := rawReq["inputs"]
	if hasTexts == hasInputs || (hasInputs && duplicate) {
		message := "exactly one of texts or inputs is required"
		if !hasTexts && !hasInputs {
			message = "texts field is required"
		}
		s.writeErrorResponse(w, http.StatusBadRequest, "INVALID_INPUT", message)
		return BatchClassificationRequest{}, false
	}

	var req BatchClassificationRequest
	if parseErr := decodeJSONBody(body, &req); parseErr != nil {
		metrics.RecordBatchClassificationError("unified", "parse_request_failed")
		s.writeErrorResponse(w, http.StatusBadRequest, "INVALID_INPUT", parseErr.Error())
		return BatchClassificationRequest{}, false
	}

	count, field := len(req.Texts), "texts"
	if hasInputs {
		count, field = len(req.Inputs), "inputs"
		if maxBatchSize <= 0 {
			maxBatchSize = defaultTypedClassificationBatchLimit
		}
	}
	if count == 0 {
		s.writeErrorResponse(w, http.StatusBadRequest, "INVALID_INPUT", field+" array cannot be empty")
		return BatchClassificationRequest{}, false
	}

	if hasTexts {
		for i, text := range req.Texts {
			if strings.TrimSpace(text) == "" {
				metrics.RecordBatchClassificationError("unified", "blank_text_element")
				s.writeErrorResponse(w, http.StatusBadRequest, "INVALID_INPUT",
					fmt.Sprintf("texts[%d] cannot be empty", i))
				return BatchClassificationRequest{}, false
			}
		}
	}
	if maxBatchSize > 0 && count > maxBatchSize {
		metrics.RecordBatchClassificationError("unified", "batch_too_large")
		s.writeErrorResponse(w, http.StatusBadRequest, "INVALID_INPUT",
			fmt.Sprintf("%s array exceeds max_batch_size %d", field, maxBatchSize))
		return BatchClassificationRequest{}, false
	}

	if validateErr := validateTaskType(req.TaskType); validateErr != nil {
		metrics.RecordBatchClassificationError("unified", "invalid_task_type")
		s.writeErrorResponse(w, http.StatusBadRequest, "INVALID_TASK_TYPE", validateErr.Error())
		return BatchClassificationRequest{}, false
	}

	return req, true
}

func (s *ClassificationAPIServer) ensureUnifiedClassifierAvailable(w http.ResponseWriter, service classificationService) bool {
	if !service.HasUnifiedClassifier() {
		metrics.RecordBatchClassificationError("unified", "classifier_unavailable")
		s.writeErrorResponse(w, http.StatusServiceUnavailable, "UNIFIED_CLASSIFIER_UNAVAILABLE",
			"Batch classification requires unified classifier. Please ensure models are available in ./models/ directory.")
		return false
	}

	return true
}

func (s *ClassificationAPIServer) buildBatchClassificationResponse(unifiedResults *services.UnifiedBatchResponse, req BatchClassificationRequest) BatchClassificationResponse {
	return BatchClassificationResponse{
		Recipe:           diagnosticRecipeName(req.Recipe),
		Results:          s.extractRequestedResults(unifiedResults, req.TaskType, req.Options),
		TotalCount:       len(req.Texts),
		ProcessingTimeMs: unifiedResults.ProcessingTimeMs,
		Statistics:       s.calculateUnifiedStatistics(unifiedResults),
	}
}

// calculateUnifiedStatistics calculates statistics from unified batch results
func (s *ClassificationAPIServer) calculateUnifiedStatistics(unifiedResults *services.UnifiedBatchResponse) CategoryClassificationStatistics {
	// For now, calculate statistics based on intent results
	// This maintains compatibility with existing API expectations

	categoryDistribution := make(map[string]int)
	totalConfidence := 0.0
	lowConfidenceCount := 0
	lowConfidenceThreshold := 0.7

	successful := 0
	for index, intentResult := range unifiedResults.IntentResults {
		if index < len(unifiedResults.ItemErrors) && unifiedResults.ItemErrors[index] != nil {
			continue
		}
		successful++
		categoryDistribution[intentResult.Category]++
		confidence := float64(intentResult.Confidence)
		totalConfidence += confidence

		if confidence < lowConfidenceThreshold {
			lowConfidenceCount++
		}
	}

	avgConfidence := 0.0
	if successful > 0 {
		avgConfidence = totalConfidence / float64(successful)
	}

	return CategoryClassificationStatistics{
		CategoryDistribution: categoryDistribution,
		AvgConfidence:        avgConfidence,
		LowConfidenceCount:   lowConfidenceCount,
	}
}

// extractRequestedResults converts unified results to batch format based on task type
func (s *ClassificationAPIServer) extractRequestedResults(unifiedResults *services.UnifiedBatchResponse, taskType string, options *ClassificationOptions) []BatchClassificationResult {
	var results []BatchClassificationResult
	switch taskType {
	case "pii":
		results = piiBatchResults(unifiedResults)
	case "security":
		results = securityBatchResults(unifiedResults)
	case "all":
		results = allBatchResults(unifiedResults, options)
	default:
		results = intentBatchResults(unifiedResults, options)
	}
	for index, err := range unifiedResults.ItemErrors {
		if err != nil && index < len(results) {
			results[index] = BatchClassificationResult{Error: services.ClassificationErrorForItem(err)}
		}
	}
	return results
}

// allBatchResults keeps the intent projection and attaches the PII and security
// outcome computed for the same text index. An object is omitted when the
// unified response has no entry at that index.
func allBatchResults(unifiedResults *services.UnifiedBatchResponse, options *ClassificationOptions) []BatchClassificationResult {
	results := intentBatchResults(unifiedResults, options)
	for i := range results {
		if i < len(unifiedResults.PIIResults) {
			results[i].PII = newBatchPIIResult(unifiedResults.PIIResults[i])
		}
		if i < len(unifiedResults.SecurityResults) {
			results[i].Security = newBatchSecurityResult(unifiedResults.SecurityResults[i])
		}
	}
	return results
}

// batchConfidence returns nil unless scores are explicitly available, matching
// the null encoding in classification's unified_result_json.go.
func batchConfidence(scoresAvailable *bool, confidence float32) *float32 {
	if scoresAvailable == nil || !*scoresAvailable {
		return nil
	}
	return &confidence
}

func newBatchPIIResult(r classification.PIIResult) *BatchPIIResult {
	return &BatchPIIResult{
		HasPII:          r.HasPII,
		PIITypes:        r.PIITypes,
		Confidence:      batchConfidence(r.ScoresAvailable, r.Confidence),
		ScoresAvailable: r.ScoresAvailable,
	}
}

func newBatchSecurityResult(r classification.SecurityResult) *BatchSecurityResult {
	return &BatchSecurityResult{
		IsJailbreak:     r.IsJailbreak,
		ThreatType:      r.ThreatType,
		Confidence:      batchConfidence(r.ScoresAvailable, r.Confidence),
		ScoresAvailable: r.ScoresAvailable,
	}
}

func piiBatchResults(unifiedResults *services.UnifiedBatchResponse) []BatchClassificationResult {
	results := make([]BatchClassificationResult, len(unifiedResults.PIIResults))
	processingTimeMs := perResultProcessingTime(unifiedResults.ProcessingTimeMs, len(results))

	for i, piiResult := range unifiedResults.PIIResults {
		results[i] = BatchClassificationResult{
			Category:         piiBatchCategory(piiResult.HasPII, piiResult.PIITypes),
			Confidence:       float64(piiResult.Confidence),
			ProcessingTimeMs: processingTimeMs,
		}
	}

	return results
}

func securityBatchResults(unifiedResults *services.UnifiedBatchResponse) []BatchClassificationResult {
	results := make([]BatchClassificationResult, len(unifiedResults.SecurityResults))
	processingTimeMs := perResultProcessingTime(unifiedResults.ProcessingTimeMs, len(results))

	for i, securityResult := range unifiedResults.SecurityResults {
		results[i] = BatchClassificationResult{
			Category:         securityBatchCategory(securityResult.IsJailbreak, securityResult.ThreatType),
			Confidence:       float64(securityResult.Confidence),
			ProcessingTimeMs: processingTimeMs,
		}
	}

	return results
}

func intentBatchResults(unifiedResults *services.UnifiedBatchResponse, options *ClassificationOptions) []BatchClassificationResult {
	results := make([]BatchClassificationResult, len(unifiedResults.IntentResults))
	processingTimeMs := perResultProcessingTime(unifiedResults.ProcessingTimeMs, len(results))

	for i, intentResult := range unifiedResults.IntentResults {
		result := BatchClassificationResult{
			Category:         intentResult.Category,
			Confidence:       float64(intentResult.Confidence),
			ProcessingTimeMs: processingTimeMs,
		}

		if options != nil && options.ReturnProbabilities && len(intentResult.Probabilities) > 0 {
			result.Probabilities = map[string]float64{
				intentResult.Category: float64(intentResult.Confidence),
			}
		}

		results[i] = result
	}

	return results
}

func piiBatchCategory(hasPII bool, piiTypes []string) string {
	if !hasPII {
		return "no_pii"
	}
	if len(piiTypes) > 0 {
		return piiTypes[0]
	}
	return "pii_detected"
}

func securityBatchCategory(isJailbreak bool, threatType string) string {
	if isJailbreak {
		return threatType
	}
	return "safe"
}

func perResultProcessingTime(totalProcessingTimeMs int64, resultCount int) int64 {
	if resultCount == 0 {
		return 0
	}
	return totalProcessingTimeMs / int64(resultCount)
}

// validateTaskType validates the task_type parameter for batch classification
// Returns an error if the task_type is invalid, nil if valid or empty
func validateTaskType(taskType string) error {
	// Empty task_type defaults to "intent", so it's valid
	if taskType == "" {
		return nil
	}

	validTaskTypes := []string{"intent", "pii", "security", "all"}
	for _, valid := range validTaskTypes {
		if taskType == valid {
			return nil
		}
	}

	return fmt.Errorf("invalid task_type '%s'. Supported values: %v", taskType, validTaskTypes)
}

// handleFactCheckClassification handles fact-check classification requests
func (s *ClassificationAPIServer) handleFactCheckClassification(w http.ResponseWriter, r *http.Request) {
	var req services.FactCheckRequest
	if err := s.parseJSONRequest(r, &req); err != nil {
		s.writeJSONRequestError(w, err)
		return
	}
	response, err := s.classificationSvc.ClassifyFactCheck(r.Context(), req)
	if err != nil {
		s.writeClassificationError(w, err)
		return
	}

	s.writeJSONResponse(w, http.StatusOK, response)
}

// handleUserFeedbackClassification handles user feedback classification requests
func (s *ClassificationAPIServer) handleUserFeedbackClassification(w http.ResponseWriter, r *http.Request) {
	var req services.UserFeedbackRequest
	if err := s.parseJSONRequest(r, &req); err != nil {
		s.writeJSONRequestError(w, err)
		return
	}
	response, err := s.classificationSvc.ClassifyUserFeedback(r.Context(), req)
	if err != nil {
		s.writeClassificationError(w, err)
		return
	}

	s.writeJSONResponse(w, http.StatusOK, response)
}
