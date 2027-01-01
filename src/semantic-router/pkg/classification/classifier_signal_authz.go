package classification

import (
	"fmt"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// SignalEvaluationInput is the complete, typed input to request-time signal
// evaluation. Keeping optional values named avoids positional interface{}
// arguments and makes new signal context additive without changing call order.
type SignalEvaluationInput struct {
	// ToolResultTexts contains request-scoped textual tool results for the
	// pii, systemone and keyword rules that read input.tool_results, separate
	// from content-free RequestFacts.
	ToolResultTexts          []string
	ToolResultScanIncomplete bool
	Text                     string
	ContextText              string
	CurrentUserText          string
	PriorUserMessages        []string
	NonUserMessages          []string
	HasPriorAssistantReply   bool
	Headers                  map[string]string
	ForceEvaluateAll         bool
	ImageURL                 string
	Audio                    string
	UncompressedText         string
	SkipCompressionSignals   map[string]bool
	ConversationFacts        ConversationFacts
	RequestFacts             RequestFacts
	// Choice, when set, is what the signals are for; the questions it does not
	// depend on are left out.
	Choice *DecisionChoice
	// rules, when set, are the only rules evaluated, by "type:name".
	rules map[string]bool
}

// EvaluateAllSignalsWithHeaders evaluates the selected recipe's signals,
// including authz role bindings. Authz errors are returned to the caller so a
// missing identity cannot silently bypass policy. The roles are known before
// a model is asked, so a request without an identity asks nothing, and a
// projection reads them like any other signal.
func (c *Classifier) EvaluateAllSignalsWithHeaders(input SignalEvaluationInput) (*SignalResults, error) {
	results := newSignalResults()
	if err := c.appendAuthzFromHeaders(results, input.Headers, input.ForceEvaluateAll); err != nil {
		return nil, err
	}
	c.evaluateBaseSignals(results, input, nil, false)
	return c.applyProjections(c.applySignalGroups(results)), nil
}

// EvaluateToolTurnSignals evaluates signals alone, on what input gives them,
// without authz, partitions or projections: a tool turn that holds its
// decision reads the profile's ToolResultGuards and the decision's
// ResponseGuardSignals.
func (c *Classifier) EvaluateToolTurnSignals(input SignalEvaluationInput, signals map[string]bool) *SignalResults {
	input.rules = signals
	return c.evaluateBaseSignals(newSignalResults(), input, nil, false)
}

// CheckAuthzFromHeaders evaluates the profile's authz role bindings alone.
// A request that reuses an earlier decision instead of evaluating its
// signals still fails when its identity does.
func (c *Classifier) CheckAuthzFromHeaders(headers map[string]string) error {
	return c.appendAuthzFromHeaders(&SignalResults{Metrics: &SignalMetricsCollection{}}, headers, false)
}

func (c *Classifier) appendAuthzFromHeaders(results *SignalResults, headers map[string]string, forceEvaluateAll bool) error {
	usedSignals := c.getUsedSignals()
	if forceEvaluateAll {
		usedSignals = c.getAllSignalTypes()
	}
	if !isSignalTypeUsed(usedSignals, config.SignalTypeAuthz) {
		logging.Debugf("[Signal Computation] Authz signal not used in any decision, skipping evaluation")
		return nil
	}
	if c.authzClassifier == nil {
		return nil
	}

	start := time.Now()
	userID := headers[c.authzUserIDHeader]
	userGroups := ParseUserGroups(headers[c.authzUserGroupsHeader])

	authzResult, err := c.authzClassifier.Classify(userID, userGroups)
	authzResult, err = applyAuthzFailOpenOnClassifyError(c.authzFailOpen, userID, authzResult, err)
	elapsed := time.Since(start)
	latencySeconds := elapsed.Seconds()

	results.Metrics.Authz.ExecutionTimeMs = float64(elapsed.Microseconds()) / 1000.0
	results.Metrics.Authz.Confidence = 1.0

	if err != nil {
		logging.Errorf("[Authz Signal] classification failed: %v", err)
		c.recordSignalExtraction(config.SignalTypeAuthz, "error", latencySeconds)
		return fmt.Errorf("authz signal evaluation failed: %w", err)
	}

	for _, ruleName := range authzResult.MatchedRules {
		c.recordSignalExtraction(config.SignalTypeAuthz, ruleName, latencySeconds)
		c.recordSignalMatch(config.SignalTypeAuthz, ruleName)
	}
	results.MatchedAuthzRules = authzResult.MatchedRules
	logging.Debugf("[Signal Computation] Authz signal evaluation completed in %v", elapsed)
	return nil
}
