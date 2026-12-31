/*
Copyright 2025 vLLM Semantic Router.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package decision

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
)

// DecisionEngine evaluates routing decisions based on rule combinations
type DecisionEngine struct {
	decisions    []config.Decision
	strategy     config.RoutingStrategy
	routingScope config.RecipeName
	// observe, set only on EvaluateRule's copy, sees each leaf before it is
	// read.
	observe func(config.RuleNode)
}

// WithRoutingScope namespaces observability state for recipe-local decision
// names. It does not alter matching or the public DecisionResult.
func (e *DecisionEngine) WithRoutingScope(recipeName config.RecipeName) *DecisionEngine {
	if e != nil {
		e.routingScope = recipeName
	}
	return e
}

// NewDecisionEngine creates a new decision engine
func NewDecisionEngine(decisions []config.Decision, strategy config.RoutingStrategy) *DecisionEngine {
	if strategy == "" {
		strategy = config.RoutingStrategyPriority
	}
	return &DecisionEngine{decisions: decisions, strategy: strategy}
}

// SignalMatches contains all matched signals for decision evaluation
type SignalMatches struct {
	KeywordRules []string
	// The matched references of the systemone and application signals: a
	// rule's name when the rule matches, "<rule>:<label>" for each of its
	// options that does.
	DomainRules        []string
	FactCheckRules     []string
	UserFeedbackRules  []string
	LanguageRules      []string // Language codes: "en", "es", "zh", "fr", etc.
	ContextRules       []string // Context rule names matched (e.g. "low_token_count")
	ComplexityRules    []string
	ModalityRules      []string
	AuthzRules         []string // Authz rule names matched for user-level routing (e.g. "premium_tier")
	JailbreakRules     []string
	SafetyRules        []string
	PIIRules           []string
	HallucinationRules []string
	RefusalRules       []string
	TurnRelationRules  []string
	ConversationRules  []string // Conversation-shape signal names matched
	MetadataRules      []string // untrusted request metadata rule names matched
	InputModalityRules []string // structural input-modality presence rule names matched
	AgentRules         []string // agent rule names matched: the request's agent role, harness and type
	SystemOneRules     []string
	ProjectionRules    []string // Derived routing outputs from routing.projections.mappings

	SignalConfidences  map[string]float64 // "signalType:ruleName" → real score (0.0-1.0), e.g. {"domain:math": 0.88}. Defaults to 1.0 if missing
	SignalValues       map[string]float64 // raw numeric values exposed by signal evaluators
	SignalErrors       map[string]string  // signal evaluation errors keyed by "type:name"
	SignalErrorMatches map[string]bool
	// Pending are the types of the signals that are still to be evaluated. A
	// condition on one reads as one whose signal failed.
	Pending map[string]bool
}

type evaluationState uint8

const (
	evaluationFalse evaluationState = iota
	evaluationTrue
	evaluationUnknown
)

func (s evaluationState) String() string {
	switch s {
	case evaluationTrue:
		return "true"
	case evaluationUnknown:
		return "unknown"
	default:
		return "false"
	}
}

type nodeEvaluation struct {
	state        evaluationState
	confidence   float64
	scored       bool
	matchedRules []string
	onError      bool
	// unknown marks a False that a failed signal produced and no
	// condition's on_error resolved: it is not a known negative.
	unknown bool
	// kind is the score kind behind confidence, and evidence counts the
	// matched evidence leaves that produced it. Policy leaves report no
	// kind and no evidence, so they gate eligibility without ranking.
	kind     config.ScoreKind
	evidence int
}

type EvaluationDiagnostics struct {
	AppliedUnknownPolicies map[string]string `json:"applied_unknown_policies,omitempty"`
	// Ranking explains how the winner was ordered against the rest.
	Ranking *RankingTrace `json:"ranking,omitempty"`
}

type decisionEvaluations struct {
	result      *DecisionResult
	traces      []DecisionTrace
	diagnostics EvaluationDiagnostics
	failure     error
}

func (o *decisionEvaluations) failRequest(err error) {
	if o.failure == nil {
		o.failure = err
	}
	o.result = nil
}

type resolvedDecisionEvaluation struct {
	evaluation    nodeEvaluation
	trace         *TraceNode
	originalState evaluationState
	policy        config.UnknownPolicy
}

// DecisionResult represents the result of decision evaluation
type DecisionResult struct {
	Decision        *config.Decision
	Confidence      float64
	MatchedRules    []string
	MatchedKeywords []string // The actual keywords that matched (not rule names)

	// ConfidenceScored reports whether every value that contributed to
	// Confidence came from a reported signal score. Signals that never
	// report a confidence (keyword, language, pii, ...), predicate gates,
	// and NOT guards all contribute the structural constant 1.0 instead;
	// that constant is not comparable with calibrated or similarity-based
	// scores, so selection only ranks by confidence within pools where
	// every competitor is scored.
	ConfidenceScored bool
	// CatchAll marks a decision with no conditions (omitted rules or an
	// empty AND). Catch-alls rank after signal-backed decisions wherever
	// confidence-based selection applies, regardless of scoring.
	CatchAll bool
	// ScoreKind names the quantity behind Confidence. Selection compares
	// confidence only among decisions that reported the same kind.
	ScoreKind config.ScoreKind
}

// EvaluateDecisionsWithSignals evaluates all decisions against the matched
// signals and returns the best match based on strategy.
func (e *DecisionEngine) EvaluateDecisionsWithSignals(signals *SignalMatches) (*DecisionResult, error) {
	start := time.Now()
	defer func() {
		metrics.RecordDecisionEvaluation(time.Since(start).Seconds())
	}()
	evaluations := e.evaluateDecisions(signals, false)
	return evaluations.result, evaluations.failure
}

func (e *DecisionEngine) EvaluateDecisionsWithDiagnostics(
	signals *SignalMatches,
) (*DecisionResult, EvaluationDiagnostics, error) {
	start := time.Now()
	defer func() {
		metrics.RecordDecisionEvaluation(time.Since(start).Seconds())
	}()
	evaluations := e.evaluateDecisions(signals, false)
	return evaluations.result, evaluations.diagnostics, evaluations.failure
}

func (e *DecisionEngine) evaluateDecisions(
	signals *SignalMatches,
	withTrace bool,
) decisionEvaluations {
	output := decisionEvaluations{
		diagnostics: EvaluationDiagnostics{AppliedUnknownPolicies: make(map[string]string)},
	}
	if len(e.decisions) == 0 {
		output.failRequest(fmt.Errorf("no decisions configured"))
		return output
	}

	var results []DecisionResult

	for i := range e.decisions {
		decision := &e.decisions[i]
		resolved, err := e.evaluateConfiguredDecision(decision, signals, withTrace)
		if resolved.policy != "" {
			output.diagnostics.AppliedUnknownPolicies[decision.Name] = string(resolved.policy)
			if !withTrace {
				metrics.RecordDecisionUnknown(config.RoutingDecisionKey(e.routingScope, decision.Name), string(resolved.policy))
			}
		}
		if withTrace {
			output.traces = append(output.traces, newDecisionTrace(
				decision,
				resolved.evaluation,
				resolved.originalState,
				string(resolved.policy),
				resolved.trace,
			))
		}
		if err != nil {
			output.failRequest(err)
			continue
		}
		if resolved.evaluation.state == evaluationTrue {
			// A decision ranks by confidence only when its evidence is one
			// reported score of one declared kind. An error policy that
			// manufactured the match disqualifies it, and so does a tree that
			// reports a different kind depending on which branch of an OR
			// matched. A catch-all carries no evidence and ranks last anyway.
			catchAll := isCatchAllRules(decision.Rules)
			scored := resolved.evaluation.scored && !resolved.evaluation.onError
			if !catchAll && len(config.DeclaredScoreKinds(&decision.Rules)) != 1 {
				scored = false
			}
			results = append(results, DecisionResult{
				Decision:         decision,
				Confidence:       resolved.evaluation.confidence,
				MatchedRules:     resolved.evaluation.matchedRules,
				ConfidenceScored: scored,
				CatchAll:         catchAll,
				ScoreKind:        resolved.evaluation.kind,
			})
		}
	}

	if output.failure != nil {
		return output
	}
	if !withTrace {
		for i := range results {
			metrics.RecordDecisionMatch(config.RoutingDecisionKey(e.routingScope, results[i].Decision.Name), results[i].Confidence, results[i].ConfidenceScored && !results[i].CatchAll)
		}
	}
	if len(results) == 0 {
		logging.Infof("No decision matched")
		return output
	}

	output.result, output.diagnostics.Ranking = e.selectBestDecision(results)
	return output
}

func (e *DecisionEngine) evaluateConfiguredDecision(
	decision *config.Decision,
	signals *SignalMatches,
	withTrace bool,
) (resolvedDecisionEvaluation, error) {
	policy := config.UnknownPolicy(strings.TrimSpace(string(decision.Rules.OnUnknown)))
	resolved := resolvedDecisionEvaluation{}
	if withTrace {
		resolved.evaluation, resolved.trace = e.evalDecisionWithTrace(decision, signals, policy)
	} else {
		resolved.evaluation = e.evaluateDecisionWithSignals(decision, signals, policy)
	}
	resolved.originalState = resolved.evaluation.state
	if resolved.evaluation.state != evaluationUnknown {
		return resolved, nil
	}
	resolved.policy = policy
	var err error
	resolved.evaluation, err = applyUnknownPolicy(decision, resolved.evaluation, policy)
	return resolved, err
}

func (e *DecisionEngine) evaluateDecisionWithSignals(
	decision *config.Decision,
	signals *SignalMatches,
	policy config.UnknownPolicy,
) nodeEvaluation {
	if decision.Rules.IsEmpty() {
		return nodeEvaluation{state: evaluationTrue}
	}
	evaluation, _ := e.evalNode(decision.Rules, signals, policy, false)
	return evaluation
}

// isCatchAllRules reports whether a decision claims no conditions at all:
// omitted rules or the empty-AND authoring form.
func isCatchAllRules(rules config.RuleCombination) bool {
	return rules.IsCatchAll()
}

// evalNode recursively evaluates a RuleNode (boolean expression tree) against signal matches.
// Leaf nodes check whether a specific named signal is present.
// Composite nodes apply AND / OR / NOT logic over their children.
func (e *DecisionEngine) evalNode(
	node config.RuleNode,
	signals *SignalMatches,
	policy config.UnknownPolicy,
	withTrace bool,
) (nodeEvaluation, *TraceNode) {
	if node.IsLeaf() {
		evaluation := e.evalLeaf(node, signals, policy)
		if !withTrace {
			return evaluation, nil
		}
		return evaluation, &TraceNode{
			NodeType:         "leaf",
			SignalType:       node.Type,
			SignalName:       node.Name,
			Label:            node.Label,
			State:            evaluation.state.String(),
			Matched:          evaluation.state == evaluationTrue,
			Confidence:       evaluation.confidence,
			ConfidenceScored: evaluation.scored,
			SignalError:      signalError(signals, strings.ToLower(strings.TrimSpace(node.Type)), node.Name),
		}
	}

	// config.NormalizeRuleOperator guarantees a validated tree only carries
	// AND, OR, or NOT here; the default branch is unreachable for loaded
	// config and only covers trees built programmatically.
	switch strings.ToUpper(node.Operator) {
	case config.RuleOperatorAnd:
		return e.evalAND(node.Conditions, signals, policy, withTrace)
	case config.RuleOperatorNot:
		return e.evalNOT(node.Conditions, signals, policy, withTrace)
	default: // config.RuleOperatorOr
		return e.evalOR(node.Conditions, signals, policy, withTrace)
	}
}

func newTraceNode(nodeType string, withTrace bool) *TraceNode {
	if !withTrace {
		return nil
	}
	return &TraceNode{NodeType: nodeType}
}

func (t *TraceNode) addChild(child *TraceNode) {
	if t != nil {
		t.Children = append(t.Children, child)
	}
}

func (t *TraceNode) finish(evaluation nodeEvaluation) {
	if t == nil {
		return
	}
	t.Matched = evaluation.state == evaluationTrue
	t.State = evaluation.state.String()
	t.Confidence = evaluation.confidence
	t.ConfidenceScored = evaluation.scored
}

// evalLeaf evaluates a single signal condition (leaf node).
func (e *DecisionEngine) evalLeaf(
	node config.RuleNode,
	signals *SignalMatches,
	policy config.UnknownPolicy,
) nodeEvaluation {
	if e.observe != nil {
		e.observe(node)
	}
	normalizedType := strings.ToLower(strings.TrimSpace(node.Type))
	rules, supported := resolveSignalRules(normalizedType, signals)
	if !supported {
		return nodeEvaluation{state: evaluationFalse}
	}
	matched := slices.Contains(rules, node.Name)
	if node.Label != "" {
		matched = slices.Contains(rules, node.Name+":"+node.Label)
	}
	if node.Predicate != nil {
		// A model's rule that matched without a value matched by policy (it
		// was unscanned or fails closed): the predicate has nothing to read,
		// so the condition resolves as it does without one.
		_, available := signalPredicateValue(signals, normalizedType, node.Name, node.Label)
		modelRule := normalizedType == config.SignalTypeSystemOne || config.IsApplicationSignalType(normalizedType)
		if available || !matched || !modelRule {
			return evaluatePredicateLeaf(node, normalizedType, signals, policy)
		}
	}
	unresolved := signalFailed(signals, normalizedType, node.Name) &&
		(!matched || signalErrorMatch(signals, normalizedType, node.Name))
	if unresolved && policy != "" {
		return nodeEvaluation{state: evaluationUnknown}
	}
	if unresolved && normalizedType == config.SignalTypeSystemOne && strings.EqualFold(node.OnError, "match") {
		return nodeEvaluation{state: evaluationTrue, confidence: 1, matchedRules: []string{formatMatchedRule(node)}, onError: true}
	}
	if !matched {
		return nodeEvaluation{state: evaluationFalse, onError: unresolved, unknown: unresolved && node.OnError == ""}
	}
	confidence, reported := signalConfidence(signals.SignalConfidences, normalizedType, node.Name)
	if node.Label != "" {
		confidence, reported = signalPredicateValue(signals, normalizedType, node.Name, node.Label)
	}
	kind := config.SignalScoreKind(normalizedType)
	evidence := 0
	if kind != config.ScoreKindNone {
		evidence = 1
	}
	return nodeEvaluation{
		state:        evaluationTrue,
		confidence:   confidence,
		scored:       evidence == 1 && reported,
		matchedRules: []string{formatMatchedRule(node)},
		onError:      unresolved,
		kind:         kind,
		evidence:     evidence,
	}
}

func evaluatePredicateLeaf(
	node config.RuleNode,
	normalizedType string,
	signals *SignalMatches,
	policy config.UnknownPolicy,
) nodeEvaluation {
	value, available := signalPredicateValue(signals, normalizedType, node.Name, node.Label)
	if available {
		if numericPredicateMatches(value, node.Predicate) {
			return nodeEvaluation{state: evaluationTrue, confidence: 1, matchedRules: []string{formatMatchedRule(node)}}
		}
		return nodeEvaluation{state: evaluationFalse}
	}
	if !signalFailed(signals, normalizedType, node.Name) {
		return nodeEvaluation{state: evaluationFalse}
	}
	if policy != "" {
		return nodeEvaluation{state: evaluationUnknown}
	}
	if strings.EqualFold(strings.TrimSpace(node.OnError), "match") {
		return nodeEvaluation{state: evaluationTrue, confidence: 1, matchedRules: []string{formatMatchedRule(node)}, onError: true}
	}
	return nodeEvaluation{state: evaluationFalse, onError: true, unknown: strings.TrimSpace(node.OnError) == ""}
}

func signalFailed(signals *SignalMatches, signalType, name string) bool {
	if signals != nil && signals.Pending[signalType] {
		return true
	}
	if signals == nil || signals.SignalErrors == nil {
		return false
	}
	_, failed := signals.SignalErrors[fmt.Sprintf("%s:%s", signalType, name)]
	return failed
}

func signalError(signals *SignalMatches, signalType, name string) string {
	if signals == nil || signals.SignalErrors == nil {
		return ""
	}
	return signals.SignalErrors[fmt.Sprintf("%s:%s", signalType, name)]
}

func signalErrorMatch(signals *SignalMatches, signalType, name string) bool {
	if signals == nil || signals.SignalErrorMatches == nil {
		return false
	}
	return signals.SignalErrorMatches[fmt.Sprintf("%s:%s", signalType, name)]
}

func formatMatchedRule(node config.RuleNode) string {
	rule := fmt.Sprintf("%s:%s", node.Type, node.Name)
	if node.Label != "" {
		rule += ":" + node.Label
	}
	return rule
}

// MatchedDomainName is the domain rule name of the first domain condition in
// matchedRules. formatMatchedRule writes a condition as "type:name" or
// "type:name:label" with the type as configured, and a domain rule name has
// no ':'.
func MatchedDomainName(matchedRules []string) string {
	for _, rule := range matchedRules {
		signalType, rest, _ := strings.Cut(rule, ":")
		if strings.EqualFold(strings.TrimSpace(signalType), config.SignalTypeDomain) {
			name, _, _ := strings.Cut(rest, ":")
			return name
		}
	}
	return ""
}

func signalPredicateValue(
	signals *SignalMatches,
	signalType string,
	name string,
	label string,
) (float64, bool) {
	key := fmt.Sprintf("%s:%s", signalType, name)
	if label != "" {
		key += ":" + label
	}
	if signals.SignalValues != nil {
		if value, ok := signals.SignalValues[key]; ok {
			return value, true
		}
	}
	if signals.SignalConfidences != nil {
		value, ok := signals.SignalConfidences[key]
		return value, ok
	}
	return 0, false
}

func numericPredicateMatches(value float64, predicate *config.NumericPredicate) bool {
	if predicate == nil {
		return true
	}
	if math.IsNaN(value) || math.IsInf(value, 0) {
		return false
	}
	if predicate.GT != nil && value <= *predicate.GT {
		return false
	}
	if predicate.GTE != nil && value < *predicate.GTE {
		return false
	}
	if predicate.LT != nil && value >= *predicate.LT {
		return false
	}
	if predicate.LTE != nil && value > *predicate.LTE {
		return false
	}
	return true
}

func resolveSignalRules(
	signalType string,
	signals *SignalMatches,
) ([]string, bool) {
	if rules, ok := resolvePrimarySignalRules(signalType, signals); ok {
		return rules, true
	}
	return resolvePolicySignalRules(signalType, signals)
}

func resolvePrimarySignalRules(
	signalType string,
	signals *SignalMatches,
) ([]string, bool) {
	switch signalType {
	case config.SignalTypeKeyword:
		return signals.KeywordRules, true
	case config.SignalTypeDomain:
		return signals.DomainRules, true
	case config.SignalTypeFactCheck:
		return signals.FactCheckRules, true
	case config.SignalTypeUserFeedback:
		return signals.UserFeedbackRules, true
	case config.SignalTypeTurnRelation:
		return signals.TurnRelationRules, true
	case config.SignalTypeSystemOne:
		return signals.SystemOneRules, true
	case config.SignalTypeLanguage:
		return signals.LanguageRules, true
	case config.SignalTypeContext:
		return signals.ContextRules, true
	case config.SignalTypeComplexity:
		return signals.ComplexityRules, true
	default:
		return nil, false
	}
}

func resolvePolicySignalRules(
	signalType string,
	signals *SignalMatches,
) ([]string, bool) {
	switch signalType {
	case config.SignalTypeModality:
		return signals.ModalityRules, true
	case config.SignalTypeAuthz:
		return signals.AuthzRules, true
	case config.SignalTypeJailbreak:
		return signals.JailbreakRules, true
	case config.SignalTypeHallucination:
		return signals.HallucinationRules, true
	case config.SignalTypeRefusal:
		return signals.RefusalRules, true
	case config.SignalTypeSafety:
		return signals.SafetyRules, true
	case config.SignalTypePII:
		return signals.PIIRules, true
	case config.SignalTypeConversation:
		return signals.ConversationRules, true
	case config.SignalTypeMetadata:
		return signals.MetadataRules, true
	case config.SignalTypeInputModality:
		return signals.InputModalityRules, true
	case config.SignalTypeAgent:
		return signals.AgentRules, true
	case config.SignalTypeProjection:
		return signals.ProjectionRules, true
	default:
		return nil, false
	}
}

// signalConfidence returns the reported score for a signal and whether one
// was reported at all. Signals that report nothing rank with the structural
// default 1.0, which selection must not compare against reported scores.
func signalConfidence(confidences map[string]float64, signalType string, name string) (float64, bool) {
	if confidences == nil {
		return 1.0, false
	}

	signalKey := fmt.Sprintf("%s:%s", signalType, name)
	if score, ok := confidences[signalKey]; ok {
		return score, true
	}
	return 1.0, false
}

// evalAND returns true only when every child matches.
// An empty conjunction acts as a catch-all/default route: it matches with no
// evidence, so its zero confidence is not a score, and it ranks after
// signal-backed decisions.
func (e *DecisionEngine) evalAND(
	children []config.RuleNode,
	signals *SignalMatches,
	policy config.UnknownPolicy,
	withTrace bool,
) (nodeEvaluation, *TraceNode) {
	trace := newTraceNode("AND", withTrace)
	evaluation := nodeEvaluation{state: evaluationTrue}
	if len(children) == 0 {
		trace.finish(evaluation)
		return evaluation, trace
	}
	totalConfidence := 0.0
	matchedCount := 0
	evidence := andEvidence{}
	for _, child := range children {
		childEvaluation, childTrace := e.evalNode(child, signals, policy, withTrace)
		trace.addChild(childTrace)
		switch childEvaluation.state {
		case evaluationFalse:
			if !childEvaluation.onError {
				evaluation = nodeEvaluation{state: evaluationFalse}
				trace.finish(evaluation)
				return evaluation, trace
			}
			// One resolved False child makes the conjunction a known negative.
			unknown := childEvaluation.unknown && (evaluation.state != evaluationFalse || evaluation.unknown)
			evaluation = nodeEvaluation{state: evaluationFalse, onError: true, unknown: unknown}
			continue
		case evaluationUnknown:
			evaluation.state = evaluationUnknown
			continue
		}
		if evaluation.state == evaluationFalse {
			continue
		}
		totalConfidence += childEvaluation.confidence
		matchedCount++
		evidence.add(childEvaluation)
		evaluation.onError = evaluation.onError || childEvaluation.onError
		evaluation.matchedRules = append(evaluation.matchedRules, childEvaluation.matchedRules...)
	}
	switch evaluation.state {
	case evaluationUnknown:
		evaluation.scored = false
		evaluation.kind = config.ScoreKindNone
	case evaluationTrue:
		evidence.apply(&evaluation, totalConfidence, matchedCount)
	}
	trace.finish(evaluation)
	return evaluation, trace
}

// andEvidence collects what the matched children of an AND contribute to
// ranking. A conjunction is comparable only when exactly one evidence leaf
// reported a score: a mean over several leaves falls as a decision gains
// evidence, and scores of different kinds are not the same quantity.
type andEvidence struct {
	count      int
	value      float64
	kind       config.ScoreKind
	mixedKinds bool
	unreported bool
}

func (a *andEvidence) add(child nodeEvaluation) {
	if child.evidence == 0 {
		return
	}
	a.count += child.evidence
	a.value = child.confidence
	a.unreported = a.unreported || !child.scored
	switch {
	case a.kind == config.ScoreKindNone:
		a.kind = child.kind
	case child.kind != a.kind:
		a.mixedKinds = true
	}
}

func (a *andEvidence) apply(evaluation *nodeEvaluation, totalConfidence float64, matchedCount int) {
	evaluation.evidence = a.count
	if a.count == 1 && !a.mixedKinds && !a.unreported {
		evaluation.confidence = a.value
		evaluation.scored = true
		evaluation.kind = a.kind
		return
	}
	if matchedCount > 0 {
		evaluation.confidence = totalConfidence / float64(matchedCount)
	}
	evaluation.scored = false
	evaluation.kind = config.ScoreKindNone
}

// evalOR returns true when at least one child matches; returns the best-confidence match.
func (e *DecisionEngine) evalOR(
	children []config.RuleNode,
	signals *SignalMatches,
	policy config.UnknownPolicy,
	withTrace bool,
) (nodeEvaluation, *TraceNode) {
	trace := newTraceNode("OR", withTrace)
	evaluation := nodeEvaluation{state: evaluationFalse}
	unknown := false
	falseOnError, falseUnknown := false, false
	for _, child := range children {
		childEvaluation, childTrace := e.evalNode(child, signals, policy, withTrace)
		trace.addChild(childTrace)
		switch childEvaluation.state {
		case evaluationUnknown:
			unknown = true
		case evaluationTrue:
			if evaluation.state != evaluationTrue || preferredMatch(childEvaluation, evaluation) {
				evaluation = childEvaluation
			}
		default:
			falseOnError = falseOnError || childEvaluation.onError
			falseUnknown = falseUnknown || childEvaluation.unknown
		}
	}
	if evaluation.state != evaluationTrue {
		if unknown {
			evaluation.state = evaluationUnknown
		} else {
			evaluation.onError, evaluation.unknown = falseOnError, falseUnknown
		}
	}
	trace.finish(evaluation)
	return evaluation, trace
}

// preferredMatch ranks the matching branches of an OR. A reported score wins
// over the structural 1.0 that keyword rules, NOT guards and predicates carry,
// so an extra matching gate cannot strip a decision of evidence it did report.
func preferredMatch(candidate, current nodeEvaluation) bool {
	if candidate.onError != current.onError {
		return current.onError
	}
	if candidate.scored != current.scored {
		return candidate.scored
	}
	return candidate.confidence > current.confidence
}

// evalNOT is a strictly unary operator: it negates the result of its single child.
// Configuration errors (0 or 2+ children) are treated as non-matching.
func (e *DecisionEngine) evalNOT(
	children []config.RuleNode,
	signals *SignalMatches,
	policy config.UnknownPolicy,
	withTrace bool,
) (nodeEvaluation, *TraceNode) {
	trace := newTraceNode("NOT", withTrace)
	if len(children) != 1 {
		logging.Warnf("NOT operator requires exactly 1 child, got %d — treating as non-match", len(children))
		evaluation := nodeEvaluation{state: evaluationFalse}
		trace.finish(evaluation)
		return evaluation, trace
	}
	childEvaluation, childTrace := e.evalNode(children[0], signals, policy, withTrace)
	trace.addChild(childTrace)
	var evaluation nodeEvaluation
	switch childEvaluation.state {
	case evaluationFalse:
		// A False a failed signal produced is not a known negative, so NOT
		// keeps it False, as it keeps Unknown; one a condition's on_error
		// resolved is reversed.
		evaluation = nodeEvaluation{state: evaluationTrue, confidence: 1, matchedRules: childEvaluation.matchedRules, onError: childEvaluation.onError}
		if childEvaluation.unknown {
			evaluation = nodeEvaluation{state: evaluationFalse, onError: true, unknown: true}
		}
	case evaluationUnknown:
		evaluation = nodeEvaluation{state: evaluationUnknown}
	default:
		evaluation = nodeEvaluation{
			state:        evaluationFalse,
			confidence:   childEvaluation.confidence,
			scored:       childEvaluation.scored,
			matchedRules: childEvaluation.matchedRules,
			onError:      childEvaluation.onError,
		}
	}
	trace.finish(evaluation)
	return evaluation, trace
}
