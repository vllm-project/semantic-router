package services

import (
	"context"
	"encoding/json"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/decision"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selectiontrace"
)

const (
	EvalSelectionSelected          = "selected"
	EvalSelectionPlannedFinal      = "planned_final"
	EvalSelectionFallback          = "fallback"
	EvalSelectionExecutionRequired = "execution_required"
	EvalSelectionNotRequired       = "not_required"
	EvalSelectionUnavailable       = "unavailable"
	EvalSelectionFailed            = "failed"
)

// IntentRequest represents a request for intent classification.
type IntentRequest struct {
	ExpectedConfigHash  string            `json:"-"`
	Text                string            `json:"text,omitempty"`
	Messages            []IntentMessage   `json:"messages,omitempty"`
	Tools               []json.RawMessage `json:"tools,omitempty"`
	Functions           []json.RawMessage `json:"functions,omitempty"`
	ToolChoice          json.RawMessage   `json:"tool_choice,omitempty"`
	FunctionCall        json.RawMessage   `json:"function_call,omitempty"`
	ResponseFormat      json.RawMessage   `json:"response_format,omitempty"`
	MaxTokens           json.RawMessage   `json:"max_tokens,omitempty"`
	MaxCompletionTokens json.RawMessage   `json:"max_completion_tokens,omitempty"`
	Model               string            `json:"model,omitempty"`
	Metadata            map[string]string `json:"metadata,omitempty"`
	Options             *IntentOptions    `json:"options,omitempty"`
	PreviewContext      *PreviewContext   `json:"preview_context,omitempty"`
}

// PreviewContext supplies routing identity, never credentials or a state update.
// A sampling seed reproduces this preview's draw, not a later live request.
type PreviewContext struct {
	SessionID      string        `json:"session_id,omitempty"`
	ConversationID string        `json:"conversation_id,omitempty"`
	SamplingSeed   *int64        `json:"sampling_seed,omitempty"`
	Agent          *PreviewAgent `json:"agent,omitempty"`
}

// PreviewAgent is the agent a previewed request belongs to, as a harness's
// headers and built-in prompts name it on a live request: the agent signal
// reads it. Like those headers, it is a routing hint, never an authorization.
type PreviewAgent struct {
	Harness      string `json:"harness,omitempty"`
	Role         string `json:"role,omitempty"`
	Type         string `json:"type,omitempty"`
	RequestClass string `json:"request_class,omitempty"`
}

// SelectionProvenance distinguishes a stateless route from an observation of
// mutable routing inputs. State hashes are receipts, not execution preconditions.
type SelectionProvenance struct {
	Mode           string `json:"mode"`
	ConfigHash     string `json:"config_hash"`
	StateDependent bool   `json:"state_dependent"`
	StateHash      string `json:"state_hash,omitempty"`
	CapturedAt     string `json:"captured_at,omitempty"`
	Sampled        bool   `json:"sampled"`
	SamplingSeed   *int64 `json:"sampling_seed,omitempty"`
	Caveat         string `json:"caveat,omitempty"`
}

// IntentOptions contains options for intent classification.
type IntentOptions struct {
	ReturnProbabilities bool    `json:"return_probabilities,omitempty"`
	ConfidenceThreshold float64 `json:"confidence_threshold,omitempty"`
	IncludeExplanation  bool    `json:"include_explanation,omitempty"`
	Trace               bool    `json:"trace,omitempty"` // Return per-decision evaluation trace trees
}

// MatchedSignals represents all matched signals from signal evaluation.
type MatchedSignals struct {
	Keywords      []string `json:"keywords,omitempty"`
	Domains       []string `json:"domains,omitempty"`
	FactCheck     []string `json:"fact_check,omitempty"`
	UserFeedback  []string `json:"user_feedback,omitempty"`
	TurnRelation  []string `json:"turn_relation,omitempty"`
	Language      []string `json:"language,omitempty"`
	Context       []string `json:"context,omitempty"`
	Complexity    []string `json:"complexity,omitempty"`
	Modality      []string `json:"modality,omitempty"`
	Authz         []string `json:"authz,omitempty"`
	Jailbreak     []string `json:"jailbreak,omitempty"`
	Safety        []string `json:"safety,omitempty"`
	PII           []string `json:"pii,omitempty"`
	Conversation  []string `json:"conversation,omitempty"`
	Metadata      []string `json:"metadata,omitempty"`
	InputModality []string `json:"input_modality,omitempty"`
	Agent         []string `json:"agent,omitempty"`
	SystemOne     []string `json:"systemone,omitempty"`
	Projection    []string `json:"projection,omitempty"`
}

// DecisionResult represents the result of decision evaluation.
type DecisionResult struct {
	DecisionName        string   `json:"decision_name"`
	Confidence          float64  `json:"confidence"`
	ConfidenceAvailable *bool    `json:"confidence_available,omitempty"`
	MatchedRules        []string `json:"matched_rules"`
}

// EvalDecisionResult represents the decision result for eval scenarios (without confidence).
type EvalDecisionResult struct {
	DecisionName     string          `json:"decision_name"`
	Algorithm        string          `json:"algorithm"`
	Plugins          []string        `json:"plugins,omitempty"`
	UsedSignals      *MatchedSignals `json:"used_signals"`      // Signals used by this decision (from decision rules)
	MatchedSignals   *MatchedSignals `json:"matched_signals"`   // Signals that matched
	UnmatchedSignals *MatchedSignals `json:"unmatched_signals"` // Signals that didn't match
}

// EvalResponse represents the eval classification response with comprehensive signal information.
type EvalResponse struct {
	ConfigHash             string                                  `json:"config_hash,omitempty"`
	SignalErrorMatches     map[string]bool                         `json:"signal_error_matches,omitempty"`
	OriginalText           string                                  `json:"original_text"` // The evaluated user turn or fallback query text
	RequestedModel         string                                  `json:"requested_model,omitempty"`
	Recipe                 config.RecipeName                       `json:"recipe,omitempty"`
	DecisionResult         *EvalDecisionResult                     `json:"decision_result,omitempty"`
	EvalTrace              []decision.DecisionTrace                `json:"eval_trace,omitempty"`         // Per-decision evaluation trace (when ?trace=true)
	RecommendedModels      []string                                `json:"recommended_models,omitempty"` // All models from matched decision's modelRefs
	SelectedModel          string                                  `json:"selected_model,omitempty"`     // Concrete selector result or configured final-output model; absent for immediate responses
	SelectionStatus        string                                  `json:"selection_status,omitempty"`   // selected, planned_final, fallback, execution_required, not_required, unavailable, or failed
	SelectionMethod        string                                  `json:"selection_method,omitempty"`
	SelectionReason        string                                  `json:"selection_reason,omitempty"`
	SelectionProvenance    *SelectionProvenance                    `json:"selection_provenance,omitempty"`
	SelectionTrace         *selectiontrace.MultiFactorObjective    `json:"selection_trace,omitempty"`
	RoutingDecision        string                                  `json:"routing_decision,omitempty"`
	Metrics                *classification.SignalMetricsCollection `json:"metrics"`                      // Performance and confidence for each signal
	SignalConfidences      map[string]float64                      `json:"signal_confidences,omitempty"` // Real ML confidence scores per signal, e.g. "domain:economics" -> 0.81
	SignalValues           map[string]float64                      `json:"signal_values,omitempty"`      // Raw signal values per signal when exposed, e.g. "structure:many_questions" -> 4
	SignalErrors           map[string]string                       `json:"signal_errors,omitempty"`
	ScanCoverage           map[string]string                       `json:"scan_coverage,omitempty"` // How much of their input the guard rules that read it in windows read
	AppliedUnknownPolicies map[string]string                       `json:"applied_unknown_policies,omitempty"`
	DecisionRanking        *decision.RankingTrace                  `json:"decision_ranking,omitempty"` // How selection ordered the matched decisions
	DecisionError          string                                  `json:"decision_error,omitempty"`
}

// EvalModelSelectionInput carries the evaluated request and derived conversation
// facts to the live selector. Request content remains local to this call and is
// excluded from the returned selection provenance.
type EvalModelSelectionInput struct {
	Context           context.Context
	PreviewContext    *PreviewContext
	ConversationFacts classification.ConversationFacts
	SemanticRequest   *llmprotocol.Request
	Demand            selection.CandidateDemand
	Recipe            config.RecipeName
	Decision          *config.Decision
	Query             string
	Category          string
	ContextTokenCount int
	// ContextReserveTokens is the reserve part of ContextTokenCount, which a
	// refusal does not count.
	ContextReserveTokens int
}

type EvalModelSelection struct {
	SelectedModel string
	Status        string
	Method        string
	Reason        string
	Provenance    *SelectionProvenance
	MultiFactor   *selectiontrace.MultiFactorObjective
}

// EvalModelSelector performs a non-generating selection preview with the same
// runtime-owned selector registry used by data-plane routing.
type EvalModelSelector interface {
	SelectModelForEval(input EvalModelSelectionInput) EvalModelSelection
}

// IntentResponse represents the response from intent classification.
type IntentResponse struct {
	ProbabilitiesAvailable bool               `json:"probabilities_available"`
	SignalErrorMatches     map[string]bool    `json:"signal_error_matches,omitempty"`
	Classification         Classification     `json:"classification"`
	Probabilities          map[string]float64 `json:"probabilities,omitempty"`
	RecommendedModel       string             `json:"recommended_model,omitempty"`
	RoutingDecision        string             `json:"routing_decision,omitempty"`

	// Signal-driven fields
	MatchedSignals         *MatchedSignals   `json:"matched_signals,omitempty"`
	DecisionResult         *DecisionResult   `json:"decision_result,omitempty"`
	SignalErrors           map[string]string `json:"signal_errors,omitempty"`
	AppliedUnknownPolicies map[string]string `json:"applied_unknown_policies,omitempty"`
}

// Classification represents basic classification result.
type Classification struct {
	Category            string  `json:"category"`
	Confidence          float64 `json:"confidence"`
	ConfidenceAvailable *bool   `json:"confidence_available,omitempty"`
	ProcessingTimeMs    int64   `json:"processing_time_ms"`
}
