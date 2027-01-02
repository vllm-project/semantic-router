package store

import (
	"context"
	"encoding/json"
	"io"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/forecast"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelruntime/tasks"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/postgres"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/projectiontrace"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/retention"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selectiontrace"
)

// Signal represents various routing signals captured during a request.
type Signal struct {
	Keyword       []string `json:"keyword,omitempty"`
	Domain        []string `json:"domain,omitempty"`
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
	Decision      []string `json:"decision,omitempty"`
}

// OutcomeSourceFallback is the source of the outcome a fallback chain
// appends to the record of the request it ran for.
const OutcomeSourceFallback = "fallback"

// Outcome captures typed post-route feedback linked to a replay record.
type Outcome struct {
	Timestamp      time.Time         `json:"timestamp,omitempty"`
	Source         string            `json:"source"`
	Target         string            `json:"target"`
	TargetRef      string            `json:"target_ref,omitempty"`
	Verdict        string            `json:"verdict"`
	Reason         string            `json:"reason,omitempty"`
	Score          float64           `json:"score,omitempty"`
	Metadata       map[string]string `json:"metadata,omitempty"`
	IdempotencyKey string            `json:"idempotency_key,omitempty"`
}

const (
	LifecycleUnknown    = "unknown"
	LifecycleInProgress = "in_progress"
	LifecycleCompleted  = "completed"
	LifecycleAborted    = "aborted"
	LifecycleFailed     = "failed"
)

// ToolTrace captures the request-local assistant/tool exchange timeline.
type ToolTrace struct {
	Flow      string          `json:"flow,omitempty"`
	Stage     string          `json:"stage,omitempty"`
	ToolNames []string        `json:"tool_names,omitempty"`
	Steps     []ToolTraceStep `json:"steps,omitempty"`
	// StepsTruncated is true when older Steps were dropped to enforce the
	// MaxToolTraceSteps cap or the MaxToolTraceTotalBytes budget. Long agent
	// sessions can otherwise produce hundreds of steps per record and OOM the
	// router (see issue #1835).
	StepsTruncated bool `json:"steps_truncated,omitempty"`
	// DroppedStepCount records how many steps were dropped from the head of
	// the timeline when StepsTruncated is true. Zero when no truncation
	// happened.
	DroppedStepCount int `json:"dropped_step_count,omitempty"`
	// OfferedTools names the tools the request offered the model, an MCP
	// tool with its server as the backend saw it, at most MaxOfferedTools of
	// them: names only, never their schemas or descriptions.
	OfferedTools []string `json:"offered_tools,omitempty"`
}

// MaxOfferedTools bounds the tool names a record keeps of what a request
// offered.
const MaxOfferedTools = 256

// ToolTraceStep represents a single step in a request-local tool-calling flow.
type ToolTraceStep struct {
	Type       string `json:"type"`
	Source     string `json:"source,omitempty"`
	Role       string `json:"role,omitempty"`
	Text       string `json:"text,omitempty"`
	ToolName   string `json:"tool_name,omitempty"`
	ToolCallID string `json:"tool_call_id,omitempty"`
	// Status preserves whether a tool result completed successfully after its
	// payload has been removed from replay storage.
	Status string `json:"status,omitempty"`
	// ContentRedacted makes payload removal explicit to replay consumers.
	ContentRedacted bool   `json:"content_redacted,omitempty"`
	Arguments       string `json:"arguments,omitempty"`
	// RawArguments preserves the original arguments JSON.
	// Currently identical to Arguments because no normalization is performed,
	// but retained for fidelity in case future processing diverges.
	RawArguments string `json:"raw_arguments,omitempty"`
	RawOutput    string `json:"raw_output,omitempty"`

	// Output preserves the raw tool result (string or JSON array for the
	// Responses API). Mirrors RawOutput but is explicitly named for
	// alignment with the OpenAI API spec.
	Output string `json:"output,omitempty"`
	// APIType indicates the API variant this step was extracted from:
	// "chat_completions" or "responses".
	APIType string `json:"api_type,omitempty"`
	// Truncated is true when Text, Arguments or Output was cut to MaxToolTraceBytes.
	Truncated bool `json:"truncated,omitempty"`
	// RawTruncated is true when RawArguments or RawOutput was cut too, which
	// only the default trace limit does: a configured one keeps them whole.
	RawTruncated bool `json:"raw_truncated,omitempty"`
}

// LooperUsage is content-free token accounting for one Looper attempt.
type LooperUsage struct {
	PromptTokens     int64 `json:"prompt_tokens,omitempty"`
	CompletionTokens int64 `json:"completion_tokens,omitempty"`
	TotalTokens      int64 `json:"total_tokens,omitempty"`
}

// LooperAttempt records one bounded model or verifier attempt without content.
type LooperAttempt struct {
	Ordinal int    `json:"ordinal"`
	Stage   string `json:"stage"`
	Role    string `json:"role,omitempty"`
	Model   string `json:"model,omitempty"`

	Status      string `json:"status"`
	Reason      string `json:"reason,omitempty"`
	Usable      *bool  `json:"usable,omitempty"`
	Accepted    *bool  `json:"accepted,omitempty"`
	Selected    bool   `json:"selected,omitempty"`
	Synthesized bool   `json:"synthesized,omitempty"`
	Discarded   bool   `json:"discarded,omitempty"`

	VerifierType       string      `json:"verifier_type,omitempty"`
	VerifierVersion    string      `json:"verifier_version,omitempty"`
	Score              *float64    `json:"score,omitempty"`
	Threshold          *float64    `json:"threshold,omitempty"`
	ReservedTokens     *int64      `json:"reserved_tokens,omitempty"`
	EstimatedTokens    *int64      `json:"estimated_tokens,omitempty"`
	Usage              LooperUsage `json:"usage,omitempty"`
	EstimatedCost      *float64    `json:"estimated_cost,omitempty"`
	ActualCost         *float64    `json:"actual_cost,omitempty"`
	Currency           string      `json:"currency,omitempty"`
	QueueLatencyMs     *int64      `json:"queue_latency_ms,omitempty"`
	FirstByteLatencyMs *int64      `json:"first_byte_latency_ms,omitempty"`
	TotalLatencyMs     int64       `json:"total_latency_ms"`
}

// LooperDiagnostics is the versioned, bounded execution trace retained by Replay.
type LooperDiagnostics struct {
	Version             int             `json:"version"`
	TraceID             string          `json:"trace_id,omitempty"`
	Algorithm           string          `json:"algorithm"`
	Attempts            []LooperAttempt `json:"attempts,omitempty"`
	FinalAttemptOrdinal int             `json:"final_attempt_ordinal,omitempty"`
	AttemptsTruncated   bool            `json:"attempts_truncated,omitempty"`
	DroppedAttemptCount int             `json:"dropped_attempt_count,omitempty"`
	DroppedUsage        LooperUsage     `json:"dropped_usage,omitempty"`
}

// PreparedDispatchReceipt fingerprints the primary provider-bound payload
// returned to Envoy without retaining payload bytes. Internal Looper calls and
// response-time fallback attempts are outside this single-dispatch contract.
// Restricted Replay API views omit it. Version permits future additive fields.
type PreparedDispatchReceipt struct {
	Version    int    `json:"version"`
	WireFormat string `json:"wire_format"`
	SHA256     string `json:"sha256"`
	ByteLength int    `json:"byte_length"`
}

// RequestDemandSnapshot is one content-free observation of the request demand
// at a stable lifecycle boundary. Representation says whether the observation
// describes semantic or wire form; the closed stage/source vocabularies keep
// Replay records bounded and comparable without retaining request content.
type RequestDemandSnapshot struct {
	Stage                string `json:"stage"`
	Representation       string `json:"representation"`
	Model                string `json:"model,omitempty"`
	PromptTokens         int    `json:"prompt_tokens"`
	ReservedOutputTokens int    `json:"reserved_output_tokens"`
	TotalDemandTokens    int    `json:"total_demand_tokens"`
	TotalDemandKnown     bool   `json:"total_demand_known"`
	CountingSource       string `json:"counting_source"`
	OutputReserveSource  string `json:"output_reserve_source"`
	RequestGeneration    uint64 `json:"request_generation"`
}

type FinalAdmissionDiagnostics struct {
	Model                string `json:"model"`
	RequestPart          string `json:"request_part,omitempty"`
	Source               string `json:"source"`
	Verdict              string `json:"verdict"`
	PromptTokens         int    `json:"prompt_tokens,omitempty"`
	PromptTokenBound     int    `json:"prompt_token_bound,omitempty"`
	ReservedOutputTokens *int   `json:"reserved_output_tokens,omitempty"`
	ContextWindow        int    `json:"context_window,omitempty"`
	ExcludedCandidates   int    `json:"excluded_candidates,omitempty"`
}

func (a *FinalAdmissionDiagnostics) Clone() *FinalAdmissionDiagnostics {
	if a == nil {
		return nil
	}
	clone := *a
	clone.ReservedOutputTokens = cloneIntPtr(a.ReservedOutputTokens)
	return &clone
}

// RouteDiagnostics summarizes the final route, Router Learning protection,
// and memory outcome in a stable replay-facing shape. Detailed per-candidate
// learning diagnostics live in the typed Learning block.
type RouteDiagnostics struct {
	Decision                       string                               `json:"decision,omitempty"`
	DecisionTier                   int                                  `json:"decision_tier,omitempty"`
	DecisionPriority               int                                  `json:"decision_priority,omitempty"`
	SelectionMethod                string                               `json:"selection_method,omitempty"`
	SelectionReasoning             string                               `json:"selection_reasoning,omitempty"`
	SelectionTrace                 *selectiontrace.MultiFactorObjective `json:"selection_trace,omitempty"`
	Forecast                       *forecast.Snapshot                   `json:"forecast,omitempty"`
	FusionQuorum                   *FusionQuorumDiagnostics             `json:"fusion_quorum,omitempty"`
	Looper                         *LooperDiagnostics                   `json:"looper,omitempty"`
	PreparedDispatch               *PreparedDispatchReceipt             `json:"prepared_dispatch,omitempty"`
	FinalAdmission                 *FinalAdmissionDiagnostics           `json:"final_admission,omitempty"`
	OriginalModel                  string                               `json:"original_model,omitempty"`
	ProposalModel                  string                               `json:"proposal_model,omitempty"`
	PreviousModel                  string                               `json:"previous_model,omitempty"`
	SelectedModel                  string                               `json:"selected_model,omitempty"`
	SessionPolicyApplied           bool                                 `json:"session_policy_applied,omitempty"`
	SessionAction                  string                               `json:"session_action,omitempty"`
	SessionPhase                   string                               `json:"session_phase,omitempty"`
	SessionReason                  string                               `json:"session_reason,omitempty"`
	HardLockReason                 string                               `json:"hard_lock_reason,omitempty"`
	DecisionReason                 string                               `json:"decision_reason,omitempty"`
	MemoryBackend                  string                               `json:"memory_backend,omitempty"`
	MemoryStatus                   string                               `json:"memory_status,omitempty"`
	MemoryReason                   string                               `json:"memory_reason,omitempty"`
	MemoryFallbackReason           string                               `json:"memory_fallback_reason,omitempty"`
	MemoryFailOpen                 bool                                 `json:"memory_fail_open,omitempty"`
	MemoryResultCount              int                                  `json:"memory_result_count,omitempty"`
	ContextCompressionApplied      bool                                 `json:"context_compression_applied,omitempty"`
	ContextCompressionBefore       int                                  `json:"context_compression_tokens_before,omitempty"`
	ContextCompressionAfter        int                                  `json:"context_compression_tokens_after,omitempty"`
	ContextCompressionMessages     int                                  `json:"context_compression_messages,omitempty"`
	ContextCompressionFormat       string                               `json:"context_compression_format,omitempty"`
	ContextCompressionOmitted      int                                  `json:"context_compression_omitted_chunks,omitempty"`
	ContextCompressionSkipReason   string                               `json:"context_compression_skip_reason,omitempty"`
	ContextCompressionStrategy     string                               `json:"context_compression_strategy,omitempty"`
	ContextCompressionBudgetMode   string                               `json:"context_compression_budget_mode,omitempty"`
	ContextCompressionTokenSource  string                               `json:"context_compression_token_source,omitempty"`
	ContextCompressionTrigger      string                               `json:"context_compression_trigger,omitempty"`
	ContextCompressionRevision     string                               `json:"context_compression_revision,omitempty"`
	ContextCompressionRecoveryKeys int                                  `json:"context_compression_recovery_keys,omitempty"`
	ContextCompressionQuality      string                               `json:"context_compression_quality,omitempty"`
	ContextCompressionFallback     string                               `json:"context_compression_fallback,omitempty"`
	ContextCompressionCostSaved    float64                              `json:"context_compression_cost_saved,omitempty"`
	RoutingInputSkippedMessages    int                                  `json:"routing_input_skipped_messages,omitempty"`
	RoutingInputStrippedBlocks     int                                  `json:"routing_input_stripped_blocks,omitempty"`
	RequestDemandSnapshots         []RequestDemandSnapshot              `json:"request_demand_snapshots,omitempty"`
	Annotations                    map[string]interface{}               `json:"annotations,omitempty"`
	SignalErrors                   map[string]string                    `json:"signal_errors,omitempty"`
	SignalDeployments              map[string]string                    `json:"signal_deployments,omitempty"`
	SignalErrorDeployments         map[string]string                    `json:"signal_error_deployments,omitempty"`
	AppliedUnknownPolicies         map[string]string                    `json:"applied_unknown_policies,omitempty"`
	DecisionRanking                *DecisionRanking                     `json:"decision_ranking,omitempty"`
	Retention                      *retention.Outcome                   `json:"retention,omitempty"`
	// SkippedQuestions are the recipe's request-stage decision-model
	// questions (systemone rules) the request did not ask, by rule, with why:
	// not_needed, settled, tool_turn or no_input.
	SkippedQuestions map[string]string `json:"skipped_questions,omitempty"`
	StageTimings     *StageTimings     `json:"stage_timings,omitempty"`
	// PassedOver are the decision's candidates selection passed over for one
	// that runs the request's hosted tools.
	PassedOver []PassedOverCandidate `json:"passed_over,omitempty"`
	// HostedToolExecutor is the hosted tool executor routing sent a request
	// made for hosted tools no candidate of its decision runs, and why.
	HostedToolExecutor *HostedToolExecution `json:"hosted_tool_executor,omitempty"`
	// UpstreamError is the upstream error reply the request got, without its
	// text.
	UpstreamError *UpstreamError `json:"upstream_error,omitempty"`
	// Upstream is the backend whose reply answered the request and what the
	// reply said about who answered.
	Upstream *UpstreamAttribution `json:"upstream,omitempty"`
}

// HostedToolExecution names the hosted tool executor routing sent a request
// to and why: no candidate of its decision runs the hosted tools it is made
// for. After a fallback, the record's SelectedModel names the one that
// answered.
type HostedToolExecution struct {
	Model  string `json:"model"`
	Reason string `json:"reason"`
}

// PassedOverCandidate is a candidate selection passed over for one that runs
// the request's hosted tools, with the tool field it could not carry and why.
type PassedOverCandidate struct {
	Model  string `json:"model"`
	Field  string `json:"field"`
	Reason string `json:"reason"`
}

// DecisionRanking records how selection ordered the matched decisions,
// mirroring decision.RankingTrace for replay persistence.
type DecisionRanking struct {
	Strategy   string `json:"strategy"`
	Tiered     bool   `json:"tiered"`
	Tier       int    `json:"tier"`
	Comparable bool   `json:"comparable"`
	Fallback   string `json:"fallback_reason,omitempty"`
	ScoreKind  string `json:"score_kind,omitempty"`
	DecidedBy  string `json:"decided_by"`
	Winner     string `json:"winner"`
	Candidates int    `json:"candidates"`
	RunnerUp   string `json:"runner_up,omitempty"`
	Reason     string `json:"reason,omitempty"`
}

// HallucinationSpan is a single unsupported span with its details, mirroring
// extproc.EnhancedHallucinationSpan for replay persistence.
type HallucinationSpan struct {
	Text                    string  `json:"text"`
	Start                   int     `json:"start"`
	End                     int     `json:"end"`
	HallucinationConfidence float32 `json:"hallucination_confidence,omitempty"`
	ScoreAvailable          bool    `json:"score_available"`
	Severity                int     `json:"severity"`
	Explanation             string  `json:"explanation"`
}

// Record represents a routing decision record with metadata and captured payloads.
type Record struct {
	ID          string      `json:"id"`
	Timestamp   time.Time   `json:"timestamp"`
	RequestID   string      `json:"request_id,omitempty"`
	RequestKind RequestKind `json:"request_kind,omitempty"`
	// ClientProtocol is the wire format the client called the Router with:
	// openai.chat.v1, openai.responses.v1 or anthropic.messages.v1.
	ClientProtocol           string                 `json:"client_protocol,omitempty"`
	Review                   *Review                `json:"review,omitempty"`
	SessionID                string                 `json:"session_id,omitempty"`
	SessionName              string                 `json:"session_name,omitempty"`
	TurnIndex                int                    `json:"turn_index"`
	PreviousResponseID       string                 `json:"previous_response_id,omitempty"`
	ConversationID           string                 `json:"conversation_id,omitempty"`
	Recipe                   string                 `json:"recipe,omitempty"`
	Decision                 string                 `json:"decision,omitempty"`
	DecisionTier             int                    `json:"decision_tier"`
	DecisionPriority         int                    `json:"decision_priority"`
	Category                 string                 `json:"category,omitempty"`
	OriginalModel            string                 `json:"original_model,omitempty"`
	SelectedModel            string                 `json:"selected_model,omitempty"`
	ReasoningMode            string                 `json:"reasoning_mode,omitempty"`
	ReasoningEffort          string                 `json:"reasoning_effort,omitempty"`
	ReasoningEffortSource    string                 `json:"reasoning_effort_source,omitempty"`
	LadderMove               string                 `json:"ladder_move,omitempty"`
	TurnKind                 string                 `json:"turn_kind,omitempty"`
	ConfidenceScore          float64                `json:"confidence_score,omitempty"`
	SelectionMethod          string                 `json:"selection_method,omitempty"`
	RouteDiagnostics         *RouteDiagnostics      `json:"route_diagnostics,omitempty"`
	Learning                 *LearningDiagnostics   `json:"learning,omitempty"`
	Outcomes                 []Outcome              `json:"outcomes,omitempty"`
	SessionPolicy            map[string]interface{} `json:"session_policy,omitempty"`
	Signals                  Signal                 `json:"signals"`
	Projections              []string               `json:"projections,omitempty"`
	ProjectionScores         map[string]float64     `json:"projection_scores,omitempty"`
	ProjectionTrace          *projectiontrace.Trace `json:"projection_trace,omitempty"`
	SignalConfidences        map[string]float64     `json:"signal_confidences,omitempty"`
	SignalErrorMatches       map[string]bool        `json:"signal_error_matches,omitempty"`
	ScanCoverage             map[string]string      `json:"scan_coverage,omitempty"`
	ConfidenceScoreAvailable bool                   `json:"confidence_score_available"`
	SignalValues             map[string]float64     `json:"signal_values,omitempty"`
	ToolTrace                *ToolTrace             `json:"tool_trace,omitempty"`
	RequestBody              string                 `json:"request_body,omitempty"`
	ResponseBody             string                 `json:"response_body,omitempty"`
	ResponseStatus           int                    `json:"response_status,omitempty"`
	LifecycleState           string                 `json:"lifecycle_state"`
	EndedAt                  *time.Time             `json:"ended_at,omitempty"`
	DurationMS               int64                  `json:"duration_ms,omitempty"`
	TerminalReason           string                 `json:"terminal_reason,omitempty"`
	// Disposition is who answered a settled request, as the Router reads it
	// when it serves the record: DispositionRefused, DispositionUnanswered or
	// DispositionAnswered. Records do not store it.
	Disposition           string `json:"disposition,omitempty"`
	FromCache             bool   `json:"from_cache,omitempty"`
	Streaming             bool   `json:"streaming,omitempty"`
	RequestBodyTruncated  bool   `json:"request_body_truncated,omitempty"`
	ResponseBodyTruncated bool   `json:"response_body_truncated,omitempty"`

	// The agent's own ids for the thread and turn a request belongs to, as
	// Codex names them in its turn metadata. ParentTurnID is the turn that
	// started the thread, such as the turn an approval review judges.
	ThreadID     string `json:"thread_id,omitempty"`
	TurnID       string `json:"turn_id,omitempty"`
	ParentTurnID string `json:"parent_turn_id,omitempty"`
	// Agent is the agent of the run, SessionID, that sent the request, and
	// ParentRequestID the client request a Looper hop was made for.
	Agent           *AgentIdentity `json:"agent,omitempty"`
	ParentRequestID string         `json:"parent_request_id,omitempty"`
	// SessionNameFromPrompt marks a SessionName the main agent's first prompt
	// gave, which a name the harness gave outranks.
	SessionNameFromPrompt bool `json:"session_name_from_prompt,omitempty"`
	// ImageCount is the images in the request's newest turn, after its last
	// assistant message, and HistoryImageCount the images before it.
	ImageCount        int `json:"image_count,omitempty"`
	HistoryImageCount int `json:"history_image_count,omitempty"`

	// RequestedModel is the model the client named when its listener's
	// unserved_models routed the request as OriginalModel.
	RequestedModel string `json:"requested_model,omitempty"`

	// Guardrails
	GuardrailsEnabled bool `json:"guardrails_enabled,omitempty"`
	JailbreakEnabled  bool `json:"jailbreak_enabled,omitempty"`
	PIIEnabled        bool `json:"pii_enabled,omitempty"`

	// Jailbreak Detection Results (request-level)
	JailbreakDetected       bool                 `json:"jailbreak_detected,omitempty"`
	JailbreakType           string               `json:"jailbreak_type,omitempty"`
	JailbreakConfidence     float32              `json:"jailbreak_confidence,omitempty"`
	JailbreakScoreAvailable bool                 `json:"jailbreak_score_available"`
	JailbreakDecision       *tasks.LabelDecision `json:"jailbreak_decision,omitempty"`

	// PII Detection Results
	PIIDetected bool     `json:"pii_detected,omitempty"`
	PIIEntities []string `json:"pii_entities,omitempty"`
	PIIBlocked  bool     `json:"pii_blocked,omitempty"`

	// Structured tool-call fields (extracted from the full request before body truncation).
	// These fields are stored independently of RequestBody / ResponseBody so
	// that they are complete even when the raw body is truncated by MaxBodyBytes.
	Prompt          string `json:"prompt,omitempty"`
	PromptTruncated bool   `json:"prompt_truncated,omitempty"`
	// PromptOriginalBytes and PromptOriginalSHA256 are the size in bytes and
	// the hex SHA-256 of the whole prompt, set when Prompt was cut to the
	// record's limit (PromptTruncated).
	PromptOriginalBytes  int    `json:"prompt_original_bytes,omitempty"`
	PromptOriginalSHA256 string `json:"prompt_original_sha256,omitempty"`
	// ToolDefinitions is the JSON array of tool schemas from the request
	// (the "tools" field in Chat Completions, or ResponseAPIRequest.Tools).
	ToolDefinitions string `json:"tool_definitions,omitempty"`
	// ToolDefinitionsTruncated is true when ToolDefinitions was cut to
	// MaxToolTraceBytes. Mirrors PromptTruncated / ToolTraceStep.Truncated
	// so truncation of tool schemas is never silent.
	ToolDefinitionsTruncated bool `json:"tool_definitions_truncated,omitempty"`

	// RAG (Retrieval-Augmented Generation)
	RAGEnabled         bool    `json:"rag_enabled,omitempty"`
	RAGBackend         string  `json:"rag_backend,omitempty"`
	RAGContextLength   int     `json:"rag_context_length,omitempty"`
	RAGSimilarityScore float32 `json:"rag_similarity_score,omitempty"`

	// v0.4 demoted-header replay homes (#2200, #2254): both values were removed
	// from the default response header surface and now live only in the replay
	// record, so they stay recoverable via x-vsr-replay-id when a request does
	// not set x-vsr-debug.
	//
	// CacheSimilarity is the semantic-cache lookup similarity (0 = no lookup),
	// formerly the x-vsr-cache-similarity header.
	CacheSimilarity      float32 `json:"cache_similarity,omitempty"`
	CacheHitKind         string  `json:"cache_hit_kind,omitempty"`
	CacheSource          string  `json:"cache_source,omitempty"`
	CacheEntryAgeSeconds float64 `json:"cache_entry_age_seconds,omitempty"`
	CacheTTLSeconds      int     `json:"cache_ttl_seconds,omitempty"`
	// ContextTokenCount is the request context token count used for
	// context-based routing, formerly the x-vsr-context-token-count header.
	ContextTokenCount int `json:"context_token_count,omitempty"`

	// Hallucination Detection
	HallucinationEnabled        bool                `json:"hallucination_enabled,omitempty"`
	HallucinationDetected       bool                `json:"hallucination_detected,omitempty"`
	HallucinationScoreAvailable bool                `json:"hallucination_score_available"`
	HallucinationScoreKind      string              `json:"hallucination_score_kind,omitempty"`
	HallucinationConfidence     float32             `json:"hallucination_confidence,omitempty"`
	HallucinationSpans          []string            `json:"hallucination_spans,omitempty"`
	HallucinationSpanDetails    []HallucinationSpan `json:"hallucination_span_details,omitempty"`

	// Usage & Cost
	ProviderCache      *ProviderCacheAccounting `json:"provider_cache,omitempty"`
	PromptTokens       *int                     `json:"prompt_tokens,omitempty"`
	CachedPromptTokens *int                     `json:"cached_prompt_tokens,omitempty"`
	CacheWriteTokens   *int                     `json:"cache_write_tokens,omitempty"`
	CompletionTokens   *int                     `json:"completion_tokens,omitempty"`
	TotalTokens        *int                     `json:"total_tokens,omitempty"`
	ActualCost         *float64                 `json:"actual_cost,omitempty"`
	BaselineCost       *float64                 `json:"baseline_cost,omitempty"`
	CostSavings        *float64                 `json:"cost_savings,omitempty"`
	Currency           *string                  `json:"currency,omitempty"`
	BaselineModel      *string                  `json:"baseline_model,omitempty"`
	CostAccounting     *CostAccounting          `json:"cost_accounting,omitempty"`
}

// RecordWriter creates records and advances their routing lifecycle.
type RecordWriter interface {
	// Add inserts a new record. Returns the record ID.
	Add(ctx context.Context, record Record) (string, error)

	// UpdateStatus updates the response status and flags for an existing record.
	UpdateStatus(ctx context.Context, id string, status int, fromCache bool, streaming bool) error

	// UpdateLifecycle records terminal completion independently of response
	// headers. A 2xx status is not considered successful until this transition
	// reaches LifecycleCompleted.
	UpdateLifecycle(ctx context.Context, id string, state string, endedAt time.Time, durationMS int64, reason string) error
}

// BodyWriter attaches bounded request and response bodies to replay records.
type BodyWriter interface {
	// AttachRequest updates the request body for an existing record.
	AttachRequest(ctx context.Context, id string, body string, truncated bool) error

	// AttachResponse updates the response body for an existing record.
	AttachResponse(ctx context.Context, id string, body string, truncated bool) error

	// AttachPrompt stores the prompt of an existing record that was written without it.
	AttachPrompt(ctx context.Context, id string, prompt StoredPrompt) error
}

// OutcomeWriter appends post-route feedback to replay records.
type OutcomeWriter interface {
	// AppendOutcome links post-route feedback to an existing replay record.
	AppendOutcome(ctx context.Context, id string, outcome Outcome) error
}

// Writer groups the mutation capabilities required by the replay recorder.
type Writer interface {
	RecordWriter
	BodyWriter
	OutcomeWriter
}

// Reader retrieves router replay records.
type Reader interface {
	// Get retrieves a record by ID. Returns false if not found.
	Get(ctx context.Context, id string) (Record, bool, error)

	// List retrieves all records, ordered by timestamp descending.
	List(ctx context.Context) ([]Record, error)
}

// Enricher updates derived signal analysis fields after the initial record write.
type Enricher interface {
	// UpdateHallucinationStatus updates hallucination detection results for an existing record.
	UpdateHallucinationStatus(ctx context.Context, id string, detected bool, confidence float32, spans []string, spanDetails []HallucinationSpan, score ...HallucinationScore) error

	// UpdateUsageCost updates token usage and pricing-derived cost fields for an existing record.
	UpdateUsageCost(ctx context.Context, id string, usage UsageCost) error

	// UpdateToolTrace updates the request-local tool-calling timeline for an existing record.
	UpdateToolTrace(ctx context.Context, id string, trace ToolTrace) error

	// UpdateSessionName stores the name an existing record's answer gave its session.
	UpdateSessionName(ctx context.Context, id string, name string) error
}

// StoredPrompt is a record's prompt as it is kept: the text and, when the text
// was cut to the record's limit, the size in bytes and the hex SHA-256 of the
// whole prompt.
type StoredPrompt struct {
	Text           string
	Truncated      bool
	OriginalBytes  int
	OriginalSHA256 string
}

// Apply writes the prompt into rec.
func (p StoredPrompt) Apply(rec *Record) {
	rec.Prompt, rec.PromptTruncated = p.Text, p.Truncated
	rec.PromptOriginalBytes, rec.PromptOriginalSHA256 = p.OriginalBytes, p.OriginalSHA256
}

// Storage is the interface that all storage backends must implement.
type Storage interface {
	Writer
	Reader
	Enricher
	ServedModelWriter
	StageTimingWriter
	UpstreamErrorWriter
	UpstreamAttributionWriter
	ReviewWriter
	io.Closer
}

func cloneStringSlice(values []string) []string {
	if values == nil {
		return nil
	}
	return append([]string(nil), values...)
}

func cloneHallucinationSpanDetails(values []HallucinationSpan) []HallucinationSpan {
	if values == nil {
		return nil
	}
	return append([]HallucinationSpan(nil), values...)
}

func cloneFloat64Map(values map[string]float64) map[string]float64 {
	if values == nil {
		return nil
	}
	cloned := make(map[string]float64, len(values))
	for key, value := range values {
		cloned[key] = value
	}
	return cloned
}

func cloneStringMap(values map[string]string) map[string]string {
	if values == nil {
		return nil
	}
	cloned := make(map[string]string, len(values))
	for key, value := range values {
		cloned[key] = value
	}
	return cloned
}

func cloneInterfaceMap(values map[string]interface{}) map[string]interface{} {
	if values == nil {
		return nil
	}
	b, err := json.Marshal(values)
	if err != nil {
		return nil
	}
	var cloned map[string]interface{}
	if err := json.Unmarshal(b, &cloned); err != nil {
		return nil
	}
	return cloned
}

func cloneProjectionTraceRecord(t *projectiontrace.Trace) *projectiontrace.Trace {
	if t == nil {
		return nil
	}
	b, err := json.Marshal(t)
	if err != nil {
		return nil
	}
	var out projectiontrace.Trace
	if err := json.Unmarshal(b, &out); err != nil {
		return nil
	}
	return &out
}

func cloneToolTraceSteps(steps []ToolTraceStep) []ToolTraceStep {
	if steps == nil {
		return nil
	}
	return append([]ToolTraceStep(nil), steps...)
}

func cloneToolTrace(trace *ToolTrace) *ToolTrace {
	if trace == nil {
		return nil
	}
	cloned := *trace
	cloned.ToolNames = cloneStringSlice(trace.ToolNames)
	cloned.OfferedTools = cloneStringSlice(trace.OfferedTools)
	cloned.Steps = cloneToolTraceSteps(trace.Steps)
	return &cloned
}

func cloneSignal(signal Signal) Signal {
	return Signal{
		Keyword:       cloneStringSlice(signal.Keyword),
		Domain:        cloneStringSlice(signal.Domain),
		FactCheck:     cloneStringSlice(signal.FactCheck),
		UserFeedback:  cloneStringSlice(signal.UserFeedback),
		TurnRelation:  cloneStringSlice(signal.TurnRelation),
		Language:      cloneStringSlice(signal.Language),
		Context:       cloneStringSlice(signal.Context),
		Complexity:    cloneStringSlice(signal.Complexity),
		Modality:      cloneStringSlice(signal.Modality),
		Authz:         cloneStringSlice(signal.Authz),
		Jailbreak:     cloneStringSlice(signal.Jailbreak),
		Safety:        cloneStringSlice(signal.Safety),
		PII:           cloneStringSlice(signal.PII),
		Conversation:  cloneStringSlice(signal.Conversation),
		Metadata:      cloneStringSlice(signal.Metadata),
		InputModality: cloneStringSlice(signal.InputModality),
		Agent:         cloneStringSlice(signal.Agent),
		Decision:      cloneStringSlice(signal.Decision),
	}
}

func cloneRecord(record Record) Record {
	cloned := record
	cloned.SignalErrorMatches = cloneBoolMap(record.SignalErrorMatches)
	cloned.JailbreakDecision = cloneLabelDecision(record.JailbreakDecision)
	cloned.RouteDiagnostics = cloneRouteDiagnostics(record.RouteDiagnostics)
	cloned.Learning = cloneLearningDiagnostics(record.Learning)
	cloned.Outcomes = cloneOutcomes(record.Outcomes)
	cloned.Signals = cloneSignal(record.Signals)
	cloned.Projections = cloneStringSlice(record.Projections)
	cloned.ProjectionScores = cloneFloat64Map(record.ProjectionScores)
	cloned.ProjectionTrace = cloneProjectionTraceRecord(record.ProjectionTrace)
	cloned.SignalConfidences = cloneFloat64Map(record.SignalConfidences)
	cloned.SignalValues = cloneFloat64Map(record.SignalValues)
	cloned.SessionPolicy = cloneInterfaceMap(record.SessionPolicy)
	cloned.ToolTrace = cloneToolTrace(record.ToolTrace)
	cloned.Review = CloneReview(record.Review)
	cloned.Agent = cloneAgentIdentity(record.Agent)
	cloned.PIIEntities = cloneStringSlice(record.PIIEntities)
	cloned.HallucinationSpans = cloneStringSlice(record.HallucinationSpans)
	cloned.HallucinationSpanDetails = cloneHallucinationSpanDetails(record.HallucinationSpanDetails)
	cloned.ProviderCache = cloneProviderCacheAccounting(record.ProviderCache)
	cloned.PromptTokens = cloneIntPtr(record.PromptTokens)
	cloned.CachedPromptTokens = cloneIntPtr(record.CachedPromptTokens)
	cloned.CacheWriteTokens = cloneIntPtr(record.CacheWriteTokens)
	cloned.CompletionTokens = cloneIntPtr(record.CompletionTokens)
	cloned.TotalTokens = cloneIntPtr(record.TotalTokens)
	cloned.ActualCost = cloneFloat64Ptr(record.ActualCost)
	cloned.BaselineCost = cloneFloat64Ptr(record.BaselineCost)
	cloned.CostSavings = cloneFloat64Ptr(record.CostSavings)
	cloned.Currency = cloneStringPtr(record.Currency)
	cloned.BaselineModel = cloneStringPtr(record.BaselineModel)
	cloned.CostAccounting = cloneCostAccounting(record.CostAccounting)
	cloned.EndedAt = cloneTimePtr(record.EndedAt)
	return cloned
}

func cloneOutcomes(values []Outcome) []Outcome {
	if values == nil {
		return nil
	}
	cloned := make([]Outcome, len(values))
	copy(cloned, values)
	for i := range cloned {
		cloned[i].Metadata = cloneStringMap(values[i].Metadata)
	}
	return cloned
}

func cloneOutcome(value Outcome) Outcome {
	cloned := value
	cloned.Metadata = cloneStringMap(value.Metadata)
	return cloned
}

func cloneLearningDiagnostics(value *LearningDiagnostics) *LearningDiagnostics {
	if value == nil {
		return nil
	}
	b, err := json.Marshal(value)
	if err != nil {
		return nil
	}
	var cloned LearningDiagnostics
	if err := json.Unmarshal(b, &cloned); err != nil {
		return nil
	}
	return &cloned
}

func cloneRouteDiagnostics(value *RouteDiagnostics) *RouteDiagnostics {
	if value == nil {
		return nil
	}
	cloned := *value
	cloned.FusionQuorum = cloneFusionQuorumDiagnostics(value.FusionQuorum)
	cloned.SelectionTrace = value.SelectionTrace.Clone()
	cloned.Forecast = value.Forecast.Clone()
	cloned.Looper = cloneLooperDiagnostics(value.Looper)
	cloned.FinalAdmission = value.FinalAdmission.Clone()
	if value.PreparedDispatch != nil {
		receipt := *value.PreparedDispatch
		cloned.PreparedDispatch = &receipt
	}
	cloned.RequestDemandSnapshots = append([]RequestDemandSnapshot(nil), value.RequestDemandSnapshots...)
	cloned.PassedOver = append([]PassedOverCandidate(nil), value.PassedOver...)
	if value.HostedToolExecutor != nil {
		executor := *value.HostedToolExecutor
		cloned.HostedToolExecutor = &executor
	}
	cloned.UpstreamError = value.UpstreamError.clone()
	if value.Upstream != nil {
		upstream := *value.Upstream
		cloned.Upstream = &upstream
	}
	cloned.Annotations = cloneInterfaceMap(value.Annotations)
	cloned.SignalErrors = cloneStringMap(value.SignalErrors)
	cloned.SignalDeployments = cloneStringMap(value.SignalDeployments)
	cloned.SignalErrorDeployments = cloneStringMap(value.SignalErrorDeployments)
	cloned.AppliedUnknownPolicies = cloneStringMap(value.AppliedUnknownPolicies)
	cloned.SkippedQuestions = cloneStringMap(value.SkippedQuestions)
	cloned.StageTimings = value.StageTimings.clone()
	cloned.Retention = value.Retention.Clone()
	if value.DecisionRanking != nil {
		ranking := *value.DecisionRanking
		cloned.DecisionRanking = &ranking
	}
	return &cloned
}

func cloneLooperDiagnostics(value *LooperDiagnostics) *LooperDiagnostics {
	if value == nil {
		return nil
	}
	encoded, err := json.Marshal(value)
	if err != nil {
		return nil
	}
	var cloned LooperDiagnostics
	if err := json.Unmarshal(encoded, &cloned); err != nil {
		return nil
	}
	return &cloned
}

func cloneIntPtr(value *int) *int {
	if value == nil {
		return nil
	}
	cloned := *value
	return &cloned
}

func cloneFloat64Ptr(value *float64) *float64 {
	if value == nil {
		return nil
	}
	cloned := *value
	return &cloned
}

func cloneTimePtr(value *time.Time) *time.Time {
	if value == nil {
		return nil
	}
	cloned := *value
	return &cloned
}

func cloneStringPtr(value *string) *string {
	if value == nil {
		return nil
	}
	cloned := *value
	return &cloned
}

// Config holds common configuration options for all storage backends.
type Config struct {
	Backend           string // "memory", "redis", "postgres", "milvus", "qdrant"
	TTLSeconds        int    // Time-to-live for records (0 = no expiration)
	AsyncWrites       bool   // Enable asynchronous writes
	MaxBodyBytes      int    // Maximum bytes to store for request/response bodies
	MaxToolTraceBytes int    // Maximum bytes for each structured tool-trace field (0 = no limit)

	// Backend-specific configurations
	Redis    *RedisConfig
	Postgres *PostgresConfig
	Milvus   *MilvusConfig
	Qdrant   *QdrantConfig
}

// RedisConfig holds Redis-specific configuration.
type RedisConfig struct {
	Address  string `json:"address" yaml:"address"`
	DB       int    `json:"db" yaml:"db"`
	Password string `json:"password" yaml:"password"`
	// Optional TLS configuration
	UseTLS        bool   `json:"use_tls,omitempty" yaml:"use_tls,omitempty"`
	TLSSkipVerify bool   `json:"tls_skip_verify,omitempty" yaml:"tls_skip_verify,omitempty"`
	MaxRetries    int    `json:"max_retries,omitempty" yaml:"max_retries,omitempty"`
	PoolSize      int    `json:"pool_size,omitempty" yaml:"pool_size,omitempty"`
	KeyPrefix     string `json:"key_prefix,omitempty" yaml:"key_prefix,omitempty"`
}

// PostgresConfig is an alias for the shared postgres.Config type.
type PostgresConfig = postgres.Config

// MilvusConfig holds Milvus-specific configuration.
type MilvusConfig struct {
	Address        string `json:"address" yaml:"address"`
	Username       string `json:"username,omitempty" yaml:"username,omitempty"`
	Password       string `json:"password,omitempty" yaml:"password,omitempty"`
	CollectionName string `json:"collection_name,omitempty" yaml:"collection_name,omitempty"`
	// Milvus specific settings
	ConsistencyLevel string `json:"consistency_level,omitempty" yaml:"consistency_level,omitempty"` // Strong, Session, Bounded, Eventually
	ShardNum         int    `json:"shard_num,omitempty" yaml:"shard_num,omitempty"`
}

// QdrantConfig holds Qdrant-specific configuration for the replay store.
type QdrantConfig struct {
	Host           string `json:"host" yaml:"host"`
	Port           int    `json:"port,omitempty" yaml:"port,omitempty"`
	APIKey         string `json:"api_key,omitempty" yaml:"api_key,omitempty"`
	UseTLS         bool   `json:"use_tls,omitempty" yaml:"use_tls,omitempty"`
	CollectionName string `json:"collection_name,omitempty" yaml:"collection_name,omitempty"`
}

func cloneLabelDecision(value *tasks.LabelDecision) *tasks.LabelDecision {
	if value == nil {
		return nil
	}
	cloned := *value
	cloned.Categories = cloneStringSlice(value.Categories)
	if value.Score != nil {
		score := *value.Score
		cloned.Score = &score
	}
	if value.ScoreSemantics != nil {
		semantics := *value.ScoreSemantics
		semantics.Minimum = cloneFloat64Ptr(semantics.Minimum)
		semantics.Maximum = cloneFloat64Ptr(semantics.Maximum)
		cloned.ScoreSemantics = &semantics
	}
	return &cloned
}

// HallucinationScore records availability independently from numeric zero.
type HallucinationScore struct {
	Available bool   `json:"available"`
	Kind      string `json:"kind,omitempty"`
}

func applyHallucinationScore(record *Record, score []HallucinationScore) {
	record.HallucinationScoreAvailable = false
	record.HallucinationScoreKind = ""
	if len(score) > 0 {
		record.HallucinationScoreAvailable = score[0].Available
		record.HallucinationScoreKind = score[0].Kind
	}
}
