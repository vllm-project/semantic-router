// Package fallback provides bounded, protocol-safe upstream-error model fallback
// across hard-eligible candidates for LLM inference requests.
package fallback

import (
	"encoding/json"
	"errors"
	"fmt"
	"time"

	"gopkg.in/yaml.v2"
)

var (
	_ yaml.Unmarshaler = (*FallbackPolicy)(nil)
	_ yaml.Unmarshaler = (*CircuitBreakerConfig)(nil)
)

// Common error definitions for fallback boundaries.
var (
	ErrFallbackDisabled         = errors.New("fallback policy is disabled")
	ErrMaxAttemptsExceeded      = errors.New("maximum fallback attempts exceeded")
	ErrTotalDeadlineExceeded    = errors.New("total fallback deadline exceeded")
	ErrNoEligibleCandidates     = errors.New("no unvisited eligible fallback candidates remain")
	ErrResponseAlreadyCommitted = errors.New("cannot fallback: response has already been committed to client")
	ErrNonIdempotentSideEffects = errors.New("cannot fallback: request resulted in non-idempotent tool side-effects")
	ErrBodyNotReplayable        = errors.New("cannot fallback: request body cannot be replayed")
	ErrNonRetryableError        = errors.New("upstream outcome is not retryable")
	ErrCircuitOpen              = errors.New("all fallback candidate backends have open circuit breakers")
)

// TriggerClass categorizes the class of upstream error.
type TriggerClass string

const (
	TriggerClassNone          TriggerClass = "none"
	TriggerClassConnection    TriggerClass = "connection_error"
	TriggerClassTimeout       TriggerClass = "timeout"
	TriggerClass5xx           TriggerClass = "upstream_5xx"
	TriggerClassRateLimit     TriggerClass = "rate_limit"
	TriggerClassProtocolError TriggerClass = "protocol_error"
	// TriggerClassContextLength: the backend refused the prompt as longer
	// than its context window; only a wider window can serve it.
	TriggerClassContextLength TriggerClass = "context_length"
)

// FallbackPolicy defines the bounded execution parameters for cross-model fallback.
type FallbackPolicy struct {
	Version              int                  `json:"version,omitempty" yaml:"version,omitempty"`
	Enabled              bool                 `json:"enabled" yaml:"enabled"`
	MaxAttempts          int                  `json:"max_attempts,omitempty" yaml:"max_attempts,omitempty"`
	TotalTimeout         time.Duration        `json:"total_timeout,omitempty" yaml:"total_timeout,omitempty"`
	PerAttemptTimeout    time.Duration        `json:"per_attempt_timeout,omitempty" yaml:"per_attempt_timeout,omitempty"`
	RetryableStatusCodes []int                `json:"retryable_status_codes,omitempty" yaml:"retryable_status_codes,omitempty"`
	CircuitBreaker       CircuitBreakerConfig `json:"circuit_breaker,omitempty" yaml:"circuit_breaker,omitempty"`
	// ForwardRequestHeaders names the client request headers a fallback
	// attempt the Router sends itself copies, matched case-insensitively,
	// when the client sent them. The configuration loader refuses names that
	// can never be forwarded.
	ForwardRequestHeaders []string `json:"forward_request_headers,omitempty" yaml:"forward_request_headers,omitempty"`

	rawEnabled *bool
	// perUserCredentials marks backends that each request authenticates with
	// its own login (auth.credential: caller): their 401, 403 and 429 speak of
	// that person's login or plan, not of the backend.
	perUserCredentials bool
}

// ExplicitEnabled returns whether the enabled field was explicitly configured (tri-state).
// Returns nil if enabled was omitted during unmarshaling or unset.
func (p FallbackPolicy) ExplicitEnabled() *bool {
	if p.rawEnabled == nil {
		return nil
	}
	val := *p.rawEnabled
	return &val
}

// SetExplicitEnabled explicitly marks the enabled field as set to the given value,
// distinguishing an intentional false from an omitted/unset zero value.
func (p *FallbackPolicy) SetExplicitEnabled(enabled bool) {
	p.Enabled = enabled
	p.rawEnabled = &enabled
}

// WithExplicitEnabled returns a copy of FallbackPolicy with enabled explicitly marked.
func (p FallbackPolicy) WithExplicitEnabled(enabled bool) FallbackPolicy {
	p.SetExplicitEnabled(enabled)
	return p
}

func (p *FallbackPolicy) fromRaw(
	version int,
	enabled *bool,
	maxAttempts int,
	rawTotalTimeout any,
	rawPerAttemptTimeout any,
	retryableStatusCodes []int,
	cb CircuitBreakerConfig,
	forwardRequestHeaders []string,
) error {
	p.Version = version
	p.rawEnabled = enabled
	if enabled != nil {
		p.Enabled = *enabled
	}
	p.MaxAttempts = maxAttempts
	p.RetryableStatusCodes = retryableStatusCodes
	p.CircuitBreaker = cb
	p.ForwardRequestHeaders = forwardRequestHeaders

	totalTimeout, err := unmarshalDuration(rawTotalTimeout)
	if err != nil {
		return fmt.Errorf("invalid total_timeout: %w", err)
	}
	p.TotalTimeout = totalTimeout

	perAttemptTimeout, err := unmarshalDuration(rawPerAttemptTimeout)
	if err != nil {
		return fmt.Errorf("invalid per_attempt_timeout: %w", err)
	}
	p.PerAttemptTimeout = perAttemptTimeout
	return nil
}

// UnmarshalJSON supports both string duration format ("30s") and numeric nanoseconds,
// preserving tri-state presence for enabled.
func (p *FallbackPolicy) UnmarshalJSON(data []byte) error {
	type rawFallbackPolicy struct {
		Version               int                  `json:"version,omitempty"`
		Enabled               *bool                `json:"enabled,omitempty"`
		MaxAttempts           int                  `json:"max_attempts,omitempty"`
		TotalTimeout          any                  `json:"total_timeout,omitempty"`
		PerAttemptTimeout     any                  `json:"per_attempt_timeout,omitempty"`
		RetryableStatusCodes  []int                `json:"retryable_status_codes,omitempty"`
		CircuitBreaker        CircuitBreakerConfig `json:"circuit_breaker,omitempty"`
		ForwardRequestHeaders []string             `json:"forward_request_headers,omitempty"`
	}
	var raw rawFallbackPolicy
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	return p.fromRaw(raw.Version, raw.Enabled, raw.MaxAttempts, raw.TotalTimeout, raw.PerAttemptTimeout, raw.RetryableStatusCodes, raw.CircuitBreaker, raw.ForwardRequestHeaders)
}

// UnmarshalYAML supports both string duration format ("30s") and numeric nanoseconds,
// preserving tri-state presence for enabled to support recipe inheritance.
func (p *FallbackPolicy) UnmarshalYAML(unmarshal func(interface{}) error) error {
	type rawFallbackPolicy struct {
		Version               int                  `yaml:"version,omitempty"`
		Enabled               *bool                `yaml:"enabled,omitempty"`
		MaxAttempts           int                  `yaml:"max_attempts,omitempty"`
		TotalTimeout          any                  `yaml:"total_timeout,omitempty"`
		PerAttemptTimeout     any                  `yaml:"per_attempt_timeout,omitempty"`
		RetryableStatusCodes  []int                `yaml:"retryable_status_codes,omitempty"`
		CircuitBreaker        CircuitBreakerConfig `yaml:"circuit_breaker,omitempty"`
		ForwardRequestHeaders []string             `yaml:"forward_request_headers,omitempty"`
	}
	var raw rawFallbackPolicy
	if err := unmarshal(&raw); err != nil {
		return err
	}
	return p.fromRaw(raw.Version, raw.Enabled, raw.MaxAttempts, raw.TotalTimeout, raw.PerAttemptTimeout, raw.RetryableStatusCodes, raw.CircuitBreaker, raw.ForwardRequestHeaders)
}

// DefaultPolicy returns the canonical v1 fallback policy configuration.
// By default, fallback is disabled (Enabled: false) for safe rollout across deployments.
func DefaultPolicy() FallbackPolicy {
	p := FallbackPolicy{
		Version:           1,
		Enabled:           false,
		MaxAttempts:       3,
		TotalTimeout:      30 * time.Second,
		PerAttemptTimeout: 10 * time.Second,
		RetryableStatusCodes: []int{
			502, // Bad Gateway
			503, // Service Unavailable
			504, // Gateway Timeout
		},
		CircuitBreaker: DefaultCircuitBreakerConfig(),
	}
	p.SetExplicitEnabled(false)
	return p
}

// DefaultEnabledPolicy returns the default policy with Enabled set to true, useful for tests.
func DefaultEnabledPolicy() FallbackPolicy {
	p := DefaultPolicy()
	p.SetExplicitEnabled(true)
	return p
}

// Inherit returns a copy of FallbackPolicy with unconfigured fields inherited from base.
func (p FallbackPolicy) Inherit(base FallbackPolicy) FallbackPolicy {
	if p.Version == 0 {
		p.Version = base.Version
	}
	if p.rawEnabled != nil {
		p.Enabled = *p.rawEnabled
	} else if !p.Enabled {
		p.Enabled = base.Enabled
		if base.rawEnabled != nil {
			val := *base.rawEnabled
			p.rawEnabled = &val
		} else if base.Enabled {
			t := true
			p.rawEnabled = &t
		}
	}
	if p.MaxAttempts == 0 {
		p.MaxAttempts = base.MaxAttempts
	}
	if p.TotalTimeout == 0 {
		p.TotalTimeout = base.TotalTimeout
	}
	if p.PerAttemptTimeout == 0 {
		p.PerAttemptTimeout = base.PerAttemptTimeout
	}
	if len(p.RetryableStatusCodes) == 0 && len(base.RetryableStatusCodes) > 0 {
		p.RetryableStatusCodes = append([]int(nil), base.RetryableStatusCodes...)
	}
	if len(p.ForwardRequestHeaders) == 0 && len(base.ForwardRequestHeaders) > 0 {
		p.ForwardRequestHeaders = append([]string(nil), base.ForwardRequestHeaders...)
	}
	if p.CircuitBreaker.ConsecutiveFailures == 0 {
		p.CircuitBreaker.ConsecutiveFailures = base.CircuitBreaker.ConsecutiveFailures
	}
	if p.CircuitBreaker.CooldownPeriod == 0 {
		p.CircuitBreaker.CooldownPeriod = base.CircuitBreaker.CooldownPeriod
	}
	if p.CircuitBreaker.HalfOpenProbes == 0 {
		p.CircuitBreaker.HalfOpenProbes = base.CircuitBreaker.HalfOpenProbes
	}
	if p.CircuitBreaker.MinDistinctSessions == 0 {
		p.CircuitBreaker.MinDistinctSessions = base.CircuitBreaker.MinDistinctSessions
	}
	return p
}

// WithDefaults returns a copy of FallbackPolicy with unconfigured fields filled from defaults.
func (p FallbackPolicy) WithDefaults() FallbackPolicy {
	return p.Inherit(DefaultPolicy())
}

// Clone returns a deep copy of the FallbackPolicy.
func (p *FallbackPolicy) Clone() *FallbackPolicy {
	if p == nil {
		return nil
	}
	cp := *p
	if p.RetryableStatusCodes != nil {
		cp.RetryableStatusCodes = append([]int(nil), p.RetryableStatusCodes...)
	}
	if p.ForwardRequestHeaders != nil {
		cp.ForwardRequestHeaders = append([]string(nil), p.ForwardRequestHeaders...)
	}
	if p.rawEnabled != nil {
		val := *p.rawEnabled
		cp.rawEnabled = &val
	}
	return &cp
}

// Validate checks that the fallback policy contains valid, well-formed configuration values.
func (p FallbackPolicy) Validate() error {
	if p.Version < 0 || (p.Version > 0 && p.Version != 1) {
		return fmt.Errorf("unsupported fallback policy version %d: version 1 is required", p.Version)
	}
	if p.Enabled {
		if p.MaxAttempts < 1 {
			return fmt.Errorf("fallback max_attempts must be >= 1 when enabled, got %d", p.MaxAttempts)
		}
	} else {
		if p.MaxAttempts < 0 {
			return fmt.Errorf("fallback max_attempts cannot be negative, got %d", p.MaxAttempts)
		}
	}
	if p.TotalTimeout < 0 {
		return fmt.Errorf("fallback total_timeout cannot be negative, got %v", p.TotalTimeout)
	}
	if p.PerAttemptTimeout < 0 {
		return fmt.Errorf("fallback per_attempt_timeout cannot be negative, got %v", p.PerAttemptTimeout)
	}
	if p.TotalTimeout > 0 && p.PerAttemptTimeout > 0 && p.PerAttemptTimeout > p.TotalTimeout {
		return fmt.Errorf("fallback per_attempt_timeout (%v) cannot exceed total_timeout (%v)", p.PerAttemptTimeout, p.TotalTimeout)
	}
	for _, code := range p.RetryableStatusCodes {
		if code < 100 || code > 599 {
			return fmt.Errorf("invalid retryable status code %d: must be between 100 and 599", code)
		}
	}
	if err := p.CircuitBreaker.Validate(); err != nil {
		return fmt.Errorf("circuit_breaker: %w", err)
	}
	return nil
}

// CircuitBreakerConfig controls per-backend backoff to avoid hammering flapping backends.
type CircuitBreakerConfig struct {
	ConsecutiveFailures int           `json:"consecutive_failures,omitempty" yaml:"consecutive_failures,omitempty"`
	CooldownPeriod      time.Duration `json:"cooldown_period,omitempty" yaml:"cooldown_period,omitempty"`
	HalfOpenProbes      int           `json:"half_open_probes,omitempty" yaml:"half_open_probes,omitempty"`
	// MinDistinctSessions opens a backend's breaker only when its streak of
	// failures came from at least this many sessions (a request without one
	// counts as its own). A session that fails alone is backed off from that
	// backend by itself, so one session repeating a request every backend
	// refuses cannot take the backend away from the others. 1 opens the
	// breaker on the streak alone. 0, like a field left out, keeps the value
	// of the layer below; when no layer sets it, the default is 2.
	MinDistinctSessions int `json:"min_distinct_sessions,omitempty" yaml:"min_distinct_sessions,omitempty"`
}

// UnmarshalJSON supports both string duration format ("30s") and numeric nanoseconds.
func (cb *CircuitBreakerConfig) UnmarshalJSON(data []byte) error {
	type rawCircuitBreakerConfig struct {
		ConsecutiveFailures int `json:"consecutive_failures,omitempty"`
		CooldownPeriod      any `json:"cooldown_period,omitempty"`
		HalfOpenProbes      int `json:"half_open_probes,omitempty"`
		MinDistinctSessions int `json:"min_distinct_sessions,omitempty"`
	}
	var raw rawCircuitBreakerConfig
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	cb.ConsecutiveFailures = raw.ConsecutiveFailures
	cb.HalfOpenProbes = raw.HalfOpenProbes
	cb.MinDistinctSessions = raw.MinDistinctSessions
	cooldown, err := unmarshalDuration(raw.CooldownPeriod)
	if err != nil {
		return fmt.Errorf("invalid cooldown_period: %w", err)
	}
	cb.CooldownPeriod = cooldown
	return nil
}

// UnmarshalYAML supports both string duration format ("30s") and numeric nanoseconds.
func (cb *CircuitBreakerConfig) UnmarshalYAML(unmarshal func(interface{}) error) error {
	type rawCircuitBreakerConfig struct {
		ConsecutiveFailures int `yaml:"consecutive_failures,omitempty"`
		CooldownPeriod      any `yaml:"cooldown_period,omitempty"`
		HalfOpenProbes      int `yaml:"half_open_probes,omitempty"`
		MinDistinctSessions int `yaml:"min_distinct_sessions,omitempty"`
	}
	var raw rawCircuitBreakerConfig
	if err := unmarshal(&raw); err != nil {
		return err
	}
	cb.ConsecutiveFailures = raw.ConsecutiveFailures
	cb.HalfOpenProbes = raw.HalfOpenProbes
	cb.MinDistinctSessions = raw.MinDistinctSessions
	cooldown, err := unmarshalDuration(raw.CooldownPeriod)
	if err != nil {
		return fmt.Errorf("invalid cooldown_period: %w", err)
	}
	cb.CooldownPeriod = cooldown
	return nil
}

// Validate checks that the circuit breaker configuration contains valid parameters.
func (cb CircuitBreakerConfig) Validate() error {
	if cb.ConsecutiveFailures < 0 {
		return fmt.Errorf("consecutive_failures cannot be negative, got %d", cb.ConsecutiveFailures)
	}
	if cb.CooldownPeriod < 0 {
		return fmt.Errorf("cooldown_period cannot be negative, got %v", cb.CooldownPeriod)
	}
	if cb.HalfOpenProbes < 0 {
		return fmt.Errorf("half_open_probes cannot be negative, got %d", cb.HalfOpenProbes)
	}
	if cb.MinDistinctSessions < 0 {
		return fmt.Errorf("min_distinct_sessions cannot be negative, got %d", cb.MinDistinctSessions)
	}
	return nil
}

// DefaultCircuitBreakerConfig returns the default circuit breaker settings.
func DefaultCircuitBreakerConfig() CircuitBreakerConfig {
	return CircuitBreakerConfig{
		ConsecutiveFailures: 3,
		CooldownPeriod:      30 * time.Second,
		HalfOpenProbes:      1,
		MinDistinctSessions: 2,
	}
}

func unmarshalDuration(v any) (time.Duration, error) {
	switch val := v.(type) {
	case string:
		if val == "" {
			return 0, nil
		}
		return time.ParseDuration(val)
	case float64:
		return time.Duration(val), nil
	case int64:
		return time.Duration(val), nil
	case int:
		return time.Duration(val), nil
	case nil:
		return 0, nil
	default:
		return 0, fmt.Errorf("cannot parse %T as duration", v)
	}
}

// CommitState tracks the safety boundaries of an in-flight request.
type CommitState struct {
	// ResponseCommitted is true when headers or response bytes have already been sent to client.
	ResponseCommitted bool

	// HasNonIdempotentSideEffects is true when upstream executed non-idempotent tool calls.
	HasNonIdempotentSideEffects bool

	// BodyReplayable is true when the neutral request body is buffered and available for replay.
	BodyReplayable bool
}

// AttemptOutcome records the detailed execution result of one model attempt.
type AttemptOutcome struct {
	AttemptID         string        `json:"attempt_id"`
	Ordinal           int           `json:"ordinal"`
	Model             string        `json:"model"`
	Backend           string        `json:"backend"`
	ProviderRequestID string        `json:"provider_request_id,omitempty"`
	StatusCode        int           `json:"status_code"`
	Error             error         `json:"-"`
	ErrorMessage      string        `json:"error,omitempty"`
	TriggerClass      TriggerClass  `json:"trigger_class,omitempty"`
	Retryable         bool          `json:"retryable"`
	Duration          time.Duration `json:"duration_ns"`
	PromptTokens      int           `json:"prompt_tokens"`
	CompletionTokens  int           `json:"completion_tokens"`
	TotalTokens       int           `json:"total_tokens"`
	// Cost is what the attempt's call cost in Currency, as Replay records a
	// call's cost: what its gateway billed, or its usage at the model's
	// rates, as CostSource says (billed or priced). A zero is kept; nil when
	// neither is known. Only the attempt whose answer the Router settled has
	// one, the request's own cost, even when a guard then refused that answer
	// or its stream was cut short; the failed attempts before it keep their
	// cost out of the request's.
	Cost       *float64 `json:"cost,omitempty"`
	Currency   string   `json:"currency,omitempty"`
	CostSource string   `json:"cost_source,omitempty"`
	// ReportedCharge is what the attempt's gateway reported it charged in a
	// unit of its own, ReportedChargeUnit, such as OpenRouter's credits; nil
	// when it reported none. It is never summed with Cost.
	ReportedCharge     *float64 `json:"reported_charge,omitempty"`
	ReportedChargeUnit string   `json:"reported_charge_unit,omitempty"`
	Discarded          bool     `json:"discarded"`
	// ContextLengthExceeded marks a backend's refusal of the prompt as longer
	// than its window. Such a client error may still fall back, to a
	// candidate with a wider window.
	ContextLengthExceeded bool `json:"context_length_exceeded,omitempty"`
	// EscalationFailure marks a failed answer to a request that moved up its
	// ladder: a server error, or an error reply with an empty body. It falls
	// back to the rest of the target rung even when the policy does not list
	// its status.
	EscalationFailure bool `json:"escalation_failure,omitempty"`
	// ForwardedHeaders names the client request headers an attempt the
	// Router sent itself copied (forward_request_headers); never their values.
	ForwardedHeaders []string `json:"forwarded_headers,omitempty"`
	// LocalReply means the gateway supplied the status before any backend answered.
	LocalReply bool `json:"-"`
	// SuccessCounted means the circuit breaker already counted the backend's
	// answer, so evaluating the attempt again does not.
	SuccessCounted bool `json:"-"`
	// RetrySameModel marks the second call of the chain's first model and
	// publisher, sent after that model failed before any answer byte.
	RetrySameModel bool `json:"retry_same_model,omitempty"`
	// Publisher is the publisher of the model card that served the attempt,
	// an adapter's base model's; empty when the card names none.
	Publisher string `json:"publisher,omitempty"`
}

// TokenUsageSummary groups billable vs discarded token counts across attempts.
type TokenUsageSummary struct {
	BillablePromptTokens      int `json:"billable_prompt_tokens"`
	BillableCompletionTokens  int `json:"billable_completion_tokens"`
	BillableTotalTokens       int `json:"billable_total_tokens"`
	DiscardedPromptTokens     int `json:"discarded_prompt_tokens"`
	DiscardedCompletionTokens int `json:"discarded_completion_tokens"`
	DiscardedTotalTokens      int `json:"discarded_total_tokens"`
}

// ExecutionRecord tracks the entire lifecycle of a request across all its attempts.
type ExecutionRecord struct {
	RequestID      string            `json:"request_id"`
	SessionID      string            `json:"session_id,omitempty"`
	ConversationID string            `json:"conversation_id,omitempty"`
	DecisionName   string            `json:"decision_name,omitempty"`
	InitialModel   string            `json:"initial_model"`
	SelectedModel  string            `json:"selected_model,omitempty"`
	Attempts       []AttemptOutcome  `json:"attempts"`
	StartTime      time.Time         `json:"start_time"`
	TotalDuration  time.Duration     `json:"total_duration_ns"`
	FinalStatus    string            `json:"final_status"`
	UsageSummary   TokenUsageSummary `json:"usage_summary"`
	VisitedModels  []string          `json:"visited_models"`
	// Skipped lists the visited candidates dropped before their call, each
	// with why it could not be prepared.
	Skipped []SkippedCandidate `json:"skipped,omitempty"`

	// SessionKey is what the circuit breaker tells the request's session apart
	// by: two users who send the same SessionID have a key each.
	SessionKey string `json:"-"`

	// circuitTokens ties a backend admitted by the circuit breaker to the
	// attempt that must report its outcome. It is not serialized.
	circuitTokens map[string]uint64
}

// circuitOpen is why a chain passes over a candidate whose backend's breaker,
// or the session's own backoff from it, is open, and the status of a chain
// that found no other candidate.
const circuitOpen = "circuit_open"

// noteSkipped lists model in Skipped once, with why the chain passed it over
// before any call.
func (e *ExecutionRecord) noteSkipped(model, reason string) {
	for _, skipped := range e.Skipped {
		if skipped.Model == model && skipped.Reason == reason {
			return
		}
	}
	e.Skipped = append(e.Skipped, SkippedCandidate{Model: model, Reason: reason})
}

// setCircuitToken records the admission token for a backend selected for an
// attempt. A zero token means the breaker admitted the attempt while closed and
// does not need an outcome identity.
func (e *ExecutionRecord) setCircuitToken(backend string, token uint64) {
	if e == nil || backend == "" || token == 0 {
		return
	}
	if e.circuitTokens == nil {
		e.circuitTokens = make(map[string]uint64)
	}
	e.circuitTokens[backend] = token
}

// takeCircuitToken returns and clears the admission token for a backend.
func (e *ExecutionRecord) takeCircuitToken(backend string) uint64 {
	if e == nil || backend == "" || e.circuitTokens == nil {
		return 0
	}
	token := e.circuitTokens[backend]
	delete(e.circuitTokens, backend)
	return token
}

// candidateAttempts is how many of the record's attempts max_attempts
// counts: every call but the routed model's same-model retry.
func (exec *ExecutionRecord) candidateAttempts() int {
	count := 0
	for _, attempt := range exec.Attempts {
		if !attempt.RetrySameModel {
			count++
		}
	}
	return count
}

// SkippedCandidate is a fallback candidate the Router dropped before calling
// it. Reason is a stable code: the protocol error's code when preparation
// failed on the request, else the class of the failure.
type SkippedCandidate struct {
	Model        string `json:"model"`
	Reason       string `json:"reason"`
	ErrorMessage string `json:"error,omitempty"`
}

// ForPerUserCredentials returns the policy for backends that each request
// authenticates with its own login: one person's refused login or spent plan
// never trips the circuit breaker the other requests share.
func (p FallbackPolicy) ForPerUserCredentials() FallbackPolicy {
	p.perUserCredentials = true
	return p
}
