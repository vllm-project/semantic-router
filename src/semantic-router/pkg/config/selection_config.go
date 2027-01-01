package config

import (
	"strings"
	"time"
)

// ModelSelectionConfig turns on the decisions' selection algorithms; each
// decision's algorithm block configures its own.
type ModelSelectionConfig struct {
	// Enabled indicates if model selection is enabled.
	Enabled bool `yaml:"enabled,omitempty"`

	// LookupTables configures persisted lookup tables for session-aware routing.
	LookupTables LookupTableConfig `yaml:"-"`
}

// LookupTableConfig configures session-routing lookup tables that replace
// hardcoded constants with data-driven values.
type LookupTableConfig struct {
	// Enabled activates lookup table resolution during model selection.
	Enabled bool `yaml:"enabled,omitempty"`

	// StoragePath is the path to the JSON file used for persistence.
	// When empty, an in-memory backend is used (data lost on restart).
	StoragePath string `yaml:"storage_path,omitempty"`

	// AutoSaveInterval is the interval at which dirty entries are flushed to
	// disk (e.g. "5m"). Requires StoragePath to be set.
	AutoSaveInterval string `yaml:"auto_save_interval,omitempty"`

	// PopulateFromReplay enables automatic derivation of lookup table entries
	// from router replay records. Requires a replay store to be configured.
	PopulateFromReplay bool `yaml:"populate_from_replay,omitempty"`

	// PopulateInterval is how often to re-derive entries from the replay store
	// (e.g. "15m"). When empty, entries are only derived once at startup.
	// Requires PopulateFromReplay to be true.
	PopulateInterval string `yaml:"populate_interval,omitempty"`

	// QualityGaps are manual overrides for quality_gap entries.
	// Override values take precedence over replay-derived values.
	QualityGaps []QualityGapOverride `yaml:"quality_gaps,omitempty"`

	// HandoffPenalties are manual overrides for handoff_penalty entries.
	HandoffPenalties []HandoffPenaltyOverride `yaml:"handoff_penalties,omitempty"`

	// RemainingTurnPriors are manual overrides for remaining_turn_prior entries.
	RemainingTurnPriors []RemainingTurnPriorOverride `yaml:"remaining_turn_priors,omitempty"`
}

// QualityGapOverride manually sets a quality_gap entry.
type QualityGapOverride struct {
	TaskFamily     string  `yaml:"task_family"`
	CurrentModel   string  `yaml:"current_model"`
	CandidateModel string  `yaml:"candidate_model"`
	Value          float64 `yaml:"value"`
}

// HandoffPenaltyOverride manually sets a handoff_penalty entry.
type HandoffPenaltyOverride struct {
	FromModel string  `yaml:"from_model"`
	ToModel   string  `yaml:"to_model"`
	Value     float64 `yaml:"value"`
}

// RemainingTurnPriorOverride manually sets a remaining_turn_prior entry.
type RemainingTurnPriorOverride struct {
	IntentOrDomain string  `yaml:"intent_or_domain"`
	Value          float64 `yaml:"value"`
}

// MultiFactorSelectionConfig configures the multi_factor selector, which
// compares quality/latency/cost/load with a weighted or ordered objective.
type MultiFactorSelectionConfig struct {
	// RuntimeMetrics supplies fleet-wide load and availability. Omission keeps
	// the in-process signal sources. Quality and pricing keep their own evidence.
	RuntimeMetrics *RuntimeMetricsConfig       `yaml:"runtime_metrics,omitempty" jsonschema:"nullable"`
	Objective      *MultiFactorObjectiveConfig `yaml:"objective,omitempty"`
	Weights        *MultiFactorWeightsConfig   `yaml:"weights,omitempty"`
	SLO            *MultiFactorSLOConfig       `yaml:"slo,omitempty"`
	Quality        *QualityEvidenceConfig      `yaml:"quality,omitempty"`
	// Estimates asks, per request, how likely each candidate is to answer
	// correctly and how long its answer will be. Omitted, nothing is asked.
	Estimates *MultiFactorEstimatesConfig `yaml:"estimates,omitempty"`

	// ExpectedOutputTokens is a cost forecast, not a generation limit.
	ExpectedOutputTokens *int `yaml:"expected_output_tokens,omitempty" jsonschema:"minimum=1"`

	// LatencyPercentile selects which percentile (e.g. 95) is read from
	// pkg/latency when computing the latency signal. Defaults to 95.
	LatencyPercentile int `yaml:"latency_percentile,omitempty"`
	// LatencyMetric compares one consistent measurement across candidates.
	// Omission preserves the legacy TPOT-then-TTFT fallback.
	LatencyMetric string `yaml:"latency_metric,omitempty"`

	// OnNoCandidates controls behavior when SLO filtering removes every
	// candidate. Valid values: "cheapest" (default), "first", "fail".
	OnNoCandidates string `yaml:"on_no_candidates,omitempty"`
}

// RuntimeMetricsConfig identifies one backend observation adapter. Credentials
// are read from an environment variable, never serialized in configuration.
type RuntimeMetricsConfig struct {
	// Optional, explicitly model-scoped Program scheduler owners for analysis.
	SchedulingEndpoints map[string]string `yaml:"scheduling_endpoints,omitempty"`
	// ModelIDs maps configured aliases to exact IDs served by this source.
	ModelIDs map[string]string `yaml:"model_ids,omitempty"`
	// AdditionalEndpoints lists extra vLLM Router control-plane base URLs when
	// SR sits in front of multiple unmodified vLLM Router replicas.
	AdditionalEndpoints []string `yaml:"additional_endpoints,omitempty"`
	// PrometheusEndpoints lists explicit router Prometheus /metrics URLs. When
	// empty and ScrapePrometheus is enabled, Endpoint/metrics is used.
	PrometheusEndpoints []string `yaml:"prometheus_endpoints,omitempty"`
	// WorkerPrometheusURLs maps served model IDs to optional direct vLLM worker
	// Prometheus URLs when operators explicitly opt in to worker scraping.
	WorkerPrometheusURLs map[string][]string `yaml:"worker_prometheus_urls,omitempty"`
	Type                 string              `yaml:"type" jsonschema:"enum=vllm_router"`
	Endpoint             string              `yaml:"endpoint"`
	BearerTokenEnv       string              `yaml:"bearer_token_env,omitempty"`
	TimeoutMillis        int                 `yaml:"timeout_millis,omitempty" jsonschema:"minimum=1,maximum=60000"`
	RefreshMillis        int                 `yaml:"refresh_millis,omitempty" jsonschema:"minimum=1,maximum=60000"`
	// OnError defaults to fail. local explicitly permits in-process fallback
	// when a fleet observation is unavailable; unhealthy models never fall back.
	OnError string `yaml:"on_error,omitempty" jsonschema:"enum=fail,enum=local"`
	// RouterPolicy names the downstream vLLM Router worker policy (for example
	// cache_aware, consistent_hash, power_of_two, round_robin, random, bucket).
	RouterPolicy string `yaml:"router_policy,omitempty"`
	// ScrapeLoads enables scraping GET /get_loads from vLLM Router.
	ScrapeLoads *bool `yaml:"scrape_loads,omitempty"`
	// ScrapePrometheus enables scraping Prometheus /metrics from vLLM Router.
	ScrapePrometheus *bool `yaml:"scrape_prometheus,omitempty"`
	// ScrapeWorkerMetrics enables optional direct scraping of worker /metrics.
	ScrapeWorkerMetrics bool `yaml:"scrape_worker_metrics,omitempty"`
	// FeedbackEnabled enables SR data-path execution feedback calibration.
	FeedbackEnabled *bool `yaml:"feedback_enabled,omitempty"`
	// SessionAffinityHeader overrides the session affinity header sent to vLLM Router.
	SessionAffinityHeader string `yaml:"session_affinity_header,omitempty"`
	// PrefixHashHeader overrides the prefix hash header sent to vLLM Router.
	PrefixHashHeader string `yaml:"prefix_hash_header,omitempty"`
	// EmitAffinityHeaders controls whether SR emits policy-compatible affinity headers.
	EmitAffinityHeaders *bool `yaml:"emit_affinity_headers,omitempty"`
}

// QualityEvidenceConfig selects the versioned catalog index used as the
// multi_factor quality signal. Capability indices and the overall index share
// this contract, so a decision can be capability-aware without inventing a
// partial overall score.
type QualityEvidenceConfig struct {
	Index       string   `yaml:"index"`
	OnMissing   string   `yaml:"on_missing,omitempty"`
	MinCoverage float64  `yaml:"min_coverage,omitempty"`
	MinScore    *float64 `yaml:"min_score,omitempty"`
}

const (
	QualityEvidenceOnMissingExclude = "exclude"
	QualityEvidenceOnMissingDisable = "disable_quality"

	MultiFactorObjectiveWeighted      = "weighted"
	MultiFactorObjectiveLexicographic = "lexicographic"
	// MultiFactorObjectiveUtility chooses the candidate with the highest
	// value_per_success * success_probability - estimated_cost. It reads the
	// candidate estimates, so it needs them.
	MultiFactorObjectiveUtility = "utility"

	MultiFactorFactorQuality = "quality"
	MultiFactorFactorLatency = "latency"
	MultiFactorFactorCost    = "cost"
	MultiFactorFactorLoad    = "load"
)

const (
	// MultiFactorEstimatesModeObserve records the candidate estimates, and the
	// candidate the objective would choose with them, in Router Replay's
	// selection_trace, and leaves the selection unchanged.
	MultiFactorEstimatesModeObserve = "observe"
	// MultiFactorEstimatesModeApply lets the objective choose with the
	// estimates: estimated success probability as quality, estimated request
	// cost as cost, and the estimated cost ceiling. Experimental.
	MultiFactorEstimatesModeApply = "apply"
)

// MultiFactorEstimatesConfig turns on per-request candidate estimates: one
// System One call asks the candidate_success and output_length presets about
// each candidate within the SLO ceilings, one state per candidate, so a
// candidate's estimate never depends on the others. Without a Deployment the
// decision model answers. A missing or late answer marks that candidate's
// estimate unavailable without failing the request. In apply mode, a
// selection that lacks an estimate it reads is made as without estimates.
type MultiFactorEstimatesConfig struct {
	Mode       string `yaml:"mode" jsonschema:"required,enum=observe,enum=apply"`
	Deployment string `yaml:"deployment,omitempty"`
	TimeoutMs  int    `yaml:"timeout_ms,omitempty"`
}

// EffectiveTimeout is the estimate call's deadline.
func (c MultiFactorEstimatesConfig) EffectiveTimeout() time.Duration {
	return systemOneTimeout(c.TimeoutMs)
}

// MultiFactorEstimates returns the candidate estimates a multi_factor
// algorithm turns on, nil when it turns none on.
func (a *AlgorithmConfig) MultiFactorEstimates() *MultiFactorEstimatesConfig {
	if a == nil || a.MultiFactor == nil || !strings.EqualFold(strings.TrimSpace(a.Type), DecisionAlgorithmMultiFactor) {
		return nil
	}
	return a.MultiFactor.Estimates
}

// MultiFactorObjectiveConfig chooses how factor utilities are compared. The
// weighted strategy uses Weights. Lexicographic compares priorities in order,
// retaining candidates within each relative tolerance before considering the
// next factor. Utility compares ValuePerSuccess * success_probability -
// estimated_cost over the candidate estimates; when the estimates do not
// choose, it compares the candidates with Weights.
type MultiFactorObjectiveConfig struct {
	Strategy   string                      `yaml:"strategy,omitempty"`
	Priorities []MultiFactorPriorityConfig `yaml:"priorities,omitempty"`
	// ValuePerSuccess is the utility objective's value of one correct
	// answer, in the candidates' pricing currency.
	ValuePerSuccess float64 `yaml:"value_per_success,omitempty"`
}

// MultiFactorPriorityConfig is one lexicographic comparison step. Tolerance is
// the allowed relative gap from the best observed value (0.02 means 2%).
type MultiFactorPriorityConfig struct {
	Factor    string  `yaml:"factor"`
	Tolerance float64 `yaml:"tolerance,omitempty"`
}

// MultiFactorWeightsConfig holds per-signal weights for the multi_factor
// scoring formula score = w_q*quality + w_l*latency + w_c*cost + w_L*load.
// kv_pressure, headroom, queue and cache_affinity read the runtime metrics
// adapter's capacity evidence. They default to 0, which preserves existing
// behavior, and only score when every candidate has a fresh observation.
type MultiFactorWeightsConfig struct {
	Quality       float64 `yaml:"quality,omitempty"`
	Latency       float64 `yaml:"latency,omitempty"`
	Cost          float64 `yaml:"cost,omitempty"`
	Load          float64 `yaml:"load,omitempty"`
	KVPressure    float64 `yaml:"kv_pressure,omitempty"`
	Headroom      float64 `yaml:"headroom,omitempty"`
	Queue         float64 `yaml:"queue,omitempty"`
	CacheAffinity float64 `yaml:"cache_affinity,omitempty"`
}

// MultiFactorSLOConfig sets hard ceilings that prune candidates before
// scoring. A zero value means "no ceiling" for that dimension.
type MultiFactorSLOConfig struct {
	MaxTPOTMs    float64 `yaml:"max_tpot_ms,omitempty"`
	MaxTTFTMs    float64 `yaml:"max_ttft_ms,omitempty"`
	MaxCostPer1M float64 `yaml:"max_cost_per_1m,omitempty"`
	MaxInflight  int     `yaml:"max_inflight,omitempty"`
	// MaxEstimatedCost removes candidates whose estimated request cost, from
	// the candidate estimates, exceeds it. It reads the estimates, so it
	// needs them, and holds only when they choose the selection.
	MaxEstimatedCost float64 `yaml:"max_estimated_cost,omitempty"`
}
