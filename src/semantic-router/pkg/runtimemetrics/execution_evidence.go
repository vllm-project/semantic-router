package runtimemetrics

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"time"
)

// Provenance identifies the upstream or local surface that produced an
// execution-evidence field. Selection and replay never conflate upstream
// control-plane facts, Prometheus metrics, SR-local estimates, and response
// feedback.
type Provenance string

const (
	ProvenanceWorkers               Provenance = "vllm_router_workers"
	ProvenanceGetLoads              Provenance = "vllm_router_get_loads"
	ProvenanceRouterPrometheus      Provenance = "vllm_router_prometheus"
	ProvenanceWorkerPrometheus      Provenance = "vllm_worker_prometheus"
	ProvenanceSchedulingDiagnostics Provenance = "vllm_router_scheduling_diagnostics"
	ProvenanceSRLocalEstimate       Provenance = "sr_local_estimate"
	ProvenanceSRDataPathFeedback    Provenance = "sr_data_path_feedback"
	ProvenanceConfigDeclaration     Provenance = "config_declaration"
)

// SupportState classifies the availability and freshness of an evidence surface
// or derived field. Unknown and stale states must never be coerced into zero
// load, zero latency, or healthy status.
type SupportState string

const (
	SupportAvailable        SupportState = "available"
	SupportStale            SupportState = "stale"
	SupportUnavailable      SupportState = "unavailable"
	SupportUnsupported      SupportState = "unsupported"
	SupportDisabledByConfig SupportState = "disabled_by_config"
	SupportInvalid          SupportState = "invalid"
)

// IsUsable reports whether the support state carries fresh, valid evidence.
func (s SupportState) IsUsable() bool {
	return s == SupportAvailable
}

// CircuitState represents the circuit breaker state of a worker or pool.
type CircuitState string

const (
	CircuitStateUnknown  CircuitState = "unknown"
	CircuitStateClosed   CircuitState = "closed"
	CircuitStateHalfOpen CircuitState = "half_open"
	CircuitStateOpen     CircuitState = "open"
)

// WorkerType classifies a worker's execution role inside a vLLM Router pool.
type WorkerType string

const (
	WorkerTypeRegular WorkerType = "regular"
	WorkerTypePrefill WorkerType = "prefill"
	WorkerTypeDecode  WorkerType = "decode"
	WorkerTypeUnknown WorkerType = "unknown"
)

// ConnectionMode identifies the transport protocol between vLLM Router and worker.
type ConnectionMode string

const (
	ConnectionModeHTTP    ConnectionMode = "http"
	ConnectionModeGRPC    ConnectionMode = "grpc"
	ConnectionModeUnknown ConnectionMode = "unknown"
)

// FieldProvenance records the origin, support state, timestamp, age, and
// confidence of one normalized evidence field or surface.
type FieldProvenance struct {
	Source         Provenance   `json:"source"`
	State          SupportState `json:"state"`
	ObservedAt     *time.Time   `json:"observed_at,omitempty"`
	AgeSeconds     *float64     `json:"age_seconds,omitempty"`
	StaleThreshold float64      `json:"stale_threshold_seconds,omitempty"`
	Confidence     *float64     `json:"confidence,omitempty"`
	Reason         string       `json:"reason,omitempty"`
}

// FreshAt evaluates whether the provenance record is usable at now against maxAge.
func (p FieldProvenance) FreshAt(now time.Time, maxAge time.Duration) FieldProvenance {
	out := p
	if out.ObservedAt == nil || out.ObservedAt.IsZero() {
		if out.State == SupportAvailable {
			out.State = SupportUnavailable
			out.Reason = "missing_observed_at"
		}
		return out
	}
	age := math.Max(now.Sub(*out.ObservedAt).Seconds(), 0)
	out.AgeSeconds = &age
	if maxAge > 0 {
		out.StaleThreshold = maxAge.Seconds()
		if age > maxAge.Seconds() && out.State == SupportAvailable {
			out.State = SupportStale
			out.Reason = "observation_expired"
		}
	}
	return out
}

// Clone returns a deep copy of FieldProvenance.
func (p FieldProvenance) Clone() FieldProvenance {
	out := p
	if p.ObservedAt != nil {
		t := *p.ObservedAt
		out.ObservedAt = &t
	}
	if p.AgeSeconds != nil {
		v := *p.AgeSeconds
		out.AgeSeconds = &v
	}
	if p.Confidence != nil {
		v := *p.Confidence
		out.Confidence = &v
	}
	return out
}

// HistogramSummary captures exact quantiles and sample/rate summaries computed
// from cumulative Prometheus histogram buckets or rolling observations.
type HistogramSummary struct {
	SampleCount uint64   `json:"sample_count"`
	SampleRate  *float64 `json:"sample_rate_per_second,omitempty"`
	Mean        *float64 `json:"mean,omitempty"`
	P50         *float64 `json:"p50,omitempty"`
	P90         *float64 `json:"p90,omitempty"`
	P95         *float64 `json:"p95,omitempty"`
	P99         *float64 `json:"p99,omitempty"`
	CounterReset bool    `json:"counter_reset,omitempty"`
}

// Clone returns a deep copy of HistogramSummary.
func (h *HistogramSummary) Clone() *HistogramSummary {
	if h == nil {
		return nil
	}
	out := *h
	out.SampleRate = cloneFloat64Ptr(h.SampleRate)
	out.Mean = cloneFloat64Ptr(h.Mean)
	out.P50 = cloneFloat64Ptr(h.P50)
	out.P90 = cloneFloat64Ptr(h.P90)
	out.P95 = cloneFloat64Ptr(h.P95)
	out.P99 = cloneFloat64Ptr(h.P99)
	return &out
}

// Valid reports whether the HistogramSummary carries at least one sample and
// non-negative finite quantiles.
func (h *HistogramSummary) Valid() bool {
	if h == nil || h.SampleCount == 0 {
		return false
	}
	for _, q := range []*float64{h.Mean, h.P50, h.P90, h.P95, h.P99} {
		if q != nil && (math.IsNaN(*q) || math.IsInf(*q, 0) || *q < 0) {
			return false
		}
	}
	return true
}

// WorkerEvidence captures normalized per-worker execution state across
// GET /workers, GET /get_loads, router Prometheus metrics, and optional worker
// Prometheus metrics without leaking vendor wire field names.
type WorkerEvidence struct {
	WorkerID            string            `json:"worker_id"`
	URL                 string            `json:"url"`
	ModelID             string            `json:"model_id"`
	WorkerType          WorkerType        `json:"worker_type"`
	ConnectionMode      ConnectionMode    `json:"connection_mode,omitempty"`
	Healthy             *bool             `json:"healthy,omitempty"`
	AcceptingNewWork    bool              `json:"accepting_new_work"`
	Draining            bool              `json:"draining,omitempty"`
	CircuitState        CircuitState      `json:"circuit_state,omitempty"`
	Priority            *int              `json:"priority,omitempty"`
	CostFactor          *float64          `json:"cost_factor,omitempty"`
	ActiveLoad          *int              `json:"active_load,omitempty"`
	RunningRequests     *uint64           `json:"running_requests,omitempty"`
	WaitingRequests     *uint64           `json:"waiting_requests,omitempty"`
	SwappedRequests     *uint64           `json:"swapped_requests,omitempty"`
	KVCacheUsageRatio   *float64          `json:"kv_cache_usage_ratio,omitempty"`
	PrefixCacheHitRatio *float64          `json:"prefix_cache_hit_ratio,omitempty"`
	PromptTokenRate     *float64          `json:"prompt_token_rate_per_second,omitempty"`
	GenerationTokenRate *float64          `json:"generation_token_rate_per_second,omitempty"`
	RequestRate         *float64          `json:"request_rate_per_second,omitempty"`
	ErrorRate           *float64          `json:"error_rate_per_second,omitempty"`
	TTFTSeconds         *HistogramSummary `json:"ttft_seconds,omitempty"`
	TPOTSeconds         *HistogramSummary `json:"tpot_seconds,omitempty"`
	E2ESeconds          *HistogramSummary `json:"e2e_seconds,omitempty"`
	QueueSeconds        *HistogramSummary `json:"queue_seconds,omitempty"`
	Labels              map[string]string `json:"labels,omitempty"`
	Provenance          FieldProvenance   `json:"provenance"`
}

// Clone returns a deep copy of WorkerEvidence.
func (w WorkerEvidence) Clone() WorkerEvidence {
	out := w
	out.Healthy = cloneBoolPtr(w.Healthy)
	out.Priority = cloneIntPtr(w.Priority)
	out.CostFactor = cloneFloat64Ptr(w.CostFactor)
	out.ActiveLoad = cloneIntPtr(w.ActiveLoad)
	out.RunningRequests = cloneUint64Ptr(w.RunningRequests)
	out.WaitingRequests = cloneUint64Ptr(w.WaitingRequests)
	out.SwappedRequests = cloneUint64Ptr(w.SwappedRequests)
	out.KVCacheUsageRatio = cloneFloat64Ptr(w.KVCacheUsageRatio)
	out.PrefixCacheHitRatio = cloneFloat64Ptr(w.PrefixCacheHitRatio)
	out.PromptTokenRate = cloneFloat64Ptr(w.PromptTokenRate)
	out.GenerationTokenRate = cloneFloat64Ptr(w.GenerationTokenRate)
	out.RequestRate = cloneFloat64Ptr(w.RequestRate)
	out.ErrorRate = cloneFloat64Ptr(w.ErrorRate)
	out.TTFTSeconds = w.TTFTSeconds.Clone()
	out.TPOTSeconds = w.TPOTSeconds.Clone()
	out.E2ESeconds = w.E2ESeconds.Clone()
	out.QueueSeconds = w.QueueSeconds.Clone()
	if len(w.Labels) > 0 {
		out.Labels = make(map[string]string, len(w.Labels))
		for k, v := range w.Labels {
			out.Labels[k] = v
		}
	}
	out.Provenance = w.Provenance.Clone()
	return out
}

// EligibleForRouting reports whether the worker is healthy, accepting new
// work, not draining, and does not have an open circuit breaker.
func (w WorkerEvidence) EligibleForRouting() bool {
	if w.Healthy == nil || !*w.Healthy {
		return false
	}
	if !w.AcceptingNewWork || w.Draining {
		return false
	}
	return w.CircuitState != CircuitStateOpen
}

// DisaggregatedStageEvidence captures separate Prefill and Decode pool metrics
// for disaggregated PD serving pools so PD worker counts and queues are never
// conflated with regular replicas.
type DisaggregatedStageEvidence struct {
	Stage               WorkerType        `json:"stage"`
	TotalWorkers        int               `json:"total_workers"`
	HealthyWorkers      int               `json:"healthy_workers"`
	OpenCircuitWorkers  int               `json:"open_circuit_workers"`
	InflightRequests    int               `json:"inflight_requests"`
	RunningRequests     *uint64           `json:"running_requests,omitempty"`
	WaitingRequests     *uint64           `json:"waiting_requests,omitempty"`
	WorstKVUsageRatio   *float64          `json:"worst_kv_usage_ratio,omitempty"`
	MeanKVUsageRatio    *float64          `json:"mean_kv_usage_ratio,omitempty"`
	PrefixCacheHitRatio *float64          `json:"prefix_cache_hit_ratio,omitempty"`
	StageLatencySeconds *HistogramSummary `json:"stage_latency_seconds,omitempty"`
}

// Clone returns a deep copy of DisaggregatedStageEvidence.
func (d *DisaggregatedStageEvidence) Clone() *DisaggregatedStageEvidence {
	if d == nil {
		return nil
	}
	out := *d
	out.RunningRequests = cloneUint64Ptr(d.RunningRequests)
	out.WaitingRequests = cloneUint64Ptr(d.WaitingRequests)
	out.WorstKVUsageRatio = cloneFloat64Ptr(d.WorstKVUsageRatio)
	out.MeanKVUsageRatio = cloneFloat64Ptr(d.MeanKVUsageRatio)
	out.PrefixCacheHitRatio = cloneFloat64Ptr(d.PrefixCacheHitRatio)
	out.StageLatencySeconds = d.StageLatencySeconds.Clone()
	return &out
}

// DisaggregatedPoolEvidence summarizes a PD disaggregated serving pool.
// Complete is true only when at least one healthy prefill worker and at least
// one healthy decode worker are available with non-open circuits.
type DisaggregatedPoolEvidence struct {
	Enabled             bool                        `json:"enabled"`
	Complete            bool                        `json:"complete"`
	DegradedReason      string                      `json:"degraded_reason,omitempty"`
	Prefill             *DisaggregatedStageEvidence `json:"prefill,omitempty"`
	Decode              *DisaggregatedStageEvidence `json:"decode,omitempty"`
	BootstrapOverheadMs *float64                    `json:"bootstrap_overhead_ms,omitempty"`
	KVTransferLatencyMs *float64                    `json:"kv_transfer_latency_ms,omitempty"`
}

// Clone returns a deep copy of DisaggregatedPoolEvidence.
func (d *DisaggregatedPoolEvidence) Clone() *DisaggregatedPoolEvidence {
	if d == nil {
		return nil
	}
	out := *d
	out.Prefill = d.Prefill.Clone()
	out.Decode = d.Decode.Clone()
	out.BootstrapOverheadMs = cloneFloat64Ptr(d.BootstrapOverheadMs)
	out.KVTransferLatencyMs = cloneFloat64Ptr(d.KVTransferLatencyMs)
	return &out
}

//RouterPrometheusEvidence captures router-level Prometheus observations for one
// model pool (or router-wide when model labels are absent).
type RouterPrometheusEvidence struct {
	ActiveRequests      *float64          `json:"active_requests,omitempty"`
	QueuedRequests      *float64          `json:"queued_requests,omitempty"`
	RequestRate         *float64          `json:"request_rate_per_second,omitempty"`
	FailureRate         *float64          `json:"failure_rate_per_second,omitempty"`
	TimeoutRate         *float64          `json:"timeout_rate_per_second,omitempty"`
	RetryRate           *float64          `json:"retry_rate_per_second,omitempty"`
	CircuitBreakRate    *float64          `json:"circuit_break_rate_per_second,omitempty"`
	PromptTokenRate     *float64          `json:"prompt_token_rate_per_second,omitempty"`
	CompletionTokenRate *float64          `json:"completion_token_rate_per_second,omitempty"`
	TTFTSeconds         *HistogramSummary `json:"ttft_seconds,omitempty"`
	TPOTSeconds         *HistogramSummary `json:"tpot_seconds,omitempty"`
	E2ESeconds          *HistogramSummary `json:"e2e_seconds,omitempty"`
	QueueWaitSeconds    *HistogramSummary `json:"queue_wait_seconds,omitempty"`
	UpstreamSeconds     *HistogramSummary `json:"upstream_seconds,omitempty"`
	CacheHitRatio       *float64          `json:"cache_hit_ratio,omitempty"`
	PolicyDistribution  map[string]float64 `json:"policy_distribution,omitempty"`
	CounterResetDetected bool             `json:"counter_reset_detected,omitempty"`
	Provenance          FieldProvenance   `json:"provenance"`
}

// Clone returns a deep copy of RouterPrometheusEvidence.
func (r *RouterPrometheusEvidence) Clone() *RouterPrometheusEvidence {
	if r == nil {
		return nil
	}
	out := *r
	out.ActiveRequests = cloneFloat64Ptr(r.ActiveRequests)
	out.QueuedRequests = cloneFloat64Ptr(r.QueuedRequests)
	out.RequestRate = cloneFloat64Ptr(r.RequestRate)
	out.FailureRate = cloneFloat64Ptr(r.FailureRate)
	out.TimeoutRate = cloneFloat64Ptr(r.TimeoutRate)
	out.RetryRate = cloneFloat64Ptr(r.RetryRate)
	out.CircuitBreakRate = cloneFloat64Ptr(r.CircuitBreakRate)
	out.PromptTokenRate = cloneFloat64Ptr(r.PromptTokenRate)
	out.CompletionTokenRate = cloneFloat64Ptr(r.CompletionTokenRate)
	out.TTFTSeconds = r.TTFTSeconds.Clone()
	out.TPOTSeconds = r.TPOTSeconds.Clone()
	out.E2ESeconds = r.E2ESeconds.Clone()
	out.QueueWaitSeconds = r.QueueWaitSeconds.Clone()
	out.UpstreamSeconds = r.UpstreamSeconds.Clone()
	out.CacheHitRatio = cloneFloat64Ptr(r.CacheHitRatio)
	if len(r.PolicyDistribution) > 0 {
		out.PolicyDistribution = make(map[string]float64, len(r.PolicyDistribution))
		for k, v := range r.PolicyDistribution {
			out.PolicyDistribution[k] = v
		}
	}
	out.Provenance = r.Provenance.Clone()
	return &out
}

// ModelPoolEvidence aggregates execution evidence for one served model pool
// across workers, load reports, Prometheus metrics, and optional scheduling
// diagnostics while keeping regular and PD topologies distinct.
type ModelPoolEvidence struct {
	ServedModelID          string                     `json:"served_model_id"`
	TotalWorkers           int                        `json:"total_workers"`
	HealthyRegularWorkers  int                        `json:"healthy_regular_workers"`
	DrainingWorkers        int                        `json:"draining_workers"`
	OpenCircuitWorkers     int                        `json:"open_circuit_workers"`
	HalfOpenCircuitWorkers int                        `json:"half_open_circuit_workers"`
	RegularInflight        int                        `json:"regular_inflight"`
	AverageRegularLoad     float64                    `json:"average_regular_load"`
	MaxWorkerLoad          *int                       `json:"max_worker_load,omitempty"`
	MinWorkerLoad          *int                       `json:"min_worker_load,omitempty"`
	LoadImbalanceRatio     *float64                   `json:"load_imbalance_ratio,omitempty"`
	TotalRunningRequests   *uint64                    `json:"total_running_requests,omitempty"`
	TotalWaitingRequests   *uint64                    `json:"total_waiting_requests,omitempty"`
	MaxWaitingRequests     *uint64                    `json:"max_waiting_requests,omitempty"`
	WorstKVCacheUsage      *float64                   `json:"worst_kv_cache_usage,omitempty"`
	MeanKVCacheUsage       *float64                   `json:"mean_kv_cache_usage,omitempty"`
	PoolPrefixCacheHitRate *float64                   `json:"pool_prefix_cache_hit_rate,omitempty"`
	Disaggregated          *DisaggregatedPoolEvidence `json:"disaggregated,omitempty"`
	RouterMetrics          *RouterPrometheusEvidence  `json:"router_metrics,omitempty"`
	Workers                []WorkerEvidence           `json:"workers,omitempty"`
	SurfaceProvenance      map[Provenance]FieldProvenance `json:"surface_provenance,omitempty"`
}

// IsServingCapable reports whether the pool can accept new requests via either
// healthy regular replicas or a complete PD disaggregated pool with non-open
// circuits.
func (m ModelPoolEvidence) IsServingCapable() bool {
	if m.HealthyRegularWorkers > 0 {
		return true
	}
	return m.Disaggregated != nil && m.Disaggregated.Complete
}

// EffectiveQueueDepth returns the worst observed queue depth across router,
// regular worker waiting queues, and PD stages when available.
func (m ModelPoolEvidence) EffectiveQueueDepth() (uint64, Provenance, bool) {
	var best uint64
	var source Provenance
	var found bool

	if m.MaxWaitingRequests != nil {
		best = *m.MaxWaitingRequests
		source = ProvenanceGetLoads
		found = true
	}
	if m.RouterMetrics != nil && m.RouterMetrics.QueuedRequests != nil && *m.RouterMetrics.QueuedRequests >= 0 {
		q := uint64(math.Ceil(*m.RouterMetrics.QueuedRequests))
		if !found || q > best {
			best = q
			source = ProvenanceRouterPrometheus
			found = true
		}
	}
	if m.Disaggregated != nil {
		for _, stage := range []*DisaggregatedStageEvidence{m.Disaggregated.Prefill, m.Disaggregated.Decode} {
			if stage != nil && stage.WaitingRequests != nil {
				if !found || *stage.WaitingRequests > best {
					best = *stage.WaitingRequests
					source = ProvenanceGetLoads
					found = true
				}
			}
		}
	}
	return best, source, found
}

// EffectiveKVUsage returns the worst observed KV cache usage ratio in [0, 1].
func (m ModelPoolEvidence) EffectiveKVUsage() (float64, Provenance, bool) {
	var worst float64
	var source Provenance
	var found bool

	if m.WorstKVCacheUsage != nil {
		worst = *m.WorstKVCacheUsage
		source = ProvenanceGetLoads
		found = true
	}
	if m.Disaggregated != nil {
		for _, stage := range []*DisaggregatedStageEvidence{m.Disaggregated.Prefill, m.Disaggregated.Decode} {
			if stage != nil && stage.WorstKVUsageRatio != nil {
				if !found || *stage.WorstKVUsageRatio > worst {
					worst = *stage.WorstKVUsageRatio
					source = ProvenanceGetLoads
					found = true
				}
			}
		}
	}
	return worst, source, found
}

// Clone returns a deep copy of ModelPoolEvidence.
func (m ModelPoolEvidence) Clone() ModelPoolEvidence {
	out := m
	out.MaxWorkerLoad = cloneIntPtr(m.MaxWorkerLoad)
	out.MinWorkerLoad = cloneIntPtr(m.MinWorkerLoad)
	out.LoadImbalanceRatio = cloneFloat64Ptr(m.LoadImbalanceRatio)
	out.TotalRunningRequests = cloneUint64Ptr(m.TotalRunningRequests)
	out.TotalWaitingRequests = cloneUint64Ptr(m.TotalWaitingRequests)
	out.MaxWaitingRequests = cloneUint64Ptr(m.MaxWaitingRequests)
	out.WorstKVCacheUsage = cloneFloat64Ptr(m.WorstKVCacheUsage)
	out.MeanKVCacheUsage = cloneFloat64Ptr(m.MeanKVCacheUsage)
	out.PoolPrefixCacheHitRate = cloneFloat64Ptr(m.PoolPrefixCacheHitRate)
	out.Disaggregated = m.Disaggregated.Clone()
	out.RouterMetrics = m.RouterMetrics.Clone()
	if len(m.Workers) > 0 {
		out.Workers = make([]WorkerEvidence, len(m.Workers))
		for i, w := range m.Workers {
			out.Workers[i] = w.Clone()
		}
	}
	if len(m.SurfaceProvenance) > 0 {
		out.SurfaceProvenance = make(map[Provenance]FieldProvenance, len(m.SurfaceProvenance))
		for k, v := range m.SurfaceProvenance {
			out.SurfaceProvenance[k] = v.Clone()
		}
	}
	return out
}

// SurfaceStatus summarizes the scrape status of one upstream endpoint surface.
type SurfaceStatus struct {
	Surface        Provenance   `json:"surface"`
	State          SupportState `json:"state"`
	Endpoint       string       `json:"endpoint,omitempty"`
	ObservedAt     *time.Time   `json:"observed_at,omitempty"`
	LatencyMillis  float64      `json:"latency_millis,omitempty"`
	Instances      int          `json:"instances,omitempty"`
	HealthyCount   int          `json:"healthy_count,omitempty"`
	CounterResets  int          `json:"counter_resets,omitempty"`
	Reason         string       `json:"reason,omitempty"`
}

// Clone returns a deep copy of SurfaceStatus.
func (s SurfaceStatus) Clone() SurfaceStatus {
	out := s
	if s.ObservedAt != nil {
		t := *s.ObservedAt
		out.ObservedAt = &t
	}
	return out
}

// CapabilityManifest declares which vLLM Router and worker evidence surfaces
// are enabled, supported, fresh, degraded, or unavailable for a runtime metrics
// source. Benchmarks and replay records attach this manifest to every run.
type CapabilityManifest struct {
	AdapterType               string                      `json:"adapter_type"`
	RouterPolicy              string                      `json:"router_policy,omitempty"`
	MultiInstanceRouter       bool                        `json:"multi_instance_router,omitempty"`
	RouterInstancesConfigured int                         `json:"router_instances_configured"`
	RouterInstancesHealthy    int                         `json:"router_instances_healthy"`
	WorkerScrapeEnabled       bool                        `json:"worker_scrape_enabled"`
	GetLoadsEnabled           bool                        `json:"get_loads_enabled"`
	RouterPrometheusEnabled   bool                        `json:"router_prometheus_enabled"`
	SchedulingEnabled         bool                        `json:"scheduling_enabled"`
	FeedbackLoopEnabled       bool                        `json:"feedback_loop_enabled"`
	Surfaces                  map[Provenance]SurfaceStatus `json:"surfaces,omitempty"`
	DegradedCapabilities      []string                    `json:"degraded_capabilities,omitempty"`
	GeneratedAt               time.Time                   `json:"generated_at"`
}

// Clone returns a deep copy of CapabilityManifest.
func (c *CapabilityManifest) Clone() *CapabilityManifest {
	if c == nil {
		return nil
	}
	out := *c
	if len(c.Surfaces) > 0 {
		out.Surfaces = make(map[Provenance]SurfaceStatus, len(c.Surfaces))
		for k, v := range c.Surfaces {
			out.Surfaces[k] = v.Clone()
		}
	}
	if len(c.DegradedCapabilities) > 0 {
		out.DegradedCapabilities = slices.Clone(c.DegradedCapabilities)
	}
	return &out
}

// ExecutionEvidence is the complete normalized execution-evidence snapshot
// attached to runtimemetrics.Snapshot.
type ExecutionEvidence struct {
	ObservedAt  time.Time                    `json:"observed_at"`
	RouterFleet *RouterPrometheusEvidence    `json:"router_fleet,omitempty"`
	Pools       map[string]ModelPoolEvidence `json:"pools,omitempty"`
	Manifest    CapabilityManifest           `json:"manifest"`
}

// Clone returns a deep copy of ExecutionEvidence.
func (e *ExecutionEvidence) Clone() *ExecutionEvidence {
	if e == nil {
		return nil
	}
	out := *e
	out.RouterFleet = e.RouterFleet.Clone()
	if len(e.Pools) > 0 {
		out.Pools = make(map[string]ModelPoolEvidence, len(e.Pools))
		for k, v := range e.Pools {
			out.Pools[k] = v.Clone()
		}
	}
	if m := e.Manifest.Clone(); m != nil {
		out.Manifest = *m
	}
	return &out
}

// PoolForModel resolves the ModelPoolEvidence for a logical or served model ID.
func (e *ExecutionEvidence) PoolForModel(logicalModel string, modelIDs map[string]string) (ModelPoolEvidence, string, bool) {
	if e == nil || len(e.Pools) == 0 {
		return ModelPoolEvidence{}, "", false
	}
	served := strings.TrimSpace(logicalModel)
	if mapped, ok := modelIDs[logicalModel]; ok && strings.TrimSpace(mapped) != "" {
		served = strings.TrimSpace(mapped)
	}
	if pool, ok := e.Pools[served]; ok {
		return pool, served, true
	}
	return ModelPoolEvidence{}, served, false
}

// ReducePoolToModel translates rich ModelPoolEvidence into the base
// runtimemetrics.Model and Pressure contract so existing admission gates and
// load selectors automatically benefit from /get_loads and Prometheus surfaces
// even when /scheduling/diagnostics is absent.
func ReducePoolToModel(pool ModelPoolEvidence, existing Model) Model {
	out := existing
	if pool.HealthyRegularWorkers > 0 {
		out.HealthyReplicas = pool.HealthyRegularWorkers
		out.Load = pool.AverageRegularLoad
	}
	if pool.RegularInflight > out.Inflight {
		out.Inflight = pool.RegularInflight
	}
	if pool.Disaggregated != nil && pool.Disaggregated.Complete {
		out.HealthyPool = true
	}
	if out.Pressure.KVUsage == nil {
		if kv, _, ok := pool.EffectiveKVUsage(); ok && validRatioValue(kv) {
			v := kv
			out.Pressure.KVUsage = &v
		}
	}
	if out.Pressure.QueuedRequests == nil {
		if q, _, ok := pool.EffectiveQueueDepth(); ok {
			v := q
			out.Pressure.QueuedRequests = &v
		}
	}
	if out.Pressure.CachedPromptRatio == nil && pool.PoolPrefixCacheHitRate != nil && validRatioValue(*pool.PoolPrefixCacheHitRate) {
		v := *pool.PoolPrefixCacheHitRate
		out.Pressure.CachedPromptRatio = &v
	}
	return out
}

// ValidatePoolEvidence checks invariants on a normalized ModelPoolEvidence.
func ValidatePoolEvidence(pool ModelPoolEvidence) error {
	if strings.TrimSpace(pool.ServedModelID) == "" {
		return fmt.Errorf("empty served_model_id in pool evidence")
	}
	if pool.HealthyRegularWorkers < 0 || pool.TotalWorkers < 0 || pool.RegularInflight < 0 {
		return fmt.Errorf("negative worker count or inflight in pool %q", pool.ServedModelID)
	}
	if pool.WorstKVCacheUsage != nil && !validRatioValue(*pool.WorstKVCacheUsage) {
		return fmt.Errorf("invalid worst_kv_cache_usage in pool %q", pool.ServedModelID)
	}
	if pool.MeanKVCacheUsage != nil && !validRatioValue(*pool.MeanKVCacheUsage) {
		return fmt.Errorf("invalid mean_kv_cache_usage in pool %q", pool.ServedModelID)
	}
	if pool.PoolPrefixCacheHitRate != nil && !validRatioValue(*pool.PoolPrefixCacheHitRate) {
		return fmt.Errorf("invalid pool_prefix_cache_hit_rate in pool %q", pool.ServedModelID)
	}
	return nil
}

func validRatioValue(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v >= 0 && v <= 1
}

func cloneFloat64Ptr(v *float64) *float64 {
	if v == nil {
		return nil
	}
	c := *v
	return &c
}

func cloneUint64Ptr(v *uint64) *uint64 {
	if v == nil {
		return nil
	}
	c := *v
	return &c
}

func cloneIntPtr(v *int) *int {
	if v == nil {
		return nil
	}
	c := *v
	return &c
}

func cloneBoolPtr(v *bool) *bool {
	if v == nil {
		return nil
	}
	c := *v
	return &c
}
