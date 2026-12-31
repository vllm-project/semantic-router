package modelservice

import (
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promauto"
)

var (
	// systemOneSignalBreakerSkipsTotal counts one denied fused exchange per
	// deployment during cooldown or while a probe is in flight. A batch that
	// carries several states still counts once, and a skip never becomes a
	// logical failover attempt.
	systemOneSignalBreakerSkipsTotal = promauto.NewCounterVec(prometheus.CounterOpts{
		Name: "sr_systemone_signal_breaker_skips_total",
		Help: "Fused custom System One signal exchanges skipped at circuit breaker admission.",
	}, []string{"deployment"})
	replicaReadyGauge        = promauto.NewGaugeVec(prometheus.GaugeOpts{Name: "vsr_model_runtime_replica_ready", Help: "Physical worker health readiness; pool compatibility is reported by deployment inventory."}, []string{"deployment", "replica"})
	replicaInflightGauge     = promauto.NewGaugeVec(prometheus.GaugeOpts{Name: "vsr_model_runtime_replica_inflight", Help: "Locally admitted fused exchanges awaiting complete responses."}, []string{"deployment", "replica"})
	replicaWorkGauge         = promauto.NewGaugeVec(prometheus.GaugeOpts{Name: "vsr_model_runtime_replica_admitted_bytes", Help: "Bytes in locally admitted outstanding requests; not runtime queue telemetry."}, []string{"deployment", "replica"})
	replicaRequestsTotal     = promauto.NewCounterVec(prometheus.CounterOpts{Name: "vsr_model_runtime_replica_requests_total", Help: "Completed dispatched exchanges by replica and transport outcome."}, []string{"deployment", "replica", "outcome"})
	replicaEjectionsTotal    = promauto.NewCounterVec(prometheus.CounterOpts{Name: "vsr_model_runtime_replica_ejections_total", Help: "Replicas taken out of dispatch after consecutive exchanges ran out of their deadline."}, []string{"deployment", "replica"})
	replicaReadmissionsTotal = promauto.NewCounterVec(prometheus.CounterOpts{Name: "vsr_model_runtime_replica_readmissions_total", Help: "Ejected replicas returned to dispatch, by reason: cooldown (its cool-down ended) or answered (an exchange succeeded)."}, []string{"deployment", "replica", "reason"})

	requestsTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "vsr_model_runtime_requests_total",
			Help: "Calls to model runtime deployments by outcome (ok, timeout, cancelled, unknown_deployment, unavailable, overloaded, rejected, failed).",
		},
		[]string{"deployment", "outcome"},
	)
	requestDuration = promauto.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "vsr_model_runtime_request_duration_seconds",
			Help:    "Latency of model runtime calls that reached the runtime, by surface.",
			Buckets: []float64{0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5},
		},
		[]string{"deployment", "surface"},
	)
	transportDuration = promauto.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "vsr_model_runtime_transport_seconds",
			Help:    "Per runtime call, the part of the HTTP exchange that carried it outside the runtime: the Router's time for the exchange minus the runtime's Server-Timing total.",
			Buckets: []float64{0.00005, 0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1},
		},
		[]string{"deployment", "surface"},
	)
	serverDuration = promauto.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "vsr_model_runtime_server_seconds",
			Help:    "Per runtime call, the runtime's own time for the exchange that carried it, by phase: parse, tokenize, queue, forward, post, serialize and other (the rest of its total).",
			Buckets: []float64{0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5},
		},
		[]string{"deployment", "surface", "phase"},
	)
	cacheTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "vsr_model_runtime_result_cache_total",
			Help: "Classify and decision results served from the per-model result cache (hit) or the runtime (miss).",
		},
		[]string{"deployment", "result"},
	)
	bundleTasks = promauto.NewHistogram(
		prometheus.HistogramOpts{
			Name:    "vsr_model_runtime_bundle_tasks",
			Help:    "Tasks per /v1/bundle call.",
			Buckets: []float64{1, 2, 3, 4, 6, 8, 12, 16, 32, 64},
		},
	)
	bundleWait = promauto.NewHistogram(
		prometheus.HistogramOpts{
			Name:    "vsr_model_runtime_bundle_wait_seconds",
			Help:    "Time from a bundle's first parked classify, embeddings or rerank call to their flush.",
			Buckets: []float64{0.00005, 0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005},
		},
	)
	questionWait = promauto.NewHistogram(
		prometheus.HistogramOpts{
			Name:    "vsr_model_runtime_bundle_question_wait_seconds",
			Help:    "Time from a request stage's first parked question to a deployment to the call that sends its questions: how long its other askers took to ask.",
			Buckets: []float64{0.0001, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.5, 1, 5},
		},
	)
	stageDecisionCalls = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "vsr_model_runtime_stage_decision_calls_total",
			Help: "Decisions calls request stages sent per deployment, by round: first is a stage's call to the deployment; later counts every further one, whose questions did not travel with the others.",
		},
		[]string{"deployment", "round"},
	)
	systemOneRetries = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "vsr_model_runtime_systemone_retries_total",
			Help: "System One calls asked again without the one question that failed the first call as a whole.",
		},
		[]string{"deployment"},
	)
	unknownAnswers = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "vsr_model_runtime_unknown_answers_total",
			Help: "Questions left unknown (fail-open) by reason.",
		},
		[]string{"deployment", "reason"},
	)
	readyGauge = promauto.NewGaugeVec(
		prometheus.GaugeOpts{
			Name: "vsr_model_runtime_ready",
			Help: "1 while the deployment's model passes its runtime's readiness check.",
		},
		[]string{"deployment"},
	)
	restartsTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "vsr_model_runtime_restarts_total",
			Help: "Restarts of the Router-managed runtime process that serves the deployment.",
		},
		[]string{"deployment"},
	)
)

// RecordUnknown counts questions that ended unknown for a reason.
func RecordUnknown(deployment, reason string, questions int) {
	if questions > 0 {
		unknownAnswers.WithLabelValues(deployment, reason).Add(float64(questions))
	}
}
