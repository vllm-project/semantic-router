package metrics

import (
	"math"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promauto"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/consts"
)

var (
	// SignalExtractionTotal tracks the total number of signal extractions by type and name
	SignalExtractionTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "llm_signal_extraction_total",
			Help: "Total number of signal extractions by type and name",
		},
		[]string{"signal_type", "signal_name"},
	)

	// SignalExtractionLatency tracks the latency of signal extraction by type
	SignalExtractionLatency = promauto.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "llm_signal_extraction_latency_seconds",
			Help:    "Latency of signal extraction by type in seconds",
			Buckets: prometheus.DefBuckets,
		},
		[]string{"signal_type"},
	)

	// SignalMatchTotal tracks the total number of signal matches by type and name
	SignalMatchTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "llm_signal_match_total",
			Help: "Total number of signal matches by type and name",
		},
		[]string{"signal_type", "signal_name"},
	)

	// SignalErrorsTotal tracks the total number of signal evaluation errors by type, name, and reason
	SignalErrorsTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "llm_signal_errors_total",
			Help: "Total number of signal evaluation errors by type, name, and reason",
		},
		[]string{"signal_type", "signal_name", "reason"},
	)

	// SignalScanCoverageTotal counts the guard rules (jailbreak, safety, pii)
	// by how much of their input they read: full, partial (some windows) or
	// none.
	SignalScanCoverageTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "vsr_signal_scan_coverage_total",
			Help: "Guard signal rules by how much of their input the model read: full, partial or none",
		},
		[]string{"signal", "result"},
	)

	// SignalScanCoverageRatio is the share of its windows a guard rule that
	// read a long input in windows read: 1 for a full read.
	SignalScanCoverageRatio = promauto.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "vsr_signal_scan_coverage_ratio",
			Help:    "Share of its windows, 0 to 1, a guard signal rule that read a long input in windows read",
			Buckets: []float64{0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99, 1},
		},
		[]string{"signal"},
	)

	// SignalScanWindowsTotal counts the windows of long inputs that guard
	// rules read, by where their answers came from: read by the deployment's
	// model, or kept from an earlier request that read the same input up to
	// the window's end.
	SignalScanWindowsTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "vsr_signal_scan_windows_total",
			Help: "Windows of long inputs guard signal rules read, by source: read by the model, or kept from an earlier request with the same input up to the window",
		},
		[]string{"deployment", "source"},
	)

	// SignalScanDecidedTotal counts the guard rules a window decided before
	// every window of their input was read: its answer made the rule match.
	SignalScanDecidedTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "vsr_signal_scan_decided_total",
			Help: "Guard signal rules a matching window decided before every window of their long input was read",
		},
		[]string{"signal"},
	)

	// SignalOverloadWaitsTotal counts the request-stage calls that the
	// decision runtime refused as overloaded and that the Router asked again
	// while the request waited for capacity
	// (global.model_catalog.on_signal_overload), by how the last one ended:
	// ok when capacity freed, overloaded when the wait ran out, or the reason
	// of another failure.
	SignalOverloadWaitsTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "vsr_signal_overload_waits_total",
			Help: "Request-stage calls the decision runtime refused as overloaded and the Router asked again, by outcome: ok, overloaded or another failure's reason",
		},
		[]string{"deployment", "outcome"},
	)

	// SignalOverloadRetryableTotal counts the requests answered a retryable
	// error (429, or 529 for Anthropic Messages) instead of a refusal or a
	// forward that rules unread on an overloaded decision runtime decide.
	SignalOverloadRetryableTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "vsr_signal_overload_retryable_total",
			Help: "Requests answered a retryable error instead of a refusal or a forward decided by rules unread on an overloaded decision runtime",
		},
		[]string{"format"},
	)

	// DecisionEvaluationTotal tracks the total number of decision evaluations
	DecisionEvaluationTotal = promauto.NewCounter(
		prometheus.CounterOpts{
			Name: "llm_decision_evaluation_total",
			Help: "Total number of decision evaluations",
		},
	)

	// DecisionEvaluationLatency tracks the latency of decision evaluation
	DecisionEvaluationLatency = promauto.NewHistogram(
		prometheus.HistogramOpts{
			Name:    "llm_decision_evaluation_latency_seconds",
			Help:    "Latency of decision evaluation in seconds",
			Buckets: prometheus.DefBuckets,
		},
	)

	// DecisionMatchTotal tracks the total number of decision matches by decision name
	DecisionMatchTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "llm_decision_match_total",
			Help: "Total number of decision matches by decision name",
		},
		[]string{"decision_name"},
	)

	// DecisionUnknownTotal tracks decisions resolved by an on_unknown policy
	DecisionUnknownTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "llm_decision_unknown_total",
			Help: "Total number of decisions resolved by an on_unknown policy, by decision name and policy",
		},
		[]string{"decision", "policy"},
	)

	// DecisionConfidence tracks the distribution of decision confidence scores
	DecisionConfidence = promauto.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "llm_decision_confidence",
			Help:    "Distribution of explicitly scored, finite decision confidence values by decision name; unscored matches are excluded",
			Buckets: []float64{0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0},
		},
		[]string{"decision_name"},
	)

	// PluginExecutionTotal tracks the total number of plugin executions by type, decision, and status
	PluginExecutionTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "llm_plugin_execution_total",
			Help: "Total number of plugin executions by type, decision, and status",
		},
		[]string{"plugin_type", "decision_name", "status"},
	)

	// PluginExecutionLatency tracks the latency of plugin execution by type
	PluginExecutionLatency = promauto.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "llm_plugin_execution_latency_seconds",
			Help:    "Latency of plugin execution by type in seconds",
			Buckets: prometheus.DefBuckets,
		},
		[]string{"plugin_type"},
	)

	// PluginExecutionErrors tracks the total number of plugin execution errors by type and reason
	PluginExecutionErrors = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "llm_plugin_execution_errors_total",
			Help: "Total number of plugin execution errors by type and reason",
		},
		[]string{"plugin_type", "error_reason"},
	)

	// ResponseGuardBufferedTotal counts the streamed answers the Router held
	// until the decision's response_guard had read them, by what became of each.
	ResponseGuardBufferedTotal = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "llm_response_guard_buffered_total",
			Help: "Streamed answers held for the decision's response_guard by decision and outcome: passed, annotated, blocked, over_limit or incomplete",
		},
		[]string{"decision_name", "outcome"},
	)
)

// RecordSignalExtraction records a signal extraction event
func RecordSignalExtraction(signalType, signalName string, latencySeconds float64) {
	if signalType == "" {
		signalType = consts.UnknownLabel
	}
	if signalName == "" {
		signalName = consts.UnknownLabel
	}
	SignalExtractionTotal.WithLabelValues(signalType, signalName).Inc()
	SignalExtractionLatency.WithLabelValues(signalType).Observe(latencySeconds)
}

// RecordSignalMatch records a signal match event
func RecordSignalMatch(signalType, signalName string) {
	if signalType == "" {
		signalType = consts.UnknownLabel
	}
	if signalName == "" {
		signalName = consts.UnknownLabel
	}
	SignalMatchTotal.WithLabelValues(signalType, signalName).Inc()
}

// RecordSignalError records a signal evaluation error by type, name, and reason
func RecordSignalError(signalType, signalName, reason string) {
	if signalType == "" {
		signalType = consts.UnknownLabel
	}
	if signalName == "" {
		signalName = consts.UnknownLabel
	}
	if reason == "" {
		reason = consts.UnknownLabel
	}
	SignalErrorsTotal.WithLabelValues(signalType, signalName, reason).Inc()
}

// RecordSignalScanCoverage records how much of its input a guard rule,
// "type:name", read.
func RecordSignalScanCoverage(signal, result string) {
	if signal == "" {
		signal = consts.UnknownLabel
	}
	SignalScanCoverageTotal.WithLabelValues(signal, result).Inc()
}

// RecordSignalScanCoverageRatio records the share of its windows a guard
// rule, "type:name", read of a long input.
func RecordSignalScanCoverageRatio(signal string, ratio float64) {
	if signal == "" {
		signal = consts.UnknownLabel
	}
	SignalScanCoverageRatio.WithLabelValues(signal).Observe(ratio)
}

// RecordSignalScanWindow records a window of a long input a guard scan on
// deployment read: source is "read" or "kept".
func RecordSignalScanWindow(deployment, source string) {
	if deployment == "" {
		deployment = consts.UnknownLabel
	}
	SignalScanWindowsTotal.WithLabelValues(deployment, source).Inc()
}

// RecordSignalScanDecided records a guard rule, "type:name", that a window
// decided before every window of its input was read.
func RecordSignalScanDecided(signal string) {
	if signal == "" {
		signal = consts.UnknownLabel
	}
	SignalScanDecidedTotal.WithLabelValues(signal).Inc()
}

// RecordSignalOverloadWait records a call asked again while its request
// waited for capacity, by how the last one ended.
func RecordSignalOverloadWait(deployment, outcome string) {
	if deployment == "" {
		deployment = consts.UnknownLabel
	}
	SignalOverloadWaitsTotal.WithLabelValues(deployment, outcome).Inc()
}

// RecordSignalOverloadRetryable records a request answered a retryable
// error instead of a refusal or a forward, by its client's wire format.
func RecordSignalOverloadRetryable(format string) {
	if format == "" {
		format = consts.UnknownLabel
	}
	SignalOverloadRetryableTotal.WithLabelValues(format).Inc()
}

// RecordDecisionEvaluation records a decision evaluation event
func RecordDecisionEvaluation(latencySeconds float64) {
	DecisionEvaluationTotal.Inc()
	DecisionEvaluationLatency.Observe(latencySeconds)
}

// RecordDecisionMatch counts every match, but only observes reported confidence.
// A scored zero is valid; structural constants from unscored rules are not scores.
func RecordDecisionMatch(decisionName string, confidence float64, confidenceScored bool) {
	if decisionName == "" {
		decisionName = consts.UnknownLabel
	}
	DecisionMatchTotal.WithLabelValues(decisionName).Inc()
	if confidenceScored && !math.IsNaN(confidence) && !math.IsInf(confidence, 0) {
		DecisionConfidence.WithLabelValues(decisionName).Observe(confidence)
	}
}

// RecordDecisionUnknown records a decision resolved by its on_unknown policy
func RecordDecisionUnknown(decisionName, policy string) {
	if decisionName == "" {
		decisionName = consts.UnknownLabel
	}
	if policy == "" {
		policy = consts.UnknownLabel
	}
	DecisionUnknownTotal.WithLabelValues(decisionName, policy).Inc()
}

// RecordPluginExecution records a plugin execution event
func RecordPluginExecution(pluginType, decisionName, status string, latencySeconds float64) {
	if pluginType == "" {
		pluginType = consts.UnknownLabel
	}
	if decisionName == "" {
		decisionName = consts.UnknownLabel
	}
	if status == "" {
		status = "unknown"
	}
	PluginExecutionTotal.WithLabelValues(pluginType, decisionName, status).Inc()
	PluginExecutionLatency.WithLabelValues(pluginType).Observe(latencySeconds)
}

// RecordPluginError records a plugin execution error
func RecordPluginError(pluginType, errorReason string) {
	if pluginType == "" {
		pluginType = consts.UnknownLabel
	}
	if errorReason == "" {
		errorReason = "unknown"
	}
	PluginExecutionErrors.WithLabelValues(pluginType, errorReason).Inc()
}

// RecordResponseGuardBuffered records one streamed answer held for the
// decision's response_guard and what became of it.
func RecordResponseGuardBuffered(decisionName, outcome string) {
	if decisionName == "" {
		decisionName = consts.UnknownLabel
	}
	ResponseGuardBufferedTotal.WithLabelValues(decisionName, outcome).Inc()
}
