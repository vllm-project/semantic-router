package metrics

import (
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promauto"
)

var (
	turnSelectionOutcomes = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "llm_turn_selection_total",
			Help: "Complete-turn selection outcomes by decision, strategy, outcome, budget status, and token counter source.",
		},
		[]string{"decision", "strategy", "outcome", "budget_status", "token_counter_source"},
	)
	turnSelectionTurnsRemoved = promauto.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "llm_turn_selection_turns_removed",
			Help:    "Prior conversation turns removed by complete-turn selection.",
			Buckets: []float64{0, 1, 2, 4, 8, 16, 32, 64},
		},
		[]string{"strategy"},
	)
	turnSelectionTokensRemoved = promauto.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "llm_turn_selection_tokens_removed",
			Help:    "Estimated history tokens removed by complete-turn selection.",
			Buckets: []float64{0, 64, 128, 256, 512, 1000, 2000, 4000, 8000, 16000, 32000},
		},
		[]string{"strategy", "token_counter_source"},
	)
	turnSelectionFallbacks = promauto.NewCounterVec(
		prometheus.CounterOpts{
			Name: "llm_turn_selection_fallback_total",
			Help: "Complete-turn selection scorer fallbacks by bounded reason.",
		},
		[]string{"reason"},
	)
)

// RecordTurnSelection records low-cardinality, content-free complete-turn
// selection metrics. All string labels belong to closed vocabularies.
func RecordTurnSelection(
	decision string,
	strategy string,
	outcome string,
	budgetStatus string,
	tokenCounterSource string,
	fallbackReason string,
	removedTurns int,
	removedTokens int,
) {
	decision = labelOrUnknown(decision)
	strategy = labelOrUnknown(strategy)
	outcome = labelOrUnknown(outcome)
	budgetStatus = labelOrUnknown(budgetStatus)
	tokenCounterSource = labelOrUnknown(tokenCounterSource)

	turnSelectionOutcomes.WithLabelValues(
		decision, strategy, outcome, budgetStatus, tokenCounterSource,
	).Inc()
	if removedTurns >= 0 {
		turnSelectionTurnsRemoved.WithLabelValues(strategy).Observe(float64(removedTurns))
	}
	if removedTokens >= 0 {
		turnSelectionTokensRemoved.WithLabelValues(strategy, tokenCounterSource).Observe(float64(removedTokens))
	}
	if fallbackReason != "" {
		turnSelectionFallbacks.WithLabelValues(fallbackReason).Inc()
	}
}
