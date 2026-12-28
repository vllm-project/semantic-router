package metrics

import (
	"testing"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
)

func TestTurnSelectionMetricContract(t *testing.T) {
	RecordTurnSelection(
		"budget-route",
		"relevance",
		"applied",
		"satisfied",
		"tokenizer_exact",
		"scorer_timeout",
		2,
		640,
	)

	for _, name := range []string{
		"llm_turn_selection_total",
		"llm_turn_selection_turns_removed",
		"llm_turn_selection_tokens_removed",
		"llm_turn_selection_fallback_total",
	} {
		count, err := testutil.GatherAndCount(prometheus.DefaultGatherer, name)
		if err != nil {
			t.Fatalf("gather %s: %v", name, err)
		}
		if count == 0 {
			t.Fatalf("metric %s recorded no series", name)
		}
	}
}
