package extproc

import (
	"slices"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

// Runs, the cost totals and the records the API serves read who answered a
// request from one rule: the Router's own 4xx is a refusal everywhere, a
// provider's 4xx is a failure a provider answered, and a dropped connection
// reached no provider.
func TestReplayDispositionIsOneRuleForEveryReader(t *testing.T) {
	failed := func(reason string, status int) routerreplay.RoutingRecord {
		return routerreplay.RoutingRecord{
			ID: reason, Timestamp: time.Now(), LifecycleState: routerreplay.LifecycleFailed,
			TerminalReason: reason, ResponseStatus: status, SelectedModel: "small",
		}
	}
	tests := map[string]struct {
		record      routerreplay.RoutingRecord
		disposition string
	}{
		"the Router's own 400": {failed("selection_rejected", 400), store.DispositionRefused},
		"a guard's refusal":    {failed(replayTerminalRejected, 403), store.DispositionRefused},
		"a spend budget":       {failed(budgetExceededCode, 429), store.DispositionRefused},
		"a session budget":     {failed(sessionBudgetExceededCode, 429), store.DispositionRefused},
		"a provider's 400":     {failed("upstream_error_response", 400), store.DispositionAnswered},
		"a connection reset":   {failed("upstream_reset", 502), store.DispositionUnanswered},
		"in progress":          {routerreplay.RoutingRecord{ID: "open", Timestamp: time.Now(), LifecycleState: routerreplay.LifecycleInProgress}, ""},
	}
	recorder := routerreplay.NewRecorder(store.NewMemoryStore(10, 0))
	router := &OpenAIRouter{ReplayStoreShared: true, ReplayRecorder: recorder}
	ids := make(map[string]string)
	for name, test := range tests {
		id, err := recorder.AddRecord(test.record)
		require.NoError(t, err)
		ids[name] = id
	}
	var list struct {
		Data []routerreplay.RoutingRecord `json:"data"`
	}
	require.Equal(t, 200, replayAPIJSON(t, router, "/api/v1/observability/replays?limit=10", &list))
	listed := make(map[string]string)
	for _, record := range list.Data {
		listed[record.ID] = record.Disposition
	}
	for name, test := range tests {
		t.Run(name, func(t *testing.T) {
			require.Equal(t, test.disposition, replayDisposition(test.record))
			require.Equal(t, test.disposition, listed[ids[name]], "the list")
			var detail routerreplay.RoutingRecord
			require.Equal(t, 200, replayAPIJSON(t, router, "/api/v1/observability/replays/"+ids[name], &detail))
			require.Equal(t, test.disposition, detail.Disposition, "the record")
			if test.disposition == "" {
				return
			}
			refused := test.disposition == store.DispositionRefused
			coverage := buildRouterReplayAggregateCostSummary([]routerreplay.RoutingRecord{test.record}).Coverage
			require.Equal(t, refused, coverage.RefusedRecords == 1, "the cost totals")
			require.Equal(t, test.disposition == store.DispositionUnanswered, coverage.UnansweredRecords == 1, "the cost totals")
			markers := replayRunCallMarkers(test.record)
			require.Equal(t, refused, slices.Contains(markers, routerreplay.RunMarkerBlock), "the run's markers %v", markers)
			require.Equal(t, !refused, slices.Contains(markers, routerreplay.RunMarkerFailure), "the run's markers %v", markers)
		})
	}
}
