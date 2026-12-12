package extproc

import (
	"fmt"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessionpolicy"
)

// A turn the session policy recorded nothing for, such as one from before the
// policy was on, is unrecorded: it is no fallback, and it leaves the fallback
// rate's denominator. Of the recorded turns, a fallback whose decision call
// failed counts as unavailable too.
func TestTheFallbackRateCountsTheTurnsThePolicyRecorded(t *testing.T) {
	recorder := routerreplay.NewRecorder(store.NewMemoryStore(50, 0))
	recorder.SetCapturePolicy(true, true, 0)
	router := &OpenAIRouter{ReplayStoreShared: true, ReplayRecorder: recorder}
	start := time.Now().Add(-10 * time.Minute).UTC()
	record := func(session string, index int, trace *sessionpolicy.Trace) routerreplay.RoutingRecord {
		record := routerreplay.RoutingRecord{
			ID: fmt.Sprintf("%s-%d", session, index), SessionID: session, TurnIndex: index, Timestamp: start.Add(time.Duration(index) * time.Minute),
			Recipe: "agent", Decision: "work", SelectedModel: "haiku", Agent: &store.AgentIdentity{Harness: store.HarnessOpenCode},
			LifecycleState: routerreplay.LifecycleCompleted, ResponseStatus: 200,
		}
		if trace != nil {
			record.SessionPolicy = routingMemoryTraceMap(t, *trace)
		}
		return record
	}
	trace := func(instruction int, fallbackCause string) *sessionpolicy.Trace {
		return &sessionpolicy.Trace{
			Version: 1, Mode: "observe", Instruction: instruction, Continuity: map[string]float64{"new": 0.9},
			Fallback: fallbackCause != "", FallbackCause: fallbackCause,
		}
	}
	for _, added := range []routerreplay.RoutingRecord{
		record("before", 0, nil), record("before", 1, nil), record("before", 2, nil),
		record("after", 0, trace(1, "")), record("after", 1, trace(2, sessionpolicy.FallbackUnavailable)),
		record("after", 2, trace(3, sessionpolicy.FallbackUnanswered)), record("after", 3, trace(4, "")),
	} {
		_, err := router.ReplayRecorder.AddRecord(added)
		require.NoError(t, err)
	}

	var fleet routerreplay.RoutingMemoryFleetView
	require.Equal(t, 200, replayAPIJSON(t, router, "/api/v1/observability/routing-memory/fleet", &fleet))
	require.Equal(t, 4, fleet.RecordedTurns)
	require.Equal(t, 3, fleet.UnrecordedTurns)
	require.InDelta(t, 0.5, fleet.FallbacksRate, 1e-9, "two of the four recorded turns fell back")
	require.InDelta(t, 0.25, fleet.UnavailableRate, 1e-9, "one because its decision call failed")

	var before, after routerreplay.RoutingMemorySessionView
	require.Equal(t, 200, replayAPIJSON(t, router, "/api/v1/observability/routing-memory/sessions/"+routingMemorySessionRef("before"), &before))
	require.Equal(t, 200, replayAPIJSON(t, router, "/api/v1/observability/routing-memory/sessions/"+routingMemorySessionRef("after"), &after))
	for _, turn := range before.Turns {
		require.Equal(t, sessionpolicy.SourceUnrecorded, turn.Source)
	}
	require.Equal(t, 0, before.Summary.Fallbacks)
	require.Equal(t, 0, before.Summary.Recorded)
	require.Equal(t, 4, after.Summary.Recorded)
	require.Equal(t, 2, after.Summary.Fallbacks)
	require.Equal(t, 1, after.Summary.Unavailable)
	require.Equal(t, sessionpolicy.SourceFallback, after.Turns[1].Source)
	require.Equal(t, sessionpolicy.FallbackUnavailable, after.Turns[1].FallbackCause)
	require.Equal(t, sessionpolicy.SourceSystemOne, after.Turns[3].Source)
}
