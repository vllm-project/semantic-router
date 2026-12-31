package extproc

import (
	"encoding/json"
	"fmt"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessionpolicy"
)

// routingMemoryTraceMap is a session policy decision as Replay records it.
func routingMemoryTraceMap(t *testing.T, trace sessionpolicy.Trace) map[string]interface{} {
	t.Helper()
	encoded, err := json.Marshal(trace)
	require.NoError(t, err)
	var mapped map[string]interface{}
	require.NoError(t, json.Unmarshal(encoded, &mapped))
	return map[string]interface{}{"utility": mapped}
}

// newRoutingMemoryRouter records two sessions in Replay: a Claude Code
// session of four turns (a plan, a failing loop, a side question on another
// model, a return), and a one-turn Codex session.
func newRoutingMemoryRouter(t *testing.T) *OpenAIRouter {
	t.Helper()
	recorder := routerreplay.NewRecorder(store.NewMemoryStore(50, 0))
	recorder.SetCapturePolicy(true, true, 0)
	router := &OpenAIRouter{ReplayStoreShared: true, ReplayRecorder: recorder}
	start := time.Now().Add(-10 * time.Minute).UTC()
	tokens := func(value int) *int { return &value }
	cost := 0.012
	continuing := map[string]float64{"continues": 0.9, "related": 0.05, "returns": 0.02, "new": 0.03}
	turn := func(session string, index, segment int, role, model string, continuity, feedback map[string]float64, evidence sessionpolicy.Evidence, chosen string) routerreplay.RoutingRecord {
		trace := sessionpolicy.Trace{
			Version: 1, Mode: "observe", Instruction: index + 1, Segment: segment, Role: role, Complexity: "medium", MarginUSD: 0.15,
			Continuity: continuity, Feedback: feedback, Evidence: evidence, Chosen: chosen, Margin: 0.3,
			Actions: map[string]sessionpolicy.Terms{"keep": {U: 0.4}, chosen: {U: 0.7, Cache: 0.06}},
		}
		return routerreplay.RoutingRecord{
			ID: fmt.Sprintf("%s-%d", session, index), SessionID: session, TurnIndex: index, Timestamp: start.Add(time.Duration(index) * time.Minute),
			Recipe: "agent", Decision: "session", SelectedModel: model, Prompt: "Secret instruction text " + session,
			Agent: &store.AgentIdentity{Harness: store.HarnessClaudeCode}, LifecycleState: routerreplay.LifecycleCompleted, ResponseStatus: 200,
			PromptTokens: tokens(30000), CachedPromptTokens: tokens(20000), CacheWriteTokens: tokens(9000), CompletionTokens: tokens(500),
			ActualCost: &cost, SessionPolicy: routingMemoryTraceMap(t, trace),
		}
	}
	records := []routerreplay.RoutingRecord{
		turn("claude-1", 0, 1, "plan", "haiku", map[string]float64{"new": 0.97}, nil, sessionpolicy.Evidence{}, "keep"),
		turn("claude-1", 1, 1, "work", "haiku", continuing, map[string]float64{"negative-explicit": 0.1, "neutral": 0.9}, sessionpolicy.Evidence{}, "keep"),
		turn("claude-1", 2, 2, "ask", "sonnet", map[string]float64{"new": 0.95}, map[string]float64{"negative-explicit": 0.8, "neutral": 0.2},
			sessionpolicy.Evidence{ToolResults: 4, ToolFailures: 2, Test: "fail"}, "model_up"),
		turn("claude-1", 3, 1, "work", "haiku", map[string]float64{"returns": 0.9}, map[string]float64{"neutral": 0.9}, sessionpolicy.Evidence{}, "return"),
	}
	// The Codex session's one instruction had nothing to score, and the
	// decision model answered its continuity but left its feedback out.
	codex := turn("codex-1", 0, 1, "plan", "sonnet", nil, nil, sessionpolicy.Evidence{}, "")
	codex.Agent = &store.AgentIdentity{Harness: store.HarnessCodex}
	codex.SessionPolicy = routingMemoryTraceMap(t, sessionpolicy.Trace{
		Version: 1, Mode: "observe", Instruction: 1, Segment: 1, Continuity: map[string]float64{"new": 0.9}, Fallback: true,
	})
	records = append(records, codex)
	// A tool turn of the first instruction: one more request of turn 0.
	toolTurn := records[0]
	toolTurn.ID, toolTurn.Timestamp, toolTurn.SessionPolicy = "claude-1-tool", toolTurn.Timestamp.Add(10*time.Second), nil
	records = append(records, toolTurn)
	for _, record := range records {
		_, err := router.ReplayRecorder.AddRecord(record)
		require.NoError(t, err)
	}
	return router
}

// The session list summarizes each session from its records; a page of one
// points at the next.
func TestTheRoutingMemoryListsSessions(t *testing.T) {
	router := newRoutingMemoryRouter(t)
	var list routerreplay.RoutingMemorySessionList
	require.Equal(t, 200, replayAPIJSON(t, router, "/api/v1/observability/routing-memory/sessions?sort=turns", &list))
	require.Len(t, list.Sessions, 2)
	claude := list.Sessions[0]
	require.Equal(t, "claude_code", claude.Harness)
	require.Equal(t, 4, claude.Turns)
	require.Equal(t, 5, claude.Requests)
	require.Equal(t, 2, claude.Switches, "haiku to sonnet and back")
	require.Equal(t, 1, claude.Escalations)
	require.Equal(t, 2, claude.Segments)
	require.Len(t, claude.SessionRef, 16)
	require.True(t, claude.Live)
	require.Greater(t, claude.CostUSD.Actual, 0.0)
	require.Zero(t, claude.Fallbacks, "the first instruction's answers are recorded though it had nothing to score")
	require.Equal(t, 1, list.Sessions[1].Fallbacks)
	require.Nil(t, list.NextCursor)

	require.Equal(t, 200, replayAPIJSON(t, router, "/api/v1/observability/routing-memory/sessions?sort=turns&limit=1", &list))
	require.Len(t, list.Sessions, 1)
	require.NotNil(t, list.NextCursor)
	require.Equal(t, 200, replayAPIJSON(t, router, "/api/v1/observability/routing-memory/sessions?sort=turns&limit=1&cursor="+*list.NextCursor, &list))
	require.Equal(t, "codex", list.Sessions[0].Harness)
	require.Equal(t, 200, replayAPIJSON(t, router, "/api/v1/observability/routing-memory/sessions?min_turns=2", &list))
	require.Len(t, list.Sessions, 1)
}

// A session's view has a turn per user instruction: its answers, the policy's
// decision and its utilities, the tool and test results of its loop as the
// next turn read them, and its outcome; its tasks with the return between
// them; and no text from the conversation.
func TestTheRoutingMemoryShowsASession(t *testing.T) {
	router := newRoutingMemoryRouter(t)
	var list routerreplay.RoutingMemorySessionList
	require.Equal(t, 200, replayAPIJSON(t, router, "/api/v1/observability/routing-memory/sessions?sort=turns", &list))
	var view routerreplay.RoutingMemorySessionView
	require.Equal(t, 200, replayAPIJSON(t, router, "/api/v1/observability/routing-memory/sessions/"+list.Sessions[0].SessionRef, &view))
	require.Len(t, view.Turns, 4)
	second := view.Turns[1]
	require.Equal(t, 0.9, second.Continuity["continues"])
	require.Equal(t, "work", second.Role)
	require.NotNil(t, second.HysteresisBand)
	require.InDelta(t, 0.55, second.HysteresisBand[0], 1e-9)
	require.InDelta(t, 0.85, second.HysteresisBand[1], 1e-9)
	require.Equal(t, sessionpolicy.SourceSystemOne, second.Source)
	require.Equal(t, 2, second.Deterministic.ToolFailures, "the loop's failures, as the next instruction read them")
	require.Equal(t, "fail", second.Deterministic.Test)
	require.NotNil(t, second.Outcome.Feedback)
	require.Equal(t, "negative-explicit", *second.Outcome.Feedback)
	third := view.Turns[2]
	require.Equal(t, "model_up", third.Chosen)
	require.Contains(t, third.Utilities, "model_up")
	require.Equal(t, 2, third.SegmentID)
	require.True(t, view.Turns[3].Outcome.SessionEnd)
	require.Len(t, view.Segments, 2)
	require.Equal(t, "plan", view.Segments[0].Role0)
	require.Equal(t, "ask", view.Segments[1].Role0)
	require.Equal(t, []int{2}, view.Segments[0].ReturnsFrom)
	require.Equal(t, "open", view.Segments[0].Status)
	require.Equal(t, "left", view.Segments[1].Status)
	require.Equal(t, 2, view.Turns[0].Requests)
	require.NotEmpty(t, view.Transitions)

	encoded, err := json.Marshal(view)
	require.NoError(t, err)
	require.NotContains(t, string(encoded), "Secret instruction text")
	require.NotContains(t, string(encoded), "claude-1\"")

	require.Equal(t, 404, replayAPIJSON(t, router, "/api/v1/observability/routing-memory/sessions/0000000000000000", &view))
}

// The fleet view counts switching per harness and bins the feedback and
// continuity answers against what the judged turn's tools and task showed.
func TestTheRoutingMemoryAggregatesTheFleet(t *testing.T) {
	router := newRoutingMemoryRouter(t)
	var fleet routerreplay.RoutingMemoryFleetView
	require.Equal(t, 200, replayAPIJSON(t, router, "/api/v1/observability/routing-memory/fleet", &fleet))
	require.Len(t, fleet.Switching, 2)
	require.Equal(t, "claude_code", fleet.Switching[0].Group)
	require.InDelta(t, 0.5, fleet.Switching[0].SwitchRate, 1e-9)
	require.Len(t, fleet.Stickiness, 4)
	require.InDelta(t, 0.2, fleet.FallbacksRate, 1e-9, "one of five instructions had a fallback")
	require.NotEmpty(t, fleet.Calibration)
	answers := map[string]bool{}
	for _, row := range fleet.Calibration {
		answers[row.Answer] = true
	}
	require.True(t, answers["feedback"])
	require.True(t, answers["continuity"])
}

// The mock is the contract's sample: a six-turn session of two tasks, a list
// of three sessions and a fleet view, under the field names clients read.
func TestTheRoutingMemoryMockFollowsTheContract(t *testing.T) {
	router := &OpenAIRouter{}
	var mock routerreplay.RoutingMemoryMock
	require.Equal(t, 200, replayAPIJSON(t, router, "/api/v1/observability/routing-memory/mock", &mock))
	require.Len(t, mock.Session.Turns, 6)
	require.Len(t, mock.Session.Segments, 2)
	require.Len(t, mock.Sessions.Sessions, 3)
	encoded, err := json.Marshal(mock)
	require.NoError(t, err)
	for _, field := range []string{`"session_ref"`, `"p_warm_at_turn"`, `"hysteresis_band"`, `"opener_resolved_last"`, `"escalations_per_turn"`, `"observed_negative_rate"`, `"next_cursor"`} {
		require.Contains(t, string(encoded), field, "the mock has no %s", field)
	}
}
