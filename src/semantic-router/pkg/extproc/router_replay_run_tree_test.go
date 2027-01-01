package extproc

import (
	"context"
	"fmt"
	"math/rand"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

// replayRunNewSteps is the steps of a trace an agent run reads, as the
// Postgres run projection keeps them: the response's, and the request's from
// its last group of assistant tool calls on, else from its last assistant turn
// on, else every one.
func replayRunNewSteps(steps []routerreplay.ToolTraceStep) []routerreplay.ToolTraceStep {
	isCall := func(step routerreplay.ToolTraceStep) bool {
		return step.Source == replayToolSourceRequest && step.Type == replayToolStepAssistantToolCall
	}
	cut, lastCall, lastTurn := 0, -1, -1
	for index, step := range steps {
		if isCall(step) {
			lastCall = index
		}
		if step.Source == replayToolSourceRequest && (step.Type == replayToolStepAssistantToolCall || step.Type == replayToolStepAssistantFinalResponse) {
			lastTurn = index
		}
	}
	switch {
	case lastCall >= 0:
		cut = lastCall
		for cut > 0 && isCall(steps[cut-1]) {
			cut--
		}
	case lastTurn >= 0:
		cut = lastTurn
	}
	var kept []routerreplay.ToolTraceStep
	for index, step := range steps {
		if step.Source != replayToolSourceRequest || index >= cut {
			kept = append(kept, step)
		}
	}
	return kept
}

// A run reads from a call's new steps what it reads from its whole trace: the
// results it sent, the tools it asked for and carried, and whether it
// answered, over random traces of every step kind and source.
func TestAReplayRunReadsTheSameFromEachCallsNewSteps(t *testing.T) {
	random := rand.New(rand.NewSource(8994))
	kinds := []string{replayToolStepAssistantToolCall, replayToolStepClientToolResult, replayToolStepAssistantFinalResponse, "user_message"}
	sources := []string{replayToolSourceRequest, replayToolSourceRequest, replayToolSourceRequest, "response"}
	for trial := range 2000 {
		var steps []routerreplay.ToolTraceStep
		for index := range random.Intn(24) {
			steps = append(steps, routerreplay.ToolTraceStep{
				Type: kinds[random.Intn(len(kinds))], Source: sources[random.Intn(len(sources))], ToolName: "bash",
				ToolCallID: fmt.Sprintf("call-%d", index%6), Status: []string{"", "succeeded", "failed"}[random.Intn(3)],
			})
		}
		full := routerreplay.RoutingRecord{ID: "call", ToolTrace: &routerreplay.ToolTrace{Steps: steps}}
		cut := routerreplay.RoutingRecord{ID: "call", ToolTrace: &routerreplay.ToolTrace{Steps: replayRunNewSteps(steps)}}
		want, got := newReplayRunEntry(full), newReplayRunEntry(cut)
		require.Equal(t, want.toolResults, got.toolResults, "trial %d: %+v", trial, steps)
		require.Equal(t, want.toolFailures, got.toolFailures, "trial %d: %+v", trial, steps)
		require.Equal(t, want.turnTools, got.turnTools, "trial %d: %+v", trial, steps)
		require.Equal(t, want.carriedTools, got.carriedTools, "trial %d: %+v", trial, steps)
		require.Equal(t, want.call.FinalAnswer, got.call.FinalAnswer, "trial %d: %+v", trial, steps)
	}
}

// runTreeReaderStore reads a session's run the way a database store does and
// counts the reads; block, when set, holds them until it closes.
type runTreeReaderStore struct {
	*store.MemoryStore
	mu    sync.Mutex
	reads int
	block chan struct{}
}

func (s *runTreeReaderStore) QueryRun(ctx context.Context, filters store.QueryFilters) ([]store.Record, error) {
	s.mu.Lock()
	s.reads++
	block := s.block
	s.mu.Unlock()
	if block != nil {
		<-block
	}
	records, err := s.List(ctx)
	if err != nil {
		return nil, err
	}
	var session []store.Record
	for _, record := range records {
		if record.SessionID == filters.SessionID {
			session = append(session, record)
		}
	}
	return session, nil
}

func (s *runTreeReaderStore) readCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.reads
}

func (s *runTreeReaderStore) setBlock(block chan struct{}) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.block = block
}

// longRunRecords is a coding agent's session of calls whose every request
// repeats the session's earlier tool turns, each trace as the Postgres run
// projection reads it: the call's new steps.
func longRunRecords(session string, calls int) []routerreplay.RoutingRecord {
	start := time.Now().UTC().Add(-time.Hour)
	records := make([]routerreplay.RoutingRecord, 0, calls)
	var history []routerreplay.ToolTraceStep
	for index := range calls {
		id := fmt.Sprintf("call-%d", index)
		steps := replayRunNewSteps(append(slices.Clone(history), routerreplay.ToolTraceStep{Type: replayToolStepAssistantToolCall, Source: "response", ToolName: "bash", ToolCallID: id}))
		records = append(records, routerreplay.RoutingRecord{
			ID: fmt.Sprintf("%s-%05d", session, index), SessionID: session, Timestamp: start.Add(time.Duration(index) * time.Second),
			SelectedModel: "qwen", LifecycleState: routerreplay.LifecycleCompleted, ResponseStatus: 200,
			Agent: &store.AgentIdentity{Harness: store.HarnessClaudeCode}, ToolTrace: &routerreplay.ToolTrace{Steps: steps},
		})
		history = append(history,
			routerreplay.ToolTraceStep{Type: replayToolStepAssistantToolCall, Source: replayToolSourceRequest, ToolName: "bash", ToolCallID: id},
			routerreplay.ToolTraceStep{Type: replayToolStepClientToolResult, Source: replayToolSourceRequest, ToolName: "bash", ToolCallID: id, Status: "succeeded"})
	}
	return records
}

func runTreeRouter(t testing.TB, records []routerreplay.RoutingRecord) (*OpenAIRouter, *runTreeReaderStore) {
	t.Helper()
	reader := &runTreeReaderStore{MemoryStore: store.NewMemoryStore(len(records)+10, 0)}
	recorder := routerreplay.NewRecorder(reader)
	recorder.SetCapturePolicy(true, true, 0)
	for _, record := range records {
		if _, err := recorder.AddRecord(record); err != nil {
			t.Fatal(err)
		}
	}
	return &OpenAIRouter{ReplayStoreShared: true, ReplayRecorder: recorder}, reader
}

// While a session's refresh runs, however long, reads answer at once from its
// last tree; the refresh's result serves the reads after it.
func TestTheRunTreeServesTheLastReadWhileARefreshRuns(t *testing.T) {
	router, reader := runTreeRouter(t, longRunRecords("long", 20))
	const path = "/api/v1/observability/replays/run?session_id=long"
	var first routerreplay.RunResponse
	require.Equal(t, 200, replayAPIJSON(t, router, path, &first))
	require.NotEmpty(t, first.RefreshedAt)
	require.Len(t, first.Calls, 20)

	previous := replayWindowScanTTL
	replayWindowScanTTL = 0
	t.Cleanup(func() { replayWindowScanTTL = previous })
	release := make(chan struct{})
	reader.setBlock(release)
	for range 3 {
		start := time.Now()
		var served routerreplay.RunResponse
		require.Equal(t, 200, replayAPIJSON(t, router, path, &served))
		require.Less(t, time.Since(start), time.Second, "a read waited on the refresh")
		require.Equal(t, first.RefreshedAt, served.RefreshedAt)
		require.Len(t, served.Calls, 20)
	}
	require.Eventually(t, func() bool { return reader.readCount() >= 2 }, 5*time.Second, time.Millisecond, "the refresh started")
	require.Equal(t, 2, reader.readCount(), "one refresh at a time")
	reader.setBlock(nil)
	close(release)
	require.Eventually(t, func() bool {
		var served routerreplay.RunResponse
		return replayAPIJSON(t, router, path, &served) == 200 && reader.readCount() >= 3
	}, 5*time.Second, 20*time.Millisecond)
}

// A session without records is a 404 that keeps no tree: its first records
// show at the next read.
func TestARunTreeNotFoundIsNotKept(t *testing.T) {
	router, reader := runTreeRouter(t, longRunRecords("long", 2))
	const path = "/api/v1/observability/replays/run?session_id=later"
	var missing map[string]any
	require.Equal(t, 404, replayAPIJSON(t, router, path, &missing))
	for _, record := range longRunRecords("later", 3) {
		_, err := router.ReplayRecorder.AddRecord(record)
		require.NoError(t, err)
	}
	var run routerreplay.RunResponse
	require.Equal(t, 200, replayAPIJSON(t, router, path, &run))
	require.Len(t, run.Calls, 3)
	require.Equal(t, 2, reader.readCount())
}

// At most replayRunTreeEntries sessions keep a tree.
func TestRunTreesStayBounded(t *testing.T) {
	var records []routerreplay.RoutingRecord
	for index := range replayRunTreeEntries + 4 {
		records = append(records, longRunRecords(fmt.Sprintf("session-%d", index), 2)...)
	}
	router, _ := runTreeRouter(t, records)
	for index := range replayRunTreeEntries + 4 {
		var run routerreplay.RunResponse
		require.Equal(t, 200, replayAPIJSON(t, router, fmt.Sprintf("/api/v1/observability/replays/run?session_id=session-%d", index), &run))
	}
	router.replayRunTrees.mu.Lock()
	defer router.replayRunTrees.mu.Unlock()
	require.LessOrEqual(t, len(router.replayRunTrees.entries), replayRunTreeEntries)
}

// A long session's run tree: building it from the session's records, and the
// reads its tree then serves.
func BenchmarkReplayRunTreeLongSession(b *testing.B) {
	router, _ := runTreeRouter(b, longRunRecords("long", 1500))
	b.Run("build 1500 calls", func(b *testing.B) {
		for range b.N {
			if _, err := router.buildRouterReplayRunTree(context.Background(), "long"); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("read the kept tree", func(b *testing.B) {
		router.handleRouterReplayAPI(context.Background(), "GET", "/api/v1/observability/replays/run?session_id=long")
		b.ResetTimer()
		for range b.N {
			if response := router.handleRouterReplayAPI(context.Background(), "GET", "/api/v1/observability/replays/run?session_id=long"); response.GetImmediateResponse().GetStatus().GetCode() != 200 {
				b.Fatal("the tree did not answer 200")
			}
		}
	})
}
