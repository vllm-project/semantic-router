package extproc

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

// routingMemoryReaderStore is a memory store that also reads routing memory
// the way a database store does, and counts what it is asked.
type routingMemoryReaderStore struct {
	*store.MemoryStore
	mu         sync.Mutex
	scans      []store.QueryFilters
	sessionIDs int
	listedIn   []store.QueryFilters
	// block, when set, holds a window's scan (not one session's) until it
	// closes.
	block chan struct{}
}

func (s *routingMemoryReaderStore) scanFilters() []store.QueryFilters {
	s.mu.Lock()
	defer s.mu.Unlock()
	return slices.Clone(s.scans)
}

func (s *routingMemoryReaderStore) ScanRoutingMemory(ctx context.Context, filters store.QueryFilters, visit func(store.Record) error) error {
	s.mu.Lock()
	s.scans = append(s.scans, filters)
	block := s.block
	s.mu.Unlock()
	if block != nil && filters.SessionID == "" {
		<-block
	}
	records, err := s.List(ctx)
	if err != nil {
		return err
	}
	for _, record := range records {
		if record.SessionID == "" || (filters.SessionID != "" && record.SessionID != filters.SessionID) {
			continue
		}
		if err := visit(record); err != nil {
			return err
		}
	}
	return nil
}

func (s *routingMemoryReaderStore) SessionIDs(ctx context.Context, filters store.QueryFilters) ([]string, error) {
	s.mu.Lock()
	s.sessionIDs++
	s.listedIn = append(s.listedIn, filters)
	s.mu.Unlock()
	records, err := s.List(ctx)
	if err != nil {
		return nil, err
	}
	seen := map[string]bool{}
	var ids []string
	for _, record := range records {
		if record.SessionID != "" && !seen[record.SessionID] {
			seen[record.SessionID] = true
			ids = append(ids, record.SessionID)
		}
	}
	return ids, nil
}

// readerRoutingMemoryRouter is newRoutingMemoryRouter's Replay behind a store
// that reads routing memory itself.
func readerRoutingMemoryRouter(t *testing.T) (*OpenAIRouter, *routingMemoryReaderStore) {
	t.Helper()
	records := newRoutingMemoryRouter(t).ReplayRecorder.ListAllRecords()
	reader := &routingMemoryReaderStore{MemoryStore: store.NewMemoryStore(50, 0)}
	recorder := routerreplay.NewRecorder(reader)
	recorder.SetCapturePolicy(true, true, 0)
	for _, record := range records {
		_, err := recorder.AddRecord(record)
		require.NoError(t, err)
	}
	return &OpenAIRouter{ReplayStoreShared: true, ReplayRecorder: recorder}, reader
}

func routingMemoryJSON(t *testing.T, router *OpenAIRouter, path string) string {
	t.Helper()
	var body json.RawMessage
	require.Equal(t, 200, replayAPIJSON(t, router, path, &body))
	return string(body)
}

// withoutScanInfo drops when a view's scan ran, which two routers' scans don't
// share.
func withoutScanInfo(t *testing.T, body string) string {
	t.Helper()
	var view map[string]any
	require.NoError(t, json.Unmarshal([]byte(body), &view))
	delete(view, "refreshed_at")
	delete(view, "since")
	out, err := json.Marshal(view)
	require.NoError(t, err)
	return string(out)
}

// A store that reads routing memory itself answers every view as the full
// metadata scan does.
func TestTheRoutingMemoryReadsTheSameThroughTheNarrowScan(t *testing.T) {
	plain := newRoutingMemoryRouter(t)
	narrow, _ := readerRoutingMemoryRouter(t)
	for _, path := range []string{
		"/api/v1/observability/routing-memory/sessions?sort=turns",
		"/api/v1/observability/routing-memory/sessions/" + routingMemorySessionRef("claude-1"),
		"/api/v1/observability/routing-memory/fleet",
	} {
		require.JSONEq(t, withoutScanInfo(t, routingMemoryJSON(t, plain, path)), withoutScanInfo(t, routingMemoryJSON(t, narrow, path)), path)
	}
}

// One session's view reads that session alone; an unknown ref is a 404
// without a scan.
func TestARoutingMemorySessionViewReadsOneSession(t *testing.T) {
	router, reader := readerRoutingMemoryRouter(t)
	routingMemoryJSON(t, router, "/api/v1/observability/routing-memory/sessions/"+routingMemorySessionRef("codex-1"))
	require.Equal(t, 1, reader.sessionIDs)
	require.Len(t, reader.scanFilters(), 1)
	require.Equal(t, "codex-1", reader.scans[0].SessionID)
	require.True(t, reader.scans[0].Since.IsZero(), "a session's view reads all of the session")
	require.WithinDuration(t, time.Now().Add(-routingMemoryDefaultWindow), reader.listedIn[0].Since, time.Minute,
		"the session is looked up among the window's")

	var missing map[string]any
	require.Equal(t, 404, replayAPIJSON(t, router, "/api/v1/observability/routing-memory/sessions/0000000000000000", &missing))
	require.Len(t, reader.scanFilters(), 1)
}

// The calls of one page load share a scan; a scan older than the TTL is
// replaced in the background.
func TestTheRoutingMemoryReusesARecentScan(t *testing.T) {
	router, reader := readerRoutingMemoryRouter(t)
	routingMemoryJSON(t, router, "/api/v1/observability/routing-memory/sessions")
	routingMemoryJSON(t, router, "/api/v1/observability/routing-memory/fleet")
	require.Len(t, reader.scanFilters(), 1)

	previous := replayWindowScanTTL
	replayWindowScanTTL = 0
	t.Cleanup(func() { replayWindowScanTTL = previous })
	routingMemoryJSON(t, router, "/api/v1/observability/routing-memory/sessions")
	require.Eventually(t, func() bool { return len(reader.scanFilters()) == 2 }, 5*time.Second, 10*time.Millisecond)
}

// Every instant since names is a window of its own, so a router keeps the scans
// of a bounded number of windows and drops the least recently read one.
func TestTheRoutingMemoryKeepsABoundedNumberOfScans(t *testing.T) {
	router, reader := readerRoutingMemoryRouter(t)
	read := func(second int) {
		routingMemoryJSON(t, router, fmt.Sprintf("/api/v1/observability/routing-memory/sessions?since=2026-12-01T00:00:%02dZ", second))
	}
	for second := range replayWindowScanEntries + 1 {
		read(second)
	}
	read(replayWindowScanEntries)
	require.Len(t, reader.scanFilters(), replayWindowScanEntries+1, "the latest window lost its scan")
	read(0)
	require.Len(t, reader.scanFilters(), replayWindowScanEntries+2, "the least recently read window still has its scan")
}

// While a window's refresh runs, however long, reads answer at once from its
// last finished scan; the refresh's result serves the reads after it.
func TestTheRoutingMemoryServesTheLastScanWhileARefreshRuns(t *testing.T) {
	router, reader := readerRoutingMemoryRouter(t)
	const sessions = "/api/v1/observability/routing-memory/sessions"
	var first routerreplay.RoutingMemorySessionList
	require.Equal(t, 200, replayAPIJSON(t, router, sessions, &first))
	require.NotEmpty(t, first.RefreshedAt)

	previous, previousCold := replayWindowScanTTL, routingMemoryColdWait
	replayWindowScanTTL, routingMemoryColdWait = 0, 50*time.Millisecond
	t.Cleanup(func() { replayWindowScanTTL, routingMemoryColdWait = previous, previousCold })
	release := make(chan struct{})
	reader.mu.Lock()
	reader.block = release
	reader.mu.Unlock()
	for range 3 {
		start := time.Now()
		var served routerreplay.RoutingMemorySessionList
		require.Equal(t, 200, replayAPIJSON(t, router, sessions, &served))
		require.Less(t, time.Since(start), time.Second, "a read waited on the refresh")
		require.Equal(t, first.RefreshedAt, served.RefreshedAt)
		require.Len(t, served.Sessions, len(first.Sessions))
	}
	// The refresh scans in the background, so the reads can all answer
	// before it reaches the store.
	require.Eventually(t, func() bool { return len(reader.scanFilters()) >= 2 }, 5*time.Second, time.Millisecond, "the refresh started")
	require.Len(t, reader.scanFilters(), 2, "one refresh at a time")
	time.Sleep(2 * routingMemoryColdWait)
	reader.mu.Lock()
	reader.block = nil
	reader.mu.Unlock()
	close(release)
	require.Eventually(t, func() bool {
		var served routerreplay.RoutingMemorySessionList
		return replayAPIJSON(t, router, sessions, &served) == 200 && len(reader.scanFilters()) >= 3
	}, 5*time.Second, 20*time.Millisecond)
}

// A window's first read waits for its scan only briefly, then answers 503;
// the scan goes on and serves the next read.
func TestTheRoutingMemoryFirstReadAnswers503WhileWarming(t *testing.T) {
	router, reader := readerRoutingMemoryRouter(t)
	previousCold := routingMemoryColdWait
	routingMemoryColdWait = 50 * time.Millisecond
	t.Cleanup(func() { routingMemoryColdWait = previousCold })
	release := make(chan struct{})
	reader.block = release
	var warming map[string]any
	start := time.Now()
	require.Equal(t, 503, replayAPIJSON(t, router, "/api/v1/observability/routing-memory/fleet", &warming))
	require.Less(t, time.Since(start), time.Second)
	reader.mu.Lock()
	reader.block = nil
	reader.mu.Unlock()
	close(release)
	require.Eventually(t, func() bool {
		var fleet routerreplay.RoutingMemoryFleetView
		return replayAPIJSON(t, router, "/api/v1/observability/routing-memory/fleet", &fleet) == 200 && fleet.RefreshedAt != ""
	}, 5*time.Second, 20*time.Millisecond)
	require.Len(t, reader.scanFilters(), 1, "the 503 didn't start a second scan")
}

// The session list and the fleet read the last 24 h unless since names a
// window or an instant; the window reaches the store as Since.
func TestTheRoutingMemoryWindow(t *testing.T) {
	for _, tc := range []struct {
		query string
		since func() time.Time
	}{
		{"", func() time.Time { return time.Now().Add(-24 * time.Hour) }},
		{"?since=7d", func() time.Time { return time.Now().Add(-7 * 24 * time.Hour) }},
		{"?since=90m", func() time.Time { return time.Now().Add(-90 * time.Minute) }},
		{"?since=2026-12-01T00:00:00Z", func() time.Time { return time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC) }},
	} {
		router, reader := readerRoutingMemoryRouter(t)
		var list routerreplay.RoutingMemorySessionList
		require.Equal(t, 200, replayAPIJSON(t, router, "/api/v1/observability/routing-memory/sessions"+tc.query, &list), tc.query)
		scans := reader.scanFilters()
		require.Len(t, scans, 1, tc.query)
		require.WithinDuration(t, tc.since(), scans[0].Since, time.Minute, tc.query)
		since, err := time.Parse(time.RFC3339, list.Since)
		require.NoError(t, err, tc.query)
		require.WithinDuration(t, scans[0].Since, since, time.Second, tc.query)
	}
	router, _ := readerRoutingMemoryRouter(t)
	for _, bad := range []string{"yesterday", "0d", "-5h", "7"} {
		var refused map[string]any
		require.Equal(t, 400, replayAPIJSON(t, router, "/api/v1/observability/routing-memory/fleet?since="+bad, &refused), bad)
	}
}
