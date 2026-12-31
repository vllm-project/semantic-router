package extproc

import (
	"context"
	"encoding/json"
	"math"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

// runListReaderStore is a memory store that reads the runs list the way a
// database store does: it filters on Since and the session in its scan,
// leaves the prompts out, reads them only when asked, and counts both.
type runListReaderStore struct {
	*store.MemoryStore
	mu          sync.Mutex
	scans       []store.QueryFilters
	promptReads [][]string
	// block, when set, holds a scan until it closes.
	block chan struct{}
}

func (s *runListReaderStore) scanFilters() []store.QueryFilters {
	s.mu.Lock()
	defer s.mu.Unlock()
	return slices.Clone(s.scans)
}

func (s *runListReaderStore) setBlock(block chan struct{}) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.block = block
}

func (s *runListReaderStore) ScanRunList(ctx context.Context, filters store.QueryFilters, visit func(store.Record) error) error {
	s.mu.Lock()
	s.scans = append(s.scans, filters)
	block := s.block
	s.mu.Unlock()
	if block != nil {
		<-block
	}
	records, err := s.List(ctx)
	if err != nil {
		return err
	}
	for _, record := range records {
		if record.Timestamp.Before(filters.Since) || (filters.HasSession && record.SessionID == "") {
			continue
		}
		record.Prompt = ""
		if err := visit(record); err != nil {
			return err
		}
	}
	return nil
}

func (s *runListReaderStore) RecordPrompts(ctx context.Context, ids []string) (map[string]string, error) {
	s.mu.Lock()
	s.promptReads = append(s.promptReads, slices.Clone(ids))
	s.mu.Unlock()
	prompts := map[string]string{}
	for _, id := range ids {
		if record, found, err := s.Get(ctx, id); err != nil {
			return nil, err
		} else if found {
			prompts[id] = record.Prompt
		}
	}
	return prompts, nil
}

// windowRunRouter holds a run an hour old and one three days old, behind a
// store that reads the runs list itself.
func windowRunRouter(t *testing.T) (*OpenAIRouter, *runListReaderStore) {
	t.Helper()
	reader := &runListReaderStore{MemoryStore: store.NewMemoryStore(20, 0)}
	recorder := routerreplay.NewRecorder(reader)
	recorder.SetCapturePolicy(true, true, 0)
	now := time.Now().UTC()
	for _, record := range []routerreplay.RoutingRecord{
		{ID: "recent-1", SessionID: "recent", Timestamp: now.Add(-time.Hour), Prompt: "fix the build", SelectedModel: "small", LifecycleState: routerreplay.LifecycleCompleted},
		{ID: "recent-2", SessionID: "recent", Timestamp: now.Add(-50 * time.Minute), SelectedModel: "large", LifecycleState: routerreplay.LifecycleCompleted},
		{ID: "older-1", SessionID: "older", Timestamp: now.Add(-72 * time.Hour), Prompt: "write the docs", SelectedModel: "small", LifecycleState: routerreplay.LifecycleCompleted},
		{ID: "no-session", Timestamp: now.Add(-time.Minute), SelectedModel: "small", LifecycleState: routerreplay.LifecycleCompleted},
	} {
		_, err := recorder.AddRecord(record)
		require.NoError(t, err)
	}
	return &OpenAIRouter{ReplayStoreShared: true, ReplayRecorder: recorder}, reader
}

func runSessions(runs routerreplay.RunListResponse) []string {
	ids := make([]string, 0, len(runs.Data))
	for _, run := range runs.Data {
		ids = append(ids, run.SessionID)
	}
	return ids
}

// The runs list reads the last 24 h unless since names a window or an
// instant; the window reaches the store as Since, with the records that have
// no session left out there too, and the answer says which scan it is.
func TestTheRunsListWindow(t *testing.T) {
	threeDaysAndAnHour := time.Now().UTC().Add(-73 * time.Hour).Format(time.RFC3339)
	for _, tc := range []struct {
		query    string
		window   time.Duration
		sessions []string
	}{
		{"", 24 * time.Hour, []string{"recent"}},
		{"?since=7d", 7 * 24 * time.Hour, []string{"recent", "older"}},
		{"?since=90m", 90 * time.Minute, []string{"recent"}},
		{"?since=" + threeDaysAndAnHour, 73 * time.Hour, []string{"recent", "older"}},
	} {
		router, reader := windowRunRouter(t)
		var runs routerreplay.RunListResponse
		require.Equal(t, 200, replayAPIJSON(t, router, routerReplayRunsPath+tc.query, &runs), tc.query)
		require.Equal(t, tc.sessions, runSessions(runs), tc.query)
		scans := reader.scanFilters()
		require.Len(t, scans, 1, tc.query)
		require.WithinDuration(t, time.Now().Add(-tc.window), scans[0].Since, time.Minute, tc.query)
		require.True(t, scans[0].HasSession, tc.query)
		since, err := time.Parse(time.RFC3339, runs.Since)
		require.NoError(t, err, tc.query)
		require.WithinDuration(t, scans[0].Since, since, time.Second, tc.query)
		refreshed, err := time.Parse(time.RFC3339, runs.RefreshedAt)
		require.NoError(t, err, tc.query)
		require.WithinDuration(t, time.Now(), refreshed, time.Minute, tc.query)
	}

	router, _ := windowRunRouter(t)
	var invalid map[string]any
	require.Equal(t, 400, replayAPIJSON(t, router, routerReplayRunsPath+"?since=yesterday", &invalid))
}

// A store that reads the runs list itself, without the prompts, answers every
// page as the full metadata scan does, the tasks included.
func TestTheRunsListReadsTheSameThroughTheNarrowScan(t *testing.T) {
	plain, _ := newReplayRunRouter(t)
	reader := &runListReaderStore{MemoryStore: store.NewMemoryStore(20, 0)}
	recorder := routerreplay.NewRecorder(reader)
	recorder.SetCapturePolicy(true, true, 0)
	for _, record := range plain.ReplayRecorder.ListAllRecords() {
		_, err := recorder.AddRecord(record)
		require.NoError(t, err)
	}
	narrow := &OpenAIRouter{ReplayStoreShared: true, ReplayRecorder: recorder}
	for _, path := range []string{replayRunsEver, replayRunsEver + "&limit=1&offset=1", replayRunsEver + "&model=large"} {
		var want, got routerreplay.RunListResponse
		require.Equal(t, 200, replayAPIJSON(t, plain, path, &want), path)
		require.Equal(t, 200, replayAPIJSON(t, narrow, path, &got), path)
		want.RefreshedAt, got.RefreshedAt, want.Since, got.Since = "", "", "", ""
		roundRunTotals(want.Data)
		roundRunTotals(got.Data)
		require.Equal(t, want, got, path)
	}
	require.NotEmpty(t, reader.promptReads, "the narrow scan read its tasks")
}

// roundRunTotals rounds the runs' spend, which scans in another order sum in
// another order.
func roundRunTotals(runs []routerreplay.RunSummary) {
	for index := range runs {
		for currency := range runs[index].Cost.ByCurrency {
			total := &runs[index].Cost.ByCurrency[currency].Total
			*total = math.Round(*total*1e9) / 1e9
		}
	}
}

// An instant a client computes for a window reads that window's scan, so the
// instant moving on each minute starts no new scan.
func TestTheRunsListReadsAnInstantAsItsWindow(t *testing.T) {
	router, reader := windowRunRouter(t)
	var runs routerreplay.RunListResponse
	require.Equal(t, 200, replayAPIJSON(t, router, routerReplayRunsPath+"?since=90m", &runs))
	instant := time.Now().UTC().Truncate(time.Minute).Add(-90 * time.Minute).Format(time.RFC3339)
	require.Equal(t, 200, replayAPIJSON(t, router, routerReplayRunsPath+"?since="+instant, &runs))
	require.Len(t, reader.scanFilters(), 1)
}

// A run's task is read once per scan, with the prompts of its page alone.
func TestTheRunsListReadsEachTaskOnce(t *testing.T) {
	router, reader := windowRunRouter(t)
	for range 3 {
		var runs routerreplay.RunListResponse
		require.Equal(t, 200, replayAPIJSON(t, router, routerReplayRunsPath+"?since=7d&limit=1", &runs))
		require.Equal(t, "fix the build", runs.Data[0].Prompt)
	}
	reader.mu.Lock()
	defer reader.mu.Unlock()
	require.Equal(t, [][]string{{"recent-1"}}, reader.promptReads)
}

// While a window's refresh runs, however long, reads answer at once from its
// last finished scan; the refresh's result serves the reads after it.
func TestTheRunsListServesTheLastScanWhileARefreshRuns(t *testing.T) {
	router, reader := windowRunRouter(t)
	var first routerreplay.RunListResponse
	require.Equal(t, 200, replayAPIJSON(t, router, routerReplayRunsPath, &first))
	require.NotEmpty(t, first.RefreshedAt)

	previous := replayWindowScanTTL
	replayWindowScanTTL = 0
	t.Cleanup(func() { replayWindowScanTTL = previous })
	release := make(chan struct{})
	reader.setBlock(release)
	for range 3 {
		start := time.Now()
		var served routerreplay.RunListResponse
		require.Equal(t, 200, replayAPIJSON(t, router, routerReplayRunsPath, &served))
		require.Less(t, time.Since(start), time.Second, "a read waited on the refresh")
		require.Equal(t, first.RefreshedAt, served.RefreshedAt)
		require.Equal(t, runSessions(first), runSessions(served))
	}
	require.Eventually(t, func() bool { return len(reader.scanFilters()) >= 2 }, 5*time.Second, time.Millisecond, "the refresh started")
	require.Len(t, reader.scanFilters(), 2, "one refresh at a time")
	reader.setBlock(nil)
	close(release)
	require.Eventually(t, func() bool {
		var served routerreplay.RunListResponse
		return replayAPIJSON(t, router, routerReplayRunsPath, &served) == 200 && len(reader.scanFilters()) >= 3
	}, 5*time.Second, 20*time.Millisecond)
}

// A window's first read waits for its scan, and a caller that leaves first
// leaves the scan running for the next read.
func TestTheRunsListFirstReadWaitsForItsScan(t *testing.T) {
	router, reader := windowRunRouter(t)
	release := make(chan struct{})
	reader.setBlock(release)
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	response := router.handleRouterReplayAPI(ctx, "GET", routerReplayRunsPath).GetImmediateResponse()
	require.Equal(t, 500, int(response.GetStatus().GetCode()))

	done := make(chan []byte)
	go func() {
		done <- router.handleRouterReplayAPI(context.Background(), "GET", routerReplayRunsPath).GetImmediateResponse().GetBody()
	}()
	select {
	case <-done:
		t.Fatal("the first read answered before its scan finished")
	case <-time.After(50 * time.Millisecond):
	}
	reader.setBlock(nil)
	close(release)
	var runs routerreplay.RunListResponse
	require.NoError(t, json.Unmarshal(<-done, &runs))
	require.Equal(t, []string{"recent"}, runSessions(runs))
	require.Len(t, reader.scanFilters(), 1, "the reads shared one scan")
}

// Windows nobody reads are dropped, and at most replayWindowScanEntries keep
// a scan.
func TestReplayWindowScansStayBounded(t *testing.T) {
	var scans replayWindowScans[int]
	for index := range replayWindowScanEntries + 8 {
		value, _, err := scans.get(context.Background(), strings.Repeat("k", index+1), func(context.Context) (int, error) { return index, nil })
		require.NoError(t, err)
		require.Equal(t, index, value)
	}
	scans.mu.Lock()
	defer scans.mu.Unlock()
	require.LessOrEqual(t, len(scans.entries), replayWindowScanEntries)
	require.Contains(t, scans.entries, strings.Repeat("k", replayWindowScanEntries+8), "the latest window keeps its scan")
}

// More scans than the router keeps can run at once. As they finish, the least
// recently read are dropped, and their waiting readers still get the answer.
func TestReplayWindowScansStayBoundedAfterRunningAtOnce(t *testing.T) {
	var scans replayWindowScans[int]
	running := replayWindowScanEntries + 3
	key := func(index int) string { return strings.Repeat("k", index+1) }
	started, release, read := make(chan struct{}), make([]chan struct{}, running), make([]chan int, running)
	for index := range running {
		release[index], read[index] = make(chan struct{}), make(chan int, 1)
		go func() {
			value, _, err := scans.get(context.Background(), key(index), func(context.Context) (int, error) {
				started <- struct{}{}
				<-release[index]
				return index, nil
			})
			if err != nil {
				t.Error(err)
			}
			read[index] <- value
		}()
		<-started
	}
	for index := range running {
		close(release[index])
		require.Equal(t, index, <-read[index])
	}
	scans.mu.Lock()
	defer scans.mu.Unlock()
	require.Len(t, scans.entries, replayWindowScanEntries)
	for index := range running {
		_, kept := scans.entries[key(index)]
		require.Equal(t, index >= running-replayWindowScanEntries, kept, "window %d", index)
	}
}
