package extproc

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

// routingMemoryReaderStore is a memory store that also reads routing memory
// the way a database store does, and counts what it is asked.
type routingMemoryReaderStore struct {
	*store.MemoryStore
	scans      []store.QueryFilters
	sessionIDs int
}

func (s *routingMemoryReaderStore) ScanRoutingMemory(ctx context.Context, filters store.QueryFilters, visit func(store.Record) error) error {
	s.scans = append(s.scans, filters)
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

func (s *routingMemoryReaderStore) SessionIDs(ctx context.Context, _ store.QueryFilters) ([]string, error) {
	s.sessionIDs++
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
		require.JSONEq(t, routingMemoryJSON(t, plain, path), routingMemoryJSON(t, narrow, path), path)
	}
}

// One session's view reads that session alone; an unknown ref is a 404
// without a scan.
func TestARoutingMemorySessionViewReadsOneSession(t *testing.T) {
	router, reader := readerRoutingMemoryRouter(t)
	routingMemoryJSON(t, router, "/api/v1/observability/routing-memory/sessions/"+routingMemorySessionRef("codex-1"))
	require.Equal(t, 1, reader.sessionIDs)
	require.Len(t, reader.scans, 1)
	require.Equal(t, "codex-1", reader.scans[0].SessionID)

	var missing map[string]any
	require.Equal(t, 404, replayAPIJSON(t, router, "/api/v1/observability/routing-memory/sessions/0000000000000000", &missing))
	require.Len(t, reader.scans, 1)
}

// The calls of one page load share a scan; a scan older than the TTL is
// replaced.
func TestTheRoutingMemoryReusesARecentScan(t *testing.T) {
	router, reader := readerRoutingMemoryRouter(t)
	routingMemoryJSON(t, router, "/api/v1/observability/routing-memory/sessions")
	routingMemoryJSON(t, router, "/api/v1/observability/routing-memory/fleet")
	require.Len(t, reader.scans, 1)

	previous := routingMemoryScanTTL
	routingMemoryScanTTL = 0
	t.Cleanup(func() { routingMemoryScanTTL = previous })
	routingMemoryJSON(t, router, "/api/v1/observability/routing-memory/sessions")
	require.Len(t, reader.scans, 2)
}
