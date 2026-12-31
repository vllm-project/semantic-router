package sessiontelemetry

import (
	"errors"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// askedStore counts the reads of a store that keeps one session, and fails the
// next of them when failing is set.
type askedStore struct {
	fakeRouterSessionStateStore
	reads   int
	failing bool
}

func (s *askedStore) Load(id string) (RouterSessionSnapshot, bool, error) {
	s.reads++
	if s.failing {
		return RouterSessionSnapshot{}, false, errors.New("no answer")
	}
	return s.fakeRouterSessionStateStore.Load(id)
}

// A request reads the shared store's session once. After that it sees its own
// writes, and not what another Router records meanwhile, which the next request
// sees. A store that did not answer has told it nothing, so it is asked again.
func TestASessionReaderAsksTheStoreOnce(t *testing.T) {
	ResetRouterSessionMemoryForTesting()
	t.Cleanup(ResetRouterSessionMemoryForTesting)
	now := time.Now()
	elsewhere := func(model string, turn int) RouterSessionSnapshot {
		return RouterSessionSnapshot{
			SessionID: "session", CurrentModel: model, ModelTurns: map[string]int{},
			TurnCount: turn, LastSeen: now.Add(time.Duration(turn) * time.Millisecond),
		}
	}
	store := &askedStore{failing: true}
	store.snapshot, store.found = elsewhere("first", 1), true
	SetRouterSessionStateStore(store)
	t.Cleanup(func() { SetRouterSessionStateStore(nil) })
	model := func(reader *SessionReader) string {
		snapshot, _ := reader.Snapshot("session", now)
		return snapshot.CurrentModel
	}

	var reader SessionReader
	require.Empty(t, model(&reader))
	store.failing = false
	require.Equal(t, "first", model(&reader))
	require.Equal(t, 2, store.reads)

	store.snapshot = elsewhere("second", 5)
	for range 3 {
		require.Equal(t, "first", model(&reader))
	}
	require.Equal(t, 2, store.reads)
	require.Equal(t, "second", model(&SessionReader{}))

	RecordSessionDecision(SessionDecisionParams{SessionID: "session", SelectedModel: "own", Timestamp: now.Add(time.Second)})
	reads := store.reads
	require.Equal(t, "own", model(&reader))
	require.Equal(t, reads, store.reads)
}

// A session no Router knows is asked for once as well.
func TestASessionReaderAsksForANewSessionOnce(t *testing.T) {
	ResetRouterSessionMemoryForTesting()
	t.Cleanup(ResetRouterSessionMemoryForTesting)
	store := &askedStore{}
	SetRouterSessionStateStore(store)
	t.Cleanup(func() { SetRouterSessionStateStore(nil) })
	var reader SessionReader
	for range 3 {
		_, found := reader.Snapshot("session", time.Now())
		require.False(t, found)
	}
	_, found := reader.Snapshot("", time.Now())
	require.False(t, found)
	require.Equal(t, 1, store.reads)
}
