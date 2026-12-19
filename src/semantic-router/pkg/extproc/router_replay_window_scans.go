package extproc

import (
	"context"
	"sync"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// A windowed replay read answers from its window's last finished scan. A scan
// older than replayWindowScanTTL is replaced in the background, on a context
// no request cancels, so no read waits on it; only the first read of a window
// waits, for as long as its caller does. replayWindowScanIdle drops the scans
// of windows nobody read for that long, and at most replayWindowScanEntries
// windows keep one.
var (
	replayWindowScanTTL     = 30 * time.Second
	replayWindowScanIdle    = 30 * time.Minute
	replayWindowScanEntries = 32
)

// replayWindowScans keeps one router generation's windowed scans by key. The
// zero value is ready to use.
type replayWindowScans[V any] struct {
	mu      sync.Mutex
	entries map[string]*replayWindowScan[V]
}

// replayWindowScan is one window's last finished scan, if any, and the
// refresh in progress, if any (closed when it ends). The scans' lock guards it.
type replayWindowScan[V any] struct {
	value      V
	finished   time.Time
	err        error
	refreshing chan struct{}
	readAt     time.Time
}

// get answers from key's last finished scan and when it finished, and starts
// a refresh when that scan is older than the TTL. Callers must not modify the
// value: other callers share it.
func (s *replayWindowScans[V]) get(ctx context.Context, key string, scan func(context.Context) (V, error)) (V, time.Time, error) {
	return s.getWithin(ctx, key, replayWindowScanEntries, scan)
}

// getWithin is get keeping at most limit scans, for values too large to keep
// replayWindowScanEntries of.
func (s *replayWindowScans[V]) getWithin(ctx context.Context, key string, limit int, scan func(context.Context) (V, error)) (V, time.Time, error) {
	s.mu.Lock()
	now := time.Now()
	entry := s.entry(key, now, limit)
	entry.readAt = now
	if entry.refreshing == nil && (entry.finished.IsZero() || now.Sub(entry.finished) >= replayWindowScanTTL) {
		entry.refreshing = make(chan struct{})
		go s.refresh(context.WithoutCancel(ctx), entry, scan)
	}
	if !entry.finished.IsZero() {
		value, finished := entry.value, entry.finished
		s.mu.Unlock()
		return value, finished, nil
	}
	refreshing := entry.refreshing
	s.mu.Unlock()
	var zero V
	select {
	case <-refreshing:
	case <-ctx.Done():
		return zero, time.Time{}, ctx.Err()
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if entry.finished.IsZero() {
		return zero, time.Time{}, entry.err
	}
	return entry.value, entry.finished, nil
}

// entry is key's scan, a new one when it has none, after dropping the idle
// ones and, when limit or more remain, the least recently read that isn't
// refreshing. The caller holds the lock.
func (s *replayWindowScans[V]) entry(key string, now time.Time, limit int) *replayWindowScan[V] {
	if s.entries == nil {
		s.entries = make(map[string]*replayWindowScan[V])
	}
	if entry := s.entries[key]; entry != nil {
		return entry
	}
	for cached, entry := range s.entries {
		if entry.refreshing == nil && now.Sub(entry.readAt) >= replayWindowScanIdle {
			delete(s.entries, cached)
		}
	}
	for len(s.entries) >= limit {
		oldest := ""
		for cached, entry := range s.entries {
			if entry.refreshing == nil && (oldest == "" || entry.readAt.Before(s.entries[oldest].readAt)) {
				oldest = cached
			}
		}
		if oldest == "" {
			break
		}
		delete(s.entries, oldest)
	}
	entry := &replayWindowScan[V]{}
	s.entries[key] = entry
	return entry
}

// refresh scans the window again; a failed scan keeps the last finished one.
func (s *replayWindowScans[V]) refresh(ctx context.Context, entry *replayWindowScan[V], scan func(context.Context) (V, error)) {
	value, err := scan(ctx)
	if err != nil {
		logging.ComponentWarnEvent("extproc", "replay_window_scan_failed", map[string]interface{}{"error": err.Error()})
	}
	finished := time.Now()
	s.mu.Lock()
	defer s.mu.Unlock()
	entry.err = err
	if err == nil {
		entry.value, entry.finished = value, finished
	}
	close(entry.refreshing)
	entry.refreshing = nil
}
