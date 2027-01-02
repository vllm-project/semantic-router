package store

import (
	"context"
	"database/sql"
	"database/sql/driver"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/redis/go-redis/v9"
)

// Two records in different lanes.
const (
	slowRecord  = "replay-slow"
	otherRecord = "replay-other"
)

// slowBackend holds the backend calls that name slowRecord, once armed, until
// it is released, and then answers them with err.
type slowBackend struct {
	armed    atomic.Bool
	reached  chan struct{}
	released chan struct{}
	once     sync.Once
	err      error
}

func newSlowBackend(t *testing.T) *slowBackend {
	backend := &slowBackend{reached: make(chan struct{}), released: make(chan struct{})}
	t.Cleanup(func() { backend.release(nil) })
	return backend
}

func (b *slowBackend) release(err error) {
	if b.armed.Swap(false) {
		b.err = err
		close(b.released)
	}
}

func (b *slowBackend) call(ctx context.Context, about string) error {
	if !b.armed.Load() || !strings.Contains(about, slowRecord) {
		return nil
	}
	b.once.Do(func() { close(b.reached) })
	select {
	case <-b.released:
		return b.err
	case <-ctx.Done():
		return ctx.Err()
	}
}

func openSlowRedis(t *testing.T, backend *slowBackend, asyncWrites bool) Storage {
	store, err := NewRedisStore(&RedisConfig{Address: miniredis.RunT(t).Addr()}, 0, asyncWrites)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store.Close() })
	store.client.AddHook(slowRedisHook{backend})
	return store
}

type slowRedisHook struct{ backend *slowBackend }

func (h slowRedisHook) DialHook(next redis.DialHook) redis.DialHook { return next }

func (h slowRedisHook) ProcessHook(next redis.ProcessHook) redis.ProcessHook {
	return func(ctx context.Context, cmd redis.Cmder) error {
		if err := h.backend.call(ctx, cmd.String()); err != nil {
			return err
		}
		return next(ctx, cmd)
	}
}

func (h slowRedisHook) ProcessPipelineHook(next redis.ProcessPipelineHook) redis.ProcessPipelineHook {
	return next
}

func openSlowPostgres(t *testing.T, backend *slowBackend, asyncWrites bool) Storage {
	store := newPostgresStoreWithDB(sql.OpenDB(slowSQLConnector{backend}), "router_replay_records", 0)
	store.writer = newRecordWriter(asyncWrites)
	t.Cleanup(func() { _ = store.Close() })
	return store
}

type slowSQLConnector struct{ backend *slowBackend }

func (c slowSQLConnector) Connect(context.Context) (driver.Conn, error) {
	return &slowSQLConn{backend: c.backend}, nil
}

func (c slowSQLConnector) Driver() driver.Driver { return blockingSQLDriver{} }

type slowSQLConn struct {
	blockingSQLConn
	backend *slowBackend
}

func (c *slowSQLConn) ExecContext(ctx context.Context, _ string, args []driver.NamedValue) (driver.Result, error) {
	for _, arg := range args {
		if err := c.backend.call(ctx, fmt.Sprint(arg.Value)); err != nil {
			return nil, err
		}
	}
	return driver.RowsAffected(1), nil
}

// eachSlowStore runs test on Redis and Postgres, with and without async_writes.
func eachSlowStore(t *testing.T, test func(t *testing.T, storage Storage, backend *slowBackend)) {
	for name, open := range map[string]func(*testing.T, *slowBackend, bool) Storage{"redis": openSlowRedis, "postgres": openSlowPostgres} {
		for _, asyncWrites := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s async_writes=%t", name, asyncWrites), func(t *testing.T) {
				backend := newSlowBackend(t)
				test(t, open(t, backend, asyncWrites), backend)
			})
		}
	}
}

// blockWrite starts a write of slowRecord that waits in the backend, and
// returns the channel its result comes on.
func blockWrite(t *testing.T, storage Storage, backend *slowBackend) <-chan error {
	t.Helper()
	if _, err := storage.Add(context.Background(), Record{ID: slowRecord}); err != nil {
		t.Fatal(err)
	}
	backend.armed.Store(true)
	result := make(chan error, 1)
	go func() { result <- storage.UpdateStatus(context.Background(), slowRecord, 200, false, false) }()
	<-backend.reached
	return result
}

// A request writes its record several times and waits for each write, so a
// write that is slow must delay its own request only, and one that fails must
// fail its own request only.
func TestWritesDoNotWaitForAnotherRecord(t *testing.T) {
	if recordLane(slowRecord) == recordLane(otherRecord) {
		t.Fatal("the two records share a lane; pick other IDs")
	}
	eachSlowStore(t, func(t *testing.T, storage Storage, backend *slowBackend) {
		slow, other := blockWrite(t, storage, backend), make(chan error, 1)
		go func() {
			_, err := storage.Add(context.Background(), Record{ID: otherRecord})
			other <- errors.Join(err, storage.UpdateStatus(context.Background(), otherRecord, 200, false, false))
		}()
		select {
		case err := <-other:
			if err != nil {
				t.Error(err)
			}
		case <-time.After(5 * time.Second):
			t.Error("a record's writes wait for another record's")
		}
		failed := errors.New("the backend failed")
		backend.release(failed)
		if err := <-slow; !errors.Is(err, failed) {
			t.Errorf("the slow write returned %v, want the backend's error", err)
		}
	})
}

// Close waits for a write that is still in the backend.
func TestCloseWaitsForAWriteInTheBackend(t *testing.T) {
	eachSlowStore(t, func(t *testing.T, storage Storage, backend *slowBackend) {
		slow, closed := blockWrite(t, storage, backend), make(chan error, 1)
		go func() { closed <- storage.Close() }()
		select {
		case <-closed:
			t.Error("the store closed under a write")
		case <-time.After(50 * time.Millisecond):
		}
		backend.release(nil)
		if err := errors.Join(<-slow, <-closed); err != nil {
			t.Error(err)
		}
	})
}

// Redis reads a record and writes it back whole, so two updates of one record
// must not overlap.
func TestConcurrentRedisUpdatesOfOneRecordAreAllKept(t *testing.T) {
	const updates = 50
	for _, asyncWrites := range []bool{false, true} {
		t.Run(fmt.Sprintf("async_writes=%t", asyncWrites), func(t *testing.T) {
			storage := openSlowRedis(t, newSlowBackend(t), asyncWrites)
			if _, err := storage.Add(context.Background(), Record{ID: otherRecord}); err != nil {
				t.Fatal(err)
			}
			var wait sync.WaitGroup
			for i := range updates {
				wait.Go(func() {
					if err := storage.AppendOutcome(context.Background(), otherRecord, Outcome{Source: fmt.Sprint(i)}); err != nil {
						t.Error(err)
					}
				})
			}
			wait.Wait()
			record, _, err := storage.Get(context.Background(), otherRecord)
			if err != nil || len(record.Outcomes) != updates {
				t.Fatalf("%d of %d updates kept (%v)", len(record.Outcomes), updates, err)
			}
		})
	}
}

func TestRecordWriterRunsTheWritesOfOneRecordInOrder(t *testing.T) {
	writer := newRecordWriter(true)
	lane := writer.lanes[recordLane(slowRecord)]
	var order []int
	done := make(chan error, 10)
	for i := range cap(done) {
		lane <- asyncOp{err: done, fn: func() error {
			if i == 0 {
				time.Sleep(20 * time.Millisecond)
			}
			order = append(order, i)
			return nil
		}}
	}
	for range cap(done) {
		<-done
	}
	if !slices.IsSorted(order) || len(order) != cap(done) {
		t.Fatalf("the writes ran in the order %v", order)
	}
	if err := writer.close(func() error { return nil }); err != nil {
		t.Fatal(err)
	}
}

func TestRecordWriterCloseIsBoundedWhenAWriteHangs(t *testing.T) {
	writer := newRecordWriter(true)
	begun, release := make(chan struct{}), make(chan struct{})
	defer close(release)
	go func() {
		_ = writer.run(context.Background(), slowRecord, func() error {
			close(begun)
			<-release
			return nil
		})
	}()
	<-begun
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	backendClosed := make(chan struct{})
	started := time.Now()
	err := writer.closeContext(ctx, func() error {
		close(backendClosed)
		return nil
	})
	if elapsed := time.Since(started); !errors.Is(err, context.DeadlineExceeded) || elapsed > 2*time.Second {
		t.Fatalf("closeContext() = %v after %s, want the deadline's error at the deadline", err, elapsed)
	}
	select {
	case <-backendClosed:
	case <-time.After(time.Second):
		t.Fatal("the backend was not closed")
	}
}
