package store

import (
	"context"
	"database/sql"
	"database/sql/driver"
	"errors"
	"fmt"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// cleanupConnector is a database that answers every statement at once, but
// hands the LIMIT of each DELETE to remove, which returns how many rows went.
type cleanupConnector struct {
	remove func(limit int64) int64
}

func (c *cleanupConnector) Connect(context.Context) (driver.Conn, error) { return cleanupConn{c}, nil }

func (c *cleanupConnector) Driver() driver.Driver { return blockingSQLDriver{} }

type cleanupConn struct{ *cleanupConnector }

func (cleanupConn) Prepare(string) (driver.Stmt, error) { return nil, driver.ErrSkip }
func (cleanupConn) Close() error                        { return nil }
func (cleanupConn) Begin() (driver.Tx, error)           { return nil, driver.ErrSkip }

func (c cleanupConn) ExecContext(_ context.Context, query string, args []driver.NamedValue) (driver.Result, error) {
	if !strings.Contains(query, "DELETE") {
		return driver.RowsAffected(1), nil
	}
	limit := int64(0)
	if len(args) == 2 {
		limit, _ = args[1].Value.(int64)
	}
	return driver.RowsAffected(c.remove(limit)), nil
}

func newCleanupStore(t *testing.T, remove func(int64) int64) *PostgresStore {
	t.Helper()
	postgres := newPostgresStoreWithDB(sql.OpenDB(&cleanupConnector{remove}), DefaultPostgresTableName, 3600, false)
	t.Cleanup(func() { _ = postgres.Close() })
	return postgres
}

func addCleanupRecord(t *testing.T, postgres *PostgresStore, id string) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if _, err := postgres.Add(ctx, Record{ID: id, Timestamp: time.Now()}); err != nil {
		t.Fatalf("Add %s: %v", id, err)
	}
}

// Removing a large backlog takes long. Requests go on writing their records
// meanwhile, on the connections that the one cleanup leaves free.
func TestPostgresCleanupLeavesConnectionsToWrites(t *testing.T) {
	stop := make(chan struct{})
	var cleanups atomic.Int32
	postgres := newCleanupStore(t, func(int64) int64 {
		cleanups.Add(1)
		<-stop
		return 0
	})
	t.Cleanup(func() { close(stop) }) // runs before the store closes
	postgres.db.SetMaxOpenConns(3)
	for i := range 10 {
		addCleanupRecord(t, postgres, fmt.Sprintf("record-%d", i))
		time.Sleep(5 * time.Millisecond) // a cleanup, if one starts, takes its connection
	}
	if got := cleanups.Load(); got != 1 {
		t.Errorf("%d cleanups run at once, want 1", got)
	}
}

func TestPostgresCleanupRemovesBatchesUntilOneIsNotFull(t *testing.T) {
	expired := int64(2*postgresCleanupBatch + 10)
	var batches []int64
	postgres := newCleanupStore(t, func(limit int64) int64 {
		removed := min(expired, limit)
		expired -= removed
		batches = append(batches, removed)
		return removed
	})
	// ended waits for the cleanup that the last Add started, if it started one.
	ended := func() time.Time {
		postgres.cleanup.running.Lock()
		defer postgres.cleanup.running.Unlock()
		return postgres.cleanup.ended
	}
	addCleanupRecord(t, postgres, "first")
	first := ended()
	if got, want := fmt.Sprint(batches), fmt.Sprint([]int{postgresCleanupBatch, postgresCleanupBatch, 10}); got != want {
		t.Fatalf("batches = %s, want %s", got, want)
	}

	addCleanupRecord(t, postgres, "within the interval")
	if ended() != first {
		t.Error("a cleanup started within the interval")
	}
	postgres.cleanup.ended = time.Now().Add(-postgresCleanupInterval)
	addCleanupRecord(t, postgres, "after the interval")
	ended()
	if len(batches) != 4 {
		t.Errorf("%d batches, want 4: a cleanup starts again after the interval", len(batches))
	}
}

// StorageIntegration: postgres
func TestPostgresCleanupRemovesExpiredRecordsIntegration(t *testing.T) {
	postgres := openPostgresReviewStore(t)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	const expired = 2*postgresCleanupBatch + 10
	//nolint:gosec // tableName is validated by NewPostgresStore
	if _, err := postgres.db.ExecContext(ctx, "INSERT INTO "+postgres.tableName+` (id, timestamp)
		SELECT 'expired-' || n, $1::timestamp - n * interval '1 second' FROM generate_series(1, $2) n`,
		time.Now().UTC().Add(-48*time.Hour), expired); err != nil {
		t.Fatal(err)
	}
	addCleanupRecord(t, postgres, "live")
	left := func() (total, live int) {
		t.Helper()
		//nolint:gosec // tableName is validated by NewPostgresStore
		if err := postgres.db.QueryRowContext(ctx, "SELECT count(*), count(*) FILTER (WHERE id = 'live') FROM "+postgres.tableName).Scan(&total, &live); err != nil {
			t.Fatal(err)
		}
		return total, live
	}

	// Another Router is removing one of them, so this cleanup leaves it alone.
	other, err := postgres.db.BeginTx(ctx, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = other.Rollback() }()
	//nolint:gosec // tableName is validated by NewPostgresStore
	if _, err := other.ExecContext(ctx, "DELETE FROM "+postgres.tableName+" WHERE id = 'expired-7'"); err != nil {
		t.Fatal(err)
	}
	postgres.ttl = 24 * time.Hour
	for _, want := range []int{2, 1} {
		if err := postgres.cleanupOldRecords(ctx); err != nil {
			t.Fatal(err)
		}
		if total, live := left(); total != want || live != 1 {
			t.Fatalf("%d records are left, %d of them live; want %d and 1", total, live, want)
		}
		if err := other.Rollback(); err != nil && !errors.Is(err, sql.ErrTxDone) {
			t.Fatal(err)
		}
	}
}
