package store

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

const (
	// postgresCleanupBatch is the most records one DELETE removes. Each batch
	// commits by itself, so a cleanup that is cut short keeps what it removed.
	// A larger batch of records with megabytes of text would run into the
	// timeout and remove nothing.
	postgresCleanupBatch = 100
	// postgresCleanupInterval is the shortest time from the end of a cleanup
	// to the start of the next one.
	postgresCleanupInterval = time.Minute
	postgresCleanupTimeout  = 5 * time.Second
)

type postgresCleanup struct {
	running sync.Mutex // held while a cleanup runs
	ended   time.Time
}

// The subquery is an array so that it runs once and its LIMIT holds. It skips
// records that another Router on the same table is removing.
const postgresCleanupQueryTemplate = `
		DELETE FROM %[1]s
		WHERE id = ANY(ARRAY(
			SELECT id FROM %[1]s WHERE timestamp < $1
			ORDER BY timestamp LIMIT $2
			FOR UPDATE SKIP LOCKED
		))
	`

// schedulePostgresCleanup removes expired records in the background. One
// cleanup runs at a time, so however many records have expired, it holds a
// single connection and leaves the others to the requests.
func (p *PostgresStore) schedulePostgresCleanup() {
	if p.ttl == 0 || !p.cleanup.running.TryLock() {
		return
	}
	if !p.cleanup.ended.IsZero() && time.Since(p.cleanup.ended) < postgresCleanupInterval {
		p.cleanup.running.Unlock()
		return
	}
	go func() {
		defer p.cleanup.running.Unlock()
		if err := p.cleanupOldRecords(context.Background()); err != nil && !errors.Is(err, ErrStorageClosed) {
			logging.Warnf("Router replay could not remove expired records from %s: %v", p.tableName, err)
		}
		p.cleanup.ended = time.Now()
	}()
}

// cleanupOldRecords removes records older than the TTL, batch by batch. It
// compares timestamp, which holds UTC, with a UTC cutoff: created_at holds the
// session's local time on rows written before it defaulted to UTC.
func (p *PostgresStore) cleanupOldRecords(ctx context.Context) error {
	if p.ttl == 0 {
		return nil
	}
	//nolint:gosec // tableName is validated during store creation
	query := fmt.Sprintf(postgresCleanupQueryTemplate, p.tableName)
	expired := time.Now().UTC().Add(-p.ttl)
	for {
		removed, err := p.removeExpiredBatch(ctx, query, expired)
		if err != nil || removed < postgresCleanupBatch {
			return err
		}
	}
}

// removeExpiredBatch holds the store open for one batch only, so that closing
// it doesn't wait for the whole cleanup.
func (p *PostgresStore) removeExpiredBatch(ctx context.Context, query string, expired time.Time) (int64, error) {
	release, err := p.lifecycle.beginMutation()
	if err != nil {
		return 0, err
	}
	defer release()
	ctx, cancel := context.WithTimeout(ctx, postgresCleanupTimeout)
	defer cancel()
	result, err := p.db.ExecContext(ctx, query, expired, postgresCleanupBatch)
	if err != nil {
		return 0, err
	}
	return result.RowsAffected()
}
