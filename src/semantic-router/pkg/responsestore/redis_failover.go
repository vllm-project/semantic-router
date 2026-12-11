package responsestore

import (
	"context"
	"errors"
	"io"
	"net"
	"strings"
	"time"

	"github.com/redis/go-redis/v9"
)

// failoverBudget bounds how long one store operation waits for a primary,
// never past the request's deadline: a Sentinel failover leaves no writable
// primary for the down timeout plus about a second.
var failoverBudget = 10 * time.Second

const (
	failoverFirstBackoff = 100 * time.Millisecond
	failoverMaxBackoff   = time.Second
)

// rideFailover runs op until it succeeds, fails for a reason a failover does
// not explain, or the budget or ctx runs out. An op that is not idempotent
// retries only errors where Redis never applied the command.
func rideFailover(ctx context.Context, idempotent bool, op func() error) error {
	deadline := time.Now().Add(failoverBudget)
	backoff := failoverFirstBackoff
	for {
		err := op()
		if err == nil || !transientRedisError(err, idempotent) || ctx.Err() != nil || time.Now().Add(backoff).After(deadline) {
			return err
		}
		select {
		case <-ctx.Done():
			return err
		case <-time.After(backoff):
		}
		backoff = min(backoff*2, failoverMaxBackoff)
	}
}

// transientRedisError reports an error a failover causes: a dial that failed
// (the command never reached Redis), or a node that refused the command while
// demoted or starting. For an idempotent op, any connection error.
func transientRedisError(err error, idempotent bool) bool {
	if err == nil || errors.Is(err, redis.Nil) || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return false
	}
	var redisErr redis.Error
	if errors.As(err, &redisErr) {
		msg := redisErr.Error()
		return strings.HasPrefix(msg, "READONLY") || strings.HasPrefix(msg, "LOADING") || strings.HasPrefix(msg, "MASTERDOWN")
	}
	var opErr *net.OpError
	if errors.As(err, &opErr) && opErr.Op == "dial" {
		return true
	}
	if !idempotent {
		return false
	}
	var netErr net.Error
	return errors.As(err, &netErr) || errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) ||
		strings.Contains(err.Error(), "connection reset") ||
		strings.Contains(err.Error(), "all sentinels specified in configuration are unreachable")
}
