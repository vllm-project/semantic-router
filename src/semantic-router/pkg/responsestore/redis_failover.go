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
func rideFailover(ctx context.Context, idempotent bool, op func(context.Context) error) error {
	ctx, cancel := context.WithTimeout(ctx, failoverBudget)
	defer cancel()
	deadline, _ := ctx.Deadline()
	backoff := failoverFirstBackoff
	for ctx.Err() == nil {
		err := op(ctx)
		if err == nil || !transientRedisError(err, idempotent) || time.Until(deadline) <= backoff {
			return err
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(backoff):
		}
		backoff = min(backoff*2, failoverMaxBackoff)
	}
	return ctx.Err()
}

// transientRedisError reports an error a failover causes: a dial that failed
// (the command never reached Redis), or a node that refused the command while
// demoted, starting, or waiting for replicas (min-replicas-to-write, as a new
// primary does until its replicas attach). For an idempotent op, any
// connection error.
func transientRedisError(err error, idempotent bool) bool {
	// A dial or socket timeout also matches context.DeadlineExceeded; the
	// caller's own deadline and cancellation are rideFailover's ctx checks.
	if err == nil || errors.Is(err, redis.Nil) {
		return false
	}
	var opErr *net.OpError
	isNetOp := errors.As(err, &opErr)
	if !isNetOp && (errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded)) {
		return false
	}
	var redisErr redis.Error
	if errors.As(err, &redisErr) {
		msg := redisErr.Error()
		return strings.HasPrefix(msg, "READONLY") || strings.HasPrefix(msg, "LOADING") || strings.HasPrefix(msg, "MASTERDOWN") ||
			strings.HasPrefix(msg, "NOREPLICAS")
	}
	if isNetOp && opErr.Op == "dial" {
		return true
	}
	// go-redis reports failed primary discovery as text, before it sends the command.
	const noSentinels = "redis: all sentinels specified in configuration are unreachable"
	for cause := err; cause != nil; cause = errors.Unwrap(cause) {
		if msg := cause.Error(); msg == noSentinels || strings.HasPrefix(msg, noSentinels+": ") {
			return true
		}
	}
	if !idempotent {
		return false
	}
	var netErr net.Error
	return errors.As(err, &netErr) || errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) ||
		strings.Contains(err.Error(), "connection reset")
}
