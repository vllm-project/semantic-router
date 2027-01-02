package sessiontelemetry

import (
	"context"
	"errors"
	"sync/atomic"
	"time"

	"github.com/redis/go-redis/v9"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// A request makes many calls to the shared store, one after another, and each
// waits for the store's timeout while the store is down. So after storeRestAfter
// calls in a row without an answer the Router does without the store, as after
// any call that failed, and asks every storeRestFor whether it is back. No
// request waits for that.
const (
	storeRestAfter = 3
	storeRestFor   = time.Second
)

// errStoreResting fails a call that a resting store is spared.
var errStoreResting = errors.New("the shared state store does not answer")

// storeRest is the hook through which every call to the store goes.
type storeRest struct {
	client  redis.UniversalClient
	timeout time.Duration
	every   time.Duration // storeRestFor
	silent  atomic.Int32  // calls in a row without an answer
	resting atomic.Bool
}

// storeCall marks the context of what is part of a call, such as the greeting
// on a new connection, and of wake's own calls: they go to the store as they
// are.
type storeCall struct{}

func (r *storeRest) DialHook(next redis.DialHook) redis.DialHook { return next }

func (r *storeRest) ProcessHook(next redis.ProcessHook) redis.ProcessHook {
	return func(ctx context.Context, command redis.Cmder) error {
		return r.call(ctx, func(ctx context.Context) error { return next(ctx, command) })
	}
}

func (r *storeRest) ProcessPipelineHook(next redis.ProcessPipelineHook) redis.ProcessPipelineHook {
	return func(ctx context.Context, commands []redis.Cmder) error {
		return r.call(ctx, func(ctx context.Context) error { return next(ctx, commands) })
	}
}

func (r *storeRest) call(ctx context.Context, ask func(context.Context) error) error {
	if ctx.Value(storeCall{}) != nil {
		return ask(ctx)
	}
	if r.resting.Load() {
		return errStoreResting
	}
	ctx = context.WithValue(ctx, storeCall{}, true)
	err := ask(ctx)
	if storeAnswered(err) {
		r.silent.Store(0)
	} else if r.silent.Add(1) >= storeRestAfter && r.resting.CompareAndSwap(false, true) {
		logging.ComponentWarnEvent("router", "session_state_store_rests", map[string]interface{}{"error": err.Error()})
		go r.wake(context.WithoutCancel(ctx))
	}
	return err
}

// storeAnswered reports whether the store answered a call, if only that it has
// no such key or refuses the command.
func storeAnswered(err error) bool {
	var reply redis.Error
	return err == nil || errors.As(err, &reply)
}

// wake ends the rest once the store answers, or gives up when it is closed.
func (r *storeRest) wake(ctx context.Context) {
	for {
		time.Sleep(r.every)
		call, cancel := context.WithTimeout(ctx, r.timeout)
		err := r.client.Ping(call).Err()
		cancel()
		switch {
		case storeAnswered(err):
			r.silent.Store(0)
			r.resting.Store(false)
			logging.ComponentEvent("router", "session_state_store_answers", nil)
			return
		case errors.Is(err, redis.ErrClosed):
			return
		}
	}
}

// warnStoreFailed logs a call to the store that failed. Those that a resting
// store is spared are told by the beginning of its rest.
func warnStoreFailed(event string, err error, fields map[string]interface{}) {
	if errors.Is(err, errStoreResting) {
		return
	}
	fields["error"] = err.Error()
	logging.ComponentWarnEvent("router", event, fields)
}
