package connector

import (
	"context"
	"errors"
	"math/rand/v2"
	"net/http"
	"sync"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
)

// ErrOverloaded marks a call refused because its deployment already has
// Options.MaxInFlight calls in flight, or its key Options.MaxInFlightPerKey.
var ErrOverloaded = errors.New("deployment has its most calls in flight")

// ErrBreakerOpen marks a call refused while its deployment's breaker is open.
var ErrBreakerOpen = errors.New("deployment breaker is open")

const (
	// KindOverloaded is a call refused by Options.MaxInFlight.
	KindOverloaded ErrorKind = "overloaded"
	// KindBreakerOpen is a call refused by an open breaker.
	KindBreakerOpen ErrorKind = "breaker_open"

	// DefaultBreakerOpen is how long a breaker stays open before it lets a
	// probe call through, when BreakerOptions.Open is unset.
	DefaultBreakerOpen = 5 * time.Second
)

// BreakerOptions opens a deployment's breaker after Failures consecutive
// failed calls; it refuses calls for Open plus a random extra of up to half
// of it, so replicas that opened together don't probe together, then lets one
// probe call through,
// closing on its success and opening again on its failure. Zero Failures turns
// the breaker off.
type BreakerOptions struct {
	Failures int
	Open     time.Duration
}

// breaker is one deployment's: shared by every call through one Client.
type breaker struct {
	failures int
	open     time.Duration
	now      func() time.Time
	jitter   func(max time.Duration) time.Duration

	mu          sync.Mutex
	consecutive int
	openUntil   time.Time
	probing     bool
}

func newBreaker(options BreakerOptions) *breaker {
	if options.Failures <= 0 {
		return nil
	}
	open := options.Open
	if open <= 0 {
		open = DefaultBreakerOpen
	}
	return &breaker{failures: options.Failures, open: open, now: time.Now, jitter: randomUpTo}
}

func randomUpTo(max time.Duration) time.Duration {
	if max <= 0 {
		return 0
	}
	return rand.N(max + 1)
}

// admit reports whether a call may go out, and whether it is the probe of a
// breaker that has stayed open long enough.
func (b *breaker) admit() (probe bool, err error) {
	if b == nil {
		return false, nil
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.consecutive < b.failures {
		return false, nil
	}
	if b.now().Before(b.openUntil) || b.probing {
		return false, ErrBreakerOpen
	}
	b.probing = true
	return true, nil
}

func (b *breaker) record(probe, failed bool) {
	if b == nil {
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if probe {
		b.probing = false
	}
	if !failed {
		b.consecutive, b.openUntil = 0, time.Time{}
		return
	}
	b.consecutive++
	if b.consecutive >= b.failures {
		b.openUntil = b.now().Add(b.open + b.jitter(b.open/2))
	}
}

// abandonProbe gives back a probe that was never sent or that the deployment
// never answered, leaving the breaker as it was.
func (b *breaker) abandonProbe(probe bool) {
	if b == nil || !probe {
		return
	}
	b.mu.Lock()
	b.probing = false
	b.mu.Unlock()
}

// countsAgainstBreaker reports a failure that says the deployment is not
// answering: a transport failure or timeout, or a 5xx or 429 status.
func countsAgainstBreaker(err error) bool {
	if err == nil || errors.Is(err, context.Canceled) {
		return false
	}
	var connectorErr *Error
	if !errors.As(err, &connectorErr) {
		return false
	}
	switch connectorErr.Kind {
	case KindTransport:
		return true
	case KindStatus:
		return connectorErr.StatusCode >= http.StatusInternalServerError || connectorErr.StatusCode == http.StatusTooManyRequests
	default:
		return false
	}
}

// answered reports a call the deployment answered, if only to refuse it. A
// call the connector refused itself or its caller cancelled has no answer.
func answered(err error) bool {
	if err == nil {
		return true
	}
	var connectorErr *Error
	if errors.Is(err, context.Canceled) || !errors.As(err, &connectorErr) {
		return false
	}
	switch connectorErr.Kind {
	case KindStatus, KindRedirect, KindResponse:
		return true
	default:
		return false
	}
}

// slots bounds a deployment's calls in flight; nil is unbounded.
type slots chan struct{}

func newSlots(n int) slots {
	if n <= 0 {
		return nil
	}
	return make(slots, n)
}

func (s slots) tryAcquire() bool {
	if s == nil {
		return true
	}
	select {
	case s <- struct{}{}:
		return true
	default:
		return false
	}
}

func (s slots) release() {
	if s != nil {
		<-s
	}
}

// keyedSlots bounds one client's calls in flight per key; nil is unbounded.
type keyedSlots struct {
	limit int
	mu    sync.Mutex
	held  map[string]int
}

func newKeyedSlots(n int) *keyedSlots {
	if n <= 0 {
		return nil
	}
	return &keyedSlots{limit: n, held: map[string]int{}}
}

func (k *keyedSlots) tryAcquire(key string) bool {
	if k == nil || key == "" {
		return true
	}
	k.mu.Lock()
	defer k.mu.Unlock()
	if k.held[key] >= k.limit {
		return false
	}
	k.held[key]++
	return true
}

func (k *keyedSlots) release(key string) {
	if k == nil || key == "" {
		return
	}
	k.mu.Lock()
	defer k.mu.Unlock()
	if k.held[key] <= 1 {
		delete(k.held, key)
		return
	}
	k.held[key]--
}

func (c *Client) callKey(ctx context.Context) string {
	if c.perKey == nil || c.options.CallKey == nil {
		return ""
	}
	return c.options.CallKey(ctx)
}

// acquire takes a slot of the deployment and one of the call's key.
func (c *Client) acquire(key string) bool {
	if !c.inFlight.tryAcquire() {
		return false
	}
	if !c.perKey.tryAcquire(key) {
		c.inFlight.release()
		return false
	}
	return true
}

func (c *Client) release(key string) {
	c.perKey.release(key)
	c.inFlight.release()
}

// hedgedAttempt sends one attempt and, when it hasn't answered after
// Options.HedgeAfter and a slot is free, a second one; the first success wins
// and the other is cancelled. An attempt that fails before the hedge is sent
// returns its error, so the retry loop decides what comes next. When both
// fail, a request the deployment refused outright stays refused, whatever the
// other attempt met after that.
func (c *Client) hedgedAttempt(ctx context.Context, operation Operation, request Request, attempt int) (Result, *Error) {
	if c.options.HedgeAfter <= 0 || !operation.RetrySafe {
		return c.doAttempt(ctx, operation, request, attempt)
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	type outcome struct {
		result Result
		err    *Error
	}
	outcomes := make(chan outcome, 2)
	send := func(release func()) {
		go func() {
			defer release()
			result, err := c.doAttempt(ctx, operation, request, attempt)
			outcomes <- outcome{result, err}
		}()
	}
	send(func() {})
	timer := time.NewTimer(c.options.HedgeAfter)
	defer timer.Stop()
	pending, hedged := 1, false
	var last *Error
	for {
		select {
		case <-timer.C:
			if key := c.callKey(ctx); !hedged && c.acquire(key) {
				hedged = true
				pending++
				metrics.RecordRemoteConnectorHedge(operation.Name)
				send(func() { c.release(key) })
			}
		case o := <-outcomes:
			pending--
			if o.err == nil {
				return o.result, nil
			}
			if last == nil || last.Kind != KindStatus || last.Retryable {
				last = o.err
			}
			if pending == 0 {
				return Result{}, last
			}
		}
	}
}
