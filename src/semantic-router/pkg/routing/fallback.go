package routing

import (
	"context"
	"time"
)

// Fallback continues a planned call after an upstream attempt failed: it
// prepares the next candidate's request the way the primary's was prepared,
// or ends the chain. The routing core implements it; whoever executes calls
// (the upstream layer for the native gateway, a request-graph call node) asks
// it only before any response byte reached the client.
type Fallback interface {
	Next(ctx context.Context, outcome Outcome) (FallbackStep, error)
}

// PrimaryStatusFallback can evaluate some primary failures from their status
// alone. For those responses Next may receive an empty Body while the executor
// keeps the original body available if no candidate is selected.
type PrimaryStatusFallback interface {
	CanUsePrimaryStatus(status int) bool
}

// Outcome describes the attempt that failed.
type Outcome struct {
	// Call is the attempt as it was sent.
	Call *Call
	// Route is the route key the attempt used.
	Route string
	// Status is the response status, or the status of the local reply the
	// gateway produced for a failure without a response.
	Status int
	// Local reports that no backend answered; Failure then classifies why
	// (for example connect_failure, reset, timeout, overflow). A 2xx stream
	// the provider refused before any of its answer (Call.Refusal) has the
	// Failure FailureRefusal.
	Local   bool
	Failure string
	// Header and Body are the response's, bounded by the executor.
	Header Header
	Body   []byte
	// BodySkipped reports that the executor skipped reading a response body
	// that was not already proven empty by its headers, so an empty Body must
	// not be treated as an empty reply.
	BodySkipped bool
	// Duration is how long the attempt took.
	Duration time.Duration
}

// FailureRefusal is the Failure of a successful stream its provider refused
// before any of the answer.
const FailureRefusal = "refusal"

// FallbackStep is what to do next: send Call, answer with Immediate, or, with
// neither set, return the failed response as it is.
type FallbackStep struct {
	Call      *Call
	Immediate *Response
	// Again says that Call is the failed call once more, not a candidate: what
	// comes back takes the place of the failed response.
	Again bool
}

// FallbackSession is a Session that can prepare fallback candidates for its
// planned call. An engine whose caller executes fallback attaches it to
// Call.Fallback; from then on the session no longer falls back in its
// response phases, so a request keeps one fallback authority.
type FallbackSession interface {
	Session
	Fallback() Fallback
}
