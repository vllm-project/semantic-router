package extproc

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
)

// Under the session policy's failover, a call of the routed model that failed
// before any answer byte, such as a gateway's fast 503, gets one more try on
// the same model and publisher before any fallback, or without one when the
// decision has no other candidate: most such errors are transient, and the
// session then never leaves its model. The retry spends the request's time but
// none of the fallback's max_attempts, which counts candidates: a retry that
// answers leaves the session where it was routed, and one that fails falls
// back as the first failure would have, with as many candidates left.

const (
	// sameModelRetryDelay is how long the Router waits before the retry.
	sameModelRetryDelay = 250 * time.Millisecond
	// sameModelRetryWithin is how soon a call has to fail for the retry: one
	// that took longer would make the client wait as long again.
	sameModelRetryWithin = 10 * time.Second
	// statusOverloaded is what Anthropic's API answers while it is overloaded.
	statusOverloaded = 529
)

// sameModelRetry reports whether the chain's failed first call gets its
// retry: the failover is on, the call was the routed model's and failed
// before any answer byte (failedBeforeAnswer), the policy allows another
// attempt, and the request's budget leaves room for the wait.
func (r *OpenAIRouter) sameModelRetry(ctx *RequestContext, orch *fallback.Orchestrator, record *fallback.ExecutionRecord, failure attemptFailure) bool {
	if orch == nil || record == nil || !r.retriesFailure(ctx, failure) {
		return false
	}
	if len(record.Attempts) != 1 || record.Attempts[0].Model != record.InitialModel || !record.Attempts[0].Retryable {
		return false
	}
	if total := orch.Policy().TotalTimeout; total > 0 && !ctx.ProcessingStartTime.IsZero() &&
		time.Since(ctx.ProcessingStartTime)+sameModelRetryDelay >= total {
		return false
	}
	return true
}

// retriesFailure reports whether a failed call of the routed model is one that
// the failover sends again.
func (r *OpenAIRouter) retriesFailure(ctx *RequestContext, failure attemptFailure) bool {
	_, on := r.failoverPolicy()
	return on && ctx.VSRSelectedCandidate != nil && failure.beforeAnswer()
}

// attemptFailure is how a failed call ended: its status, whether the gateway
// answered for a backend that never did and why, the reply's body or that it
// is unread, and how long the call took.
type attemptFailure struct {
	status  int
	local   bool
	failure string
	body    []byte
	unread  bool
	took    time.Duration
}

// beforeAnswer reports whether the call failed soon and before any answer byte:
// a connection the backend refused or reset, a 502, 503 or 529, which say that
// the model could not be asked now, or another server error with an empty body.
// One with a body is the provider's word on the request.
func (f attemptFailure) beforeAnswer() bool {
	switch {
	case f.took > sameModelRetryWithin:
		return false
	case f.local:
		return f.failure != "" && f.failure != "timeout"
	case f.status == http.StatusBadGateway || f.status == http.StatusServiceUnavailable || f.status == statusOverloaded:
		return true
	}
	return serverError(f.status) && !f.unread && len(bytes.TrimSpace(f.body)) == 0
}

// waitSameModelRetry waits sameModelRetryDelay, unless the request ends first.
func waitSameModelRetry(callCtx context.Context) bool {
	timer := time.NewTimer(sameModelRetryDelay)
	defer timer.Stop()
	select {
	case <-timer.C:
		return true
	case <-callCtx.Done():
		return false
	}
}

// retriesRoutedModel reports whether a fallback candidate is the retry of the
// routed model: no other candidate repeats the chain's first model.
func retriesRoutedModel(ctx *RequestContext, model string) bool {
	return ctx != nil && ctx.FallbackRecord != nil && model == ctx.FallbackRecord.InitialModel
}

// addFailoverOutcomeMetadata adds to a fallback outcome what the session's
// failover did once the response phases ran, which the record written at
// routing time cannot hold: the retry of the routed model, the anchor a
// fallback that answered took the session from, and the vendors the session
// started keeping off, each with its cool-down.
func addFailoverOutcomeMetadata(ctx *RequestContext, record fallback.ExecutionRecord, metadata map[string]string) {
	for _, attempt := range record.Attempts {
		if attempt.RetrySameModel {
			metadata["retry_same_model"] = "true"
		}
	}
	if anchor := ctx.failoverAnchor; anchor != nil {
		metadata["anchor_model"], metadata["served_by_fallback"] = anchor.Model, record.SelectedModel
		if anchor.ReasoningEffort != "" {
			metadata["anchor_effort"] = anchor.ReasoningEffort
		}
	}
	if ctx.routingMemory == nil || ctx.routingMemory.failover == nil {
		return
	}
	trace := ctx.routingMemory.failover
	if len(trace.Avoided) > 0 {
		if encoded, err := json.Marshal(trace.Avoided); err == nil {
			metadata["avoided"] = string(encoded)
		}
	}
	if trace.Reordered {
		metadata["reordered"] = "true"
	}
}
