package extproc

import (
	"context"
	"encoding/json"
	"net/http"
	"strconv"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/systemonecodec"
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
	// sameModelRetryDelay is how long the Router waits before the retry, and
	// sameModelRetryLongest how long when the failed reply asks for it: one that
	// asks for more gets no retry.
	sameModelRetryDelay   = 250 * time.Millisecond
	sameModelRetryLongest = 2 * time.Second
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
		time.Since(ctx.ProcessingStartTime)+failure.wait() >= total {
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

// retryHeaders say whether and when to send a failed request again.
var retryHeaders = []string{headers.XShouldRetry, "retry-after-ms", "retry-after"}

// retryHint is what a failed reply says in its retryHeaders.
type retryHint struct {
	never bool
	after time.Duration
}

// readRetryHint reads the hint as the providers' own clients do.
func readRetryHint(header func(name string) string) retryHint {
	hint := retryHint{never: header(headers.XShouldRetry) == "false"}
	if ms, err := strconv.ParseUint(header("retry-after-ms"), 10, 32); err == nil {
		hint.after = time.Duration(ms) * time.Millisecond
		return hint
	}
	hint.after, _ = systemonecodec.RetryAfter(http.Header{"Retry-After": {header("retry-after")}}, time.Now())
	return hint
}

// attemptFailure is how a failed call ended: its status, whether the gateway
// answered for a backend that never did and why, what the reply says about
// another try, and how long the call took.
type attemptFailure struct {
	status  int
	local   bool
	failure string
	hint    retryHint
	took    time.Duration
}

// wait is how long the Router waits before it sends the call again.
func (f attemptFailure) wait() time.Duration {
	return max(sameModelRetryDelay, f.hint.after)
}

// beforeAnswer reports whether the call failed soon, before any answer byte, and
// in a way that tends to pass: a connection the backend refused or reset, or a
// 500, 502, 503 or 529, whatever its body says. The providers' own clients send
// these again too. A reply that asks for no retry, or for a long wait, gets none.
func (f attemptFailure) beforeAnswer() bool {
	switch {
	case f.took > sameModelRetryWithin || f.hint.never || f.hint.after > sameModelRetryLongest:
		return false
	case f.local:
		return f.failure != "" && f.failure != "timeout"
	}
	switch f.status {
	case http.StatusInternalServerError, http.StatusBadGateway, http.StatusServiceUnavailable, statusOverloaded:
		return true
	}
	return false
}

// waitSameModelRetry waits before the retry, unless the request ends first.
func waitSameModelRetry(callCtx context.Context, wait time.Duration) bool {
	timer := time.NewTimer(wait)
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
