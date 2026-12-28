package extproc

import (
	"bytes"
	"context"
	"encoding/json"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
)

// Under the session policy's failover, a call of the routed model that failed
// before any answer byte, such as a gateway's fast empty 500, gets one more
// try on the same model and publisher before any fallback: most such errors
// are transient, and the session then never leaves its model. The retry
// spends the request's time but none of the fallback's max_attempts, which
// counts candidates: a retry that answers leaves the session where it was
// routed, and one that fails falls back as the first failure would have,
// with as many candidates left.

// sameModelRetryDelay is how long the Router waits before the retry.
const sameModelRetryDelay = 250 * time.Millisecond

// sameModelRetry reports whether the chain's failed first call gets its
// retry: the failover is on, the call was the routed model's and failed
// before any answer byte (failedBeforeAnswer), the policy allows another
// attempt, and the request's budget leaves room for the wait.
func (r *OpenAIRouter) sameModelRetry(ctx *RequestContext, orch *fallback.Orchestrator, record *fallback.ExecutionRecord, failure attemptFailure) bool {
	if _, on := r.failoverPolicy(); !on || orch == nil || record == nil || ctx.VSRSelectedCandidate == nil {
		return false
	}
	if len(record.Attempts) != 1 || record.Attempts[0].Model != record.InitialModel || !record.Attempts[0].Retryable {
		return false
	}
	if !failure.beforeAnswer() {
		return false
	}
	if total := orch.Policy().TotalTimeout; total > 0 && !ctx.ProcessingStartTime.IsZero() &&
		time.Since(ctx.ProcessingStartTime)+sameModelRetryDelay >= total {
		return false
	}
	return true
}

// attemptFailure is how a failed call ended: its status, whether the gateway
// answered for a backend that never did and why, and the reply's body.
type attemptFailure struct {
	status  int
	local   bool
	failure string
	body    []byte
}

// beforeAnswer reports whether the call failed before any answer byte: a
// connection the backend refused or reset, or a server error with an empty
// body. A call that timed out waiting for its answer is no fast failure.
func (f attemptFailure) beforeAnswer() bool {
	if f.local {
		return f.failure != "" && f.failure != "timeout"
	}
	return serverError(f.status) && len(bytes.TrimSpace(f.body)) == 0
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
