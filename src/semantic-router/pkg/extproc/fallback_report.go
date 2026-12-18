package extproc

import (
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
)

// fallbackFailures are the attempts that failed, in order, before the
// fallback candidate serving the response; none when the response is not a
// fallback candidate's.
func fallbackFailures(ctx *RequestContext) []fallback.AttemptOutcome {
	if ctx == nil || ctx.ResponsePath != headers.ResponsePathFallback || ctx.FallbackRecord == nil {
		return nil
	}
	var failed []fallback.AttemptOutcome
	for _, attempt := range ctx.FallbackRecord.Attempts {
		if attempt.Discarded {
			failed = append(failed, attempt)
		}
	}
	return failed
}

// fallbackFailureItem names a failed attempt's model with its HTTP status,
// when it had one.
func fallbackFailureItem(item headers.Item, attempt fallback.AttemptOutcome) headers.Item {
	if attempt.StatusCode != 0 {
		item = item.With("status", headers.Integer(int64(attempt.StatusCode)))
	}
	return item
}

// unansweredChainFailures are the attempts of a fallback chain that ended
// with no candidate answering, every one of which failed; none when the chain
// answered or never ran.
func unansweredChainFailures(ctx *RequestContext) []fallback.AttemptOutcome {
	record := ctx.FallbackRecord
	if record == nil || ctx.ResponsePath == headers.ResponsePathFallback || record.FinalStatus == "" || record.FinalStatus == "succeeded" {
		return nil
	}
	var failed []fallback.AttemptOutcome
	for _, attempt := range record.Attempts {
		if attempt.Discarded {
			failed = append(failed, attempt)
		}
	}
	return failed
}

// fallbackWarnings are the x-vsr-warnings members of a fallback chain: one
// per model that failed before the candidate that answered, or, when none
// answered, one per model that failed; then one per candidate the chain
// passed over before calling it, with why, such as circuit_open for a backend
// its breaker, or the session's own backoff from it, kept the chain from.
func fallbackWarnings(ctx *RequestContext) []headers.Item {
	if ctx == nil || ctx.FallbackRecord == nil {
		return nil
	}
	failed := fallbackFailures(ctx)
	if failed == nil {
		failed = unansweredChainFailures(ctx)
	}
	if failed == nil {
		return nil
	}
	var warnings []headers.Item
	for _, attempt := range failed {
		warnings = append(warnings, fallbackFailureItem(headers.Token(headers.WarningFallback).With("model", headers.String(attempt.Model)), attempt))
	}
	for _, skipped := range ctx.FallbackRecord.Skipped {
		warnings = append(warnings, headers.Token(headers.WarningFallback).
			With("model", headers.String(skipped.Model)).With("skipped", headers.String(skipped.Reason)))
	}
	return warnings
}
