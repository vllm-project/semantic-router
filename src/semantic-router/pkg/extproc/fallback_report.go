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

// fallbackWarnings are the x-vsr-warnings members of a fallback candidate's
// response: one per model that failed before it.
func fallbackWarnings(ctx *RequestContext) []headers.Item {
	var warnings []headers.Item
	for _, attempt := range fallbackFailures(ctx) {
		warnings = append(warnings, fallbackFailureItem(headers.Token(headers.WarningFallback).With("model", headers.String(attempt.Model)), attempt))
	}
	return warnings
}
