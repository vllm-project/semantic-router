package extproc

import (
	"context"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/retention"
)

// retentionDropReason is the canonical skip-reason value used in metrics, log
// and trace attributes when a cache write is skipped because the matched
// decision declared `retention: {drop: true}`. Sharing the same key
// (tracing.AttrCacheWriteSkippedReason) with other skip causes lets operators
// query a single attribute to see why a cache write was skipped.
const retentionDropReason = "retention.drop"

// ShouldSkipCacheWrite reports whether the cache write must be skipped for
// the given request context, based solely on the decision's retention.
// The boolean indicates skip; the string is the canonical reason for
// metrics/log/trace observability.
//
// Contract (issues #1747, #2009):
//   - Only `retention.drop=true` triggers a write skip here.
//   - `ttl_turns` is consumed separately as a per-entry TTL bound
//     (applyRetentionTTLOverride), not as a skip; `drop` and `ttl_turns` are
//     mutually exclusive by validation.
//   - `keep_current_model` makes protection keep the model its key holds
//     (heldModelProtectedResult), and `move` routes from it along the
//     decision's ladder (applicableDecisions). `prefer_prefix_retention` is
//     emitted to the pool as a response header.
//   - This gate does NOT affect cache reads; read-side gating lives in
//     req_filter_cache.go.
func ShouldSkipCacheWrite(ctx *RequestContext) (bool, string) {
	if retentionDropsResponseContent(ctx) {
		return true, retentionDropReason
	}
	return false, ""
}

// retentionDropsResponseContent applies to Router-owned response content
// writes: response caches, memory extraction, and retained Responses objects.
// It does not delete existing objects or disable explicit history reads.
func retentionDropsResponseContent(ctx *RequestContext) bool {
	return ctx != nil && ctx.Retention != nil &&
		ctx.Retention.Drop != nil && *ctx.Retention.Drop
}

// retentionDefaultSecondsPerTurn approximates one conversation turn as this many
// wall-clock seconds, bridging the turn-based `ttl_turns` directive to the
// seconds-based semantic-cache expiry. A configurable knob is follow-up work.
const retentionDefaultSecondsPerTurn = 60

// retentionTTLOverrideSeconds converts a decision's retention `ttl_turns` into a
// per-entry cache TTL in seconds. Only a positive ttl_turns produces an override
// (nil and zero fall through); returns (seconds, true) only when one applies.
func retentionTTLOverrideSeconds(ctx *RequestContext) (int, bool) {
	if ctx == nil || ctx.Retention == nil || ctx.Retention.TTLTurns == nil {
		return 0, false
	}
	turns := *ctx.Retention.TTLTurns
	if turns <= 0 {
		return 0, false
	}
	return turns * retentionDefaultSecondsPerTurn, true
}

// applyRetentionTTLOverride returns the cache-write TTL (seconds) to use: the
// decision's retention `ttl_turns` shortens the base TTL and never lengthens
// it. A negative base (a store without expiry) takes ttl_turns, and a zero
// base (no store) stays zero. Callers compute the base TTL (the plugin's
// ttl_seconds, else the store's, bounded by the caller's ttl) first and pass
// it here. This runs only after the drop gate (ShouldSkipCacheWrite); drop
// and ttl_turns are mutually exclusive by validation.
func applyRetentionTTLOverride(base int, ctx *RequestContext) int {
	if override, ok := retentionTTLOverrideSeconds(ctx); ok && (base < 0 || override < base) {
		return override
	}
	return base
}

// observeDecisionRetention records every declared field of the decision's
// retention to log + trace. It is invoked once per matched decision
// (right after the deep clone in applyDecisionResultToContext). Fields that
// are nil are not recorded — preserving the tri-state (unset vs explicit zero)
// semantics of the schema.
//
// This records every declared field for audit (DSL → AST → config → ctx →
// log/trace) regardless of which fields the runtime consumes, complementing the
// retention member of x-vsr-trace so operators can verify wiring end-to-end.
func observeDecisionRetention(ctx *RequestContext) {
	if ctx == nil || ctx.Retention == nil {
		return
	}
	r := ctx.Retention
	span := trace.SpanFromContext(ctx.TraceContext)
	fields := map[string]interface{}{"request_id": ctx.RequestID}
	if ctx.VSRSelectedDecisionName != "" {
		fields["decision"] = ctx.VSRSelectedDecisionName
	}

	if r.Drop != nil {
		fields["vsr.retention.drop"] = *r.Drop
		if span.IsRecording() {
			span.SetAttributes(attribute.Bool("vsr.retention.drop", *r.Drop))
		}
	}
	if r.TTLTurns != nil {
		fields["vsr.retention.ttl_turns"] = *r.TTLTurns
		if span.IsRecording() {
			span.SetAttributes(attribute.Int("vsr.retention.ttl_turns", *r.TTLTurns))
		}
	}
	if r.KeepCurrentModel != nil {
		fields["vsr.retention.keep_current_model"] = *r.KeepCurrentModel
		if span.IsRecording() {
			span.SetAttributes(attribute.Bool("vsr.retention.keep_current_model", *r.KeepCurrentModel))
		}
	}
	if r.PreferPrefixRetention != nil {
		fields["vsr.retention.prefer_prefix_retention"] = *r.PreferPrefixRetention
		if span.IsRecording() {
			span.SetAttributes(attribute.Bool("vsr.retention.prefer_prefix_retention", *r.PreferPrefixRetention))
		}
	}
	if r.Move != "" {
		fields["vsr.retention.move"] = r.Move
		if span.IsRecording() {
			span.SetAttributes(attribute.String("vsr.retention.move", r.Move))
		}
	}
	if ctx.RetentionOutcome != nil {
		fields["vsr.retention.status"] = string(ctx.RetentionOutcome.Status)
		fields["vsr.retention.reason"] = ctx.RetentionOutcome.Reason
		if span.IsRecording() {
			span.SetAttributes(
				attribute.String("vsr.retention.status", string(ctx.RetentionOutcome.Status)),
				attribute.String("vsr.retention.reason", ctx.RetentionOutcome.Reason),
			)
		}
	}
	logging.ComponentDebugEvent("extproc", "retention_directive_observed", fields)
}

// logRetentionSkip records a structured log entry when the cache write is
// skipped due to a retention directive. Kept separate from the trace attr so
// that callers can choose to log + set-attr at distinct points (the trace
// attr is set inline in updateResponseCache / cacheStreamingResponse to share
// the AttrCacheWriteSkippedReason key with other skip causes).
func logRetentionSkip(ctx *RequestContext, reason string) {
	if ctx == nil {
		return
	}
	logging.ComponentEvent("extproc", "cache_write_skipped_retention", map[string]interface{}{
		"request_id": ctx.RequestID,
		"decision":   ctx.VSRSelectedDecisionName,
		"reason":     reason,
	})
}

// applyDecisionRetention stores a deep clone of the matched decision's
// retention on the request context. The clone is required because the
// retention holds tri-state pointers; a shallow copy would alias the
// read-only config tree and any downstream mutation could poison
// configuration shared by other in-flight requests.
//
// Returns the clone (nil if the decision declares no retention).
func applyDecisionRetention(decision *config.Decision, ctx *RequestContext) *config.DecisionRetention {
	if decision == nil || ctx == nil || decision.Retention == nil {
		return nil
	}
	source := decision.Retention
	ctx.Retention = &config.DecisionRetention{
		Drop:                  cloneBoolPtr(source.Drop),
		TTLTurns:              cloneIntPtr(source.TTLTurns),
		KeepCurrentModel:      cloneBoolPtr(source.KeepCurrentModel),
		PreferPrefixRetention: cloneBoolPtr(source.PreferPrefixRetention),
		Move:                  source.Move,
	}
	outcome := retention.Resolve(contextForRetention(ctx), ctx.Retention, nil)
	ctx.RetentionOutcome = &outcome
	return ctx.Retention
}

func contextForRetention(ctx *RequestContext) context.Context {
	if ctx == nil || ctx.TraceContext == nil {
		return context.Background()
	}
	return ctx.TraceContext
}

func cloneBoolPtr(p *bool) *bool {
	if p == nil {
		return nil
	}
	v := *p
	return &v
}

func cloneIntPtr(p *int) *int {
	if p == nil {
		return nil
	}
	v := *p
	return &v
}
