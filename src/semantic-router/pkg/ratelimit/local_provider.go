package ratelimit

import (
	"cmp"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// LocalLimiter is an in-process rate limiter inspired by the Envoy AI Gateway's
// usage-based rate limiting. It supports two rule types:
//
//   - requests_per_unit (RPM): classic request counting per time window
//   - tokens_per_unit  (TPM): token budget tracking (AI Gateway-style)
//
// Rules are matched by user/group/model patterns. Token usage is reported
// after response via Report() to decrement token budgets.
//
// This provider uses sliding window counters keyed by a composite of
// user+model+rule, providing per-user per-model granularity without
// requiring an external service.
type LocalLimiter struct {
	rules   []Rule
	buckets sync.Map // key → *bucket
	// pruneEvery is the shortest rule unit, how often expired buckets are
	// dropped; lastPrune is when they last were, in Unix nanoseconds.
	pruneEvery time.Duration
	lastPrune  atomic.Int64
}

// Rule defines a single rate limit rule.
type Rule struct {
	Name            string
	Match           RuleMatch
	RequestsPerUnit int
	TokensPerUnit   int
	Unit            time.Duration
}

// RuleMatch specifies which requests a rule applies to.
// Empty string matches everything; "*" is an explicit wildcard.
type RuleMatch struct {
	User  string
	Group string
	Model string
}

type bucket struct {
	mu        sync.Mutex
	count     int64
	windowEnd time.Time
	unit      time.Duration
	limit     int64
	// pruned marks a bucket dropped from the limiter; the key's next bucket
	// counts its window.
	pruned bool
}

// NewLocalLimiter creates a local limiter with the given rules.
func NewLocalLimiter(rules []Rule) *LocalLimiter {
	l := &LocalLimiter{rules: rules}
	for _, rule := range rules {
		if l.pruneEvery == 0 || rule.Unit < l.pruneEvery {
			l.pruneEvery = rule.Unit
		}
	}
	return l
}

func (l *LocalLimiter) Name() string {
	return "local-limiter"
}

// Check evaluates all matching rules. If any rule's budget is exhausted,
// the request is denied and quota consumed from buckets checked earlier for
// this request is refunded, so denied requests do not burn budget.
func (l *LocalLimiter) Check(ctx Context) (*Decision, error) {
	decision, _ := l.reserve(ctx, false)
	return decision, nil
}

type quotaCharge struct {
	bucket      *bucket
	cost        int64
	windowEnd   time.Time
	modelScoped bool
}

func (l *LocalLimiter) reserve(ctx Context, modelsOnly bool) (*Decision, []quotaCharge) {
	now := time.Now()
	l.pruneExpired(now)
	decision := &Decision{Allowed: true, Remaining: -1, Limit: -1, Provider: l.Name()}
	var charges []quotaCharge
	consume := func(ruleIndex int, rule *Rule, kind string, limit, cost int64) bool {
		key := l.bucketKey(ruleIndex, rule.Name, ctx.UserID, quotaModel(rule, ctx), kind)
		b := l.lockedBucket(key, limit, rule.Unit)
		allowed, remaining, resetAt := b.tryConsume(cost, now)
		b.mu.Unlock()
		if !allowed {
			refundQuota(charges)
			decision.Allowed = false
			decision.Remaining, decision.Limit = remaining, limit
			decision.ResetAt, decision.RetryAfter = resetAt, time.Until(resetAt)
			return false
		}
		if cost > 0 {
			charges = append(charges, quotaCharge{b, cost, resetAt, modelRule(rule)})
		}
		if decision.Remaining < 0 || remaining < decision.Remaining {
			decision.Remaining = remaining
		}
		if decision.Limit < 0 || limit < decision.Limit {
			decision.Limit = limit
		}
		if decision.ResetAt.IsZero() || resetAt.Before(decision.ResetAt) {
			decision.ResetAt = resetAt
		}
		return true
	}

	for i := range l.rules {
		rule := &l.rules[i]
		if !l.ruleMatches(rule, ctx) || modelsOnly && !modelRule(rule) {
			continue
		}
		if rule.RequestsPerUnit > 0 && !consume(i, rule, "rpm", int64(rule.RequestsPerUnit), 1) {
			return decision, nil
		}
		if rule.TokensPerUnit > 0 && !consume(i, rule, "tpm", int64(rule.TokensPerUnit), int64(max(0, ctx.TokenCount))) {
			return decision, nil
		}
	}
	decision.Remaining, decision.Limit = max(0, decision.Remaining), max(0, decision.Limit)
	return decision, charges
}

func refundQuota(charges []quotaCharge) {
	for _, charge := range charges {
		charge.bucket.refund(charge.cost, charge.windowEnd)
	}
}

// Report records actual token usage from LLM responses for TPM rules.
// This settles the token budget with the provider's input and output counts
// in place of the estimated input token count charged during Check().
func (l *LocalLimiter) Report(ctx Context, usage TokenUsage) error {
	for i := range l.rules {
		rule := &l.rules[i]
		// Check() charged the rules that match the model it admitted.
		estimated := l.ruleMatches(rule, ctx)
		used := estimated
		if usage.Model != "" && modelRule(rule) {
			call := ctx
			call.Model = usage.Model
			used = l.ruleMatches(rule, call)
		}
		if rule.TokensPerUnit <= 0 || !estimated && !used {
			continue
		}

		key := l.bucketKey(i, rule.Name, ctx.UserID, quotaModel(rule, ctx), "tpm")

		// Check() charged the Router's estimate of the input tokens. Settle
		// that estimate against the provider's count, so an image, a tool
		// schema or context the Router counted low is charged what it cost,
		// and one it counted high is refunded, then add the output tokens
		// that were unknown at Check() time. A response without a prompt
		// count leaves the estimate as it was charged.
		var delta int64
		if used {
			delta = int64(usage.InputTokens) + int64(usage.OutputTokens)
		}
		if estimated && usage.InputTokens > 0 {
			delta -= int64(max(0, ctx.TokenCount))
		}
		if delta != 0 {
			b := l.lockedBucket(key, int64(rule.TokensPerUnit), rule.Unit)
			b.adjust(delta, time.Now(), ctx.AdmittedAt)
			b.mu.Unlock()
			logging.Debugf("Rate limit report: rule=%s user=%s model=%s input_tokens=%d estimated_input_tokens=%d output_tokens=%d adjustment=%d",
				rule.Name, ctx.UserID, cmp.Or(usage.Model, ctx.Model), usage.InputTokens, ctx.TokenCount, usage.OutputTokens, delta)
		}
	}
	return nil
}

func (l *LocalLimiter) ruleMatches(rule *Rule, ctx Context) bool {
	if rule.Match.User != "" && rule.Match.User != "*" && rule.Match.User != ctx.UserID {
		return false
	}
	if modelRule(rule) && rule.Match.Model != ctx.Model && rule.Match.Model != ctx.NamedModel {
		return false
	}
	if rule.Match.Group != "" && rule.Match.Group != "*" {
		matched := false
		for _, g := range ctx.Groups {
			if g == rule.Match.Group {
				matched = true
				break
			}
		}
		if !matched {
			return false
		}
	}
	return true
}

func modelRule(rule *Rule) bool {
	return rule.Match.Model != "" && rule.Match.Model != "*"
}

func quotaModel(rule *Rule, ctx Context) string {
	if modelRule(rule) {
		return rule.Match.Model
	}
	if ctx.RequestModel != "" {
		return ctx.RequestModel
	}
	return ctx.Model
}

func (l *LocalLimiter) bucketKey(ruleIndex int, ruleName, userID, model, kind string) string {
	return strings.Join([]string{strconv.Itoa(ruleIndex), ruleName, userID, model, kind}, "|")
}

func (l *LocalLimiter) getOrCreateBucket(key string, limit int64, unit time.Duration) *bucket {
	if v, ok := l.buckets.Load(key); ok {
		return v.(*bucket)
	}
	b := &bucket{limit: limit, unit: unit}
	actual, _ := l.buckets.LoadOrStore(key, b)
	return actual.(*bucket)
}

// lockedBucket returns key's bucket, locked. A bucket pruned between the
// lookup and the lock is no longer key's, so the lookup repeats.
func (l *LocalLimiter) lockedBucket(key string, limit int64, unit time.Duration) *bucket {
	for {
		b := l.getOrCreateBucket(key, limit, unit)
		b.mu.Lock()
		if !b.pruned {
			return b
		}
		b.mu.Unlock()
	}
}

// pruneExpired drops the buckets whose window has ended, at most once per
// shortest rule unit. An expired bucket carries nothing into its next
// window, so no decision changes; without this the limiter keeps one bucket
// for every user and model it ever saw.
func (l *LocalLimiter) pruneExpired(now time.Time) {
	last := l.lastPrune.Load()
	if now.UnixNano()-last < int64(l.pruneEvery) || !l.lastPrune.CompareAndSwap(last, now.UnixNano()) {
		return
	}
	l.buckets.Range(func(key, value any) bool {
		b := value.(*bucket)
		b.mu.Lock()
		if now.After(b.windowEnd) {
			b.pruned = true
			l.buckets.CompareAndDelete(key, b)
		}
		b.mu.Unlock()
		return true
	})
}

// tryConsume attempts to consume `cost` from the bucket, whose lock the
// caller holds. Returns (allowed, remaining, windowEnd).
func (b *bucket) tryConsume(cost int64, now time.Time) (bool, int64, time.Time) {
	if now.After(b.windowEnd) {
		b.count = 0
		b.windowEnd = now.Add(b.unit)
	}

	remaining := max(0, b.limit-b.count)
	if cost > remaining {
		return false, remaining, b.windowEnd
	}

	b.count += cost
	return true, remaining - cost, b.windowEnd
}

// adjust settles the bucket, whose lock the caller holds, with the usage a
// response reported, without checking: a positive delta is spend the request
// did not reserve, a negative one is a reservation the response did not use.
// A reservation is refunded only into the window that holds it, so a request
// that settles after its window ended credits nothing to the next one. The
// count never drops below zero.
func (b *bucket) adjust(delta int64, now, admittedAt time.Time) {
	if now.After(b.windowEnd) {
		b.count = 0
		b.windowEnd = now.Add(b.unit)
	}
	if delta < 0 && (admittedAt.IsZero() || admittedAt.Before(b.windowEnd.Add(-b.unit))) {
		return
	}

	b.count = max(0, b.count+delta)
}

// refund returns quota that was consumed earlier for a request that was
// ultimately denied. It is a no-op if the window has rolled over since the
// consumption, so a refund never credits a fresh window.
func (b *bucket) refund(cost int64, windowEnd time.Time) {
	b.mu.Lock()
	defer b.mu.Unlock()

	if !b.windowEnd.Equal(windowEnd) {
		return
	}

	b.count -= cost
	if b.count < 0 {
		b.count = 0
	}
}

// ParseUnit converts a unit string to a time.Duration.
func ParseUnit(unit string) time.Duration {
	switch strings.ToLower(unit) {
	case "second":
		return time.Second
	case "minute":
		return time.Minute
	case "hour":
		return time.Hour
	case "day":
		return 24 * time.Hour
	default:
		return time.Minute
	}
}
