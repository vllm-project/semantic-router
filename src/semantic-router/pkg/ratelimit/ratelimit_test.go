package ratelimit

import (
	"fmt"
	"testing"
	"time"
)

// ── Decision basics ──

func TestDecisionDefaults(t *testing.T) {
	d := &Decision{}
	if d.Allowed {
		t.Error("zero-value Decision.Allowed should be false")
	}
	if d.Remaining != 0 {
		t.Errorf("zero-value Remaining = %d, want 0", d.Remaining)
	}
}

// ── TokenUsage ──

func TestTokenUsageFields(t *testing.T) {
	u := TokenUsage{InputTokens: 10, OutputTokens: 20, TotalTokens: 30}
	if u.TotalTokens != u.InputTokens+u.OutputTokens {
		t.Errorf("TotalTokens = %d, want %d", u.TotalTokens, u.InputTokens+u.OutputTokens)
	}
}

func TestFinalQuotaChargesRequestAndSelectedModelOnce(t *testing.T) {
	limiter := NewLocalLimiter([]Rule{
		{Name: "request", RequestsPerUnit: 2, TokensPerUnit: 5, Unit: time.Hour},
		{Name: "proposal", Match: RuleMatch{Model: "small"}, RequestsPerUnit: 1, Unit: time.Hour},
		{Name: "alternate", Match: RuleMatch{Model: "wide"}, RequestsPerUnit: 1, TokensPerUnit: 4, Unit: time.Hour},
	})
	resolver := NewRateLimitResolver(limiter)
	request := Context{UserID: "user", Model: "small", TokenCount: 1}
	reservation, admission := resolver.ReserveLocal(request)
	if !admission.Allowed {
		t.Fatalf("proposal denied: %+v", admission)
	}
	selected := Context{UserID: "user", Model: "wide", RequestModel: "small", TokenCount: 1}
	admission, err := resolver.Finalize(selected, reservation)
	if err != nil || !admission.Allowed {
		t.Fatalf("selected model quota denied: %+v, %v", admission, err)
	}
	resolver.Report(selected, TokenUsage{OutputTokens: 3})
	probe := request
	probe.TokenCount = 2
	admission, err = limiter.Check(probe)
	if err != nil || admission.Allowed || admission.Limit != 5 {
		t.Fatalf("response usage was not settled in the original request bucket: %+v, %v", admission, err)
	}
	admission, err = limiter.Check(request)
	if err != nil || !admission.Allowed {
		t.Fatalf("proposal quota was not released or the request was charged twice: %+v, %v", admission, err)
	}
	admission, err = limiter.Check(selected)
	if err != nil || admission.Allowed {
		t.Fatalf("selected model quota allowed another request: %+v, %v", admission, err)
	}
}

func TestReleaseModelQuotaKeepsRequestCharges(t *testing.T) {
	limiter := NewLocalLimiter([]Rule{
		{Name: "request", TokensPerUnit: 3, Unit: time.Minute},
		{Name: "small", Match: RuleMatch{Model: "small"}, TokensPerUnit: 1, Unit: time.Minute},
	})
	resolver := NewRateLimitResolver(limiter)
	ctx := Context{Model: "small", TokenCount: 1}
	reservation, decision := resolver.ReserveLocal(ctx)
	if !decision.Allowed {
		t.Fatalf("proposal denied: %+v", decision)
	}
	reservation.ReleaseModelQuota()
	if next, err := limiter.Check(ctx); err != nil || !next.Allowed {
		t.Fatalf("model tokens were not released: %+v, %v", next, err)
	}
	reservation.ReleaseModelQuota()
	if next, err := limiter.Check(ctx); err != nil || next.Allowed || next.Limit != 1 {
		t.Fatalf("repeat release refunded another request's tokens: %+v, %v", next, err)
	}
	ctx.TokenCount = 2
	if next, err := limiter.Check(ctx); err != nil || next.Allowed || next.Limit != 3 {
		t.Fatalf("expected the request token limit to apply: %+v, %v", next, err)
	}
}

func TestFinalModelDenialRefundsLocalReservations(t *testing.T) {
	for _, scope := range []string{"rpm", "tpm"} {
		t.Run(scope, func(t *testing.T) {
			requestRule := Rule{Name: "request", Unit: time.Hour}
			switch scope {
			case "rpm":
				requestRule.RequestsPerUnit = 1
			case "tpm":
				requestRule.TokensPerUnit = 2
			}
			limiter := NewLocalLimiter([]Rule{
				requestRule,
				{Name: "proposal", Match: RuleMatch{Model: "small"}, RequestsPerUnit: 1, Unit: time.Hour},
				{Name: "alternate", Match: RuleMatch{Model: "wide"}, TokensPerUnit: 1, Unit: time.Hour},
			})
			resolver := NewRateLimitResolver(limiter)
			proposal := Context{Model: "small", TokenCount: 2}
			reservation, decision := resolver.ReserveLocal(proposal)
			if !decision.Allowed {
				t.Fatalf("proposal denied: %+v", decision)
			}
			decision, err := resolver.Finalize(Context{Model: "wide", RequestModel: "small", TokenCount: 2}, reservation)
			if err != nil || decision.Allowed {
				t.Fatalf("final model check = %+v, %v", decision, err)
			}
			proposal.TokenCount = 1
			decision, err = limiter.Check(proposal)
			if err != nil || !decision.Allowed {
				t.Fatalf("follow-up denied after model quota rejection: %+v, %v", decision, err)
			}
			reservation.refund()
			reservation.refund()
			probe := proposal
			probe.TokenCount = 2
			decision, err = limiter.Check(probe)
			if err != nil || decision.Allowed {
				t.Fatalf("repeat refund released another request's charge: %+v, %v", decision, err)
			}
		})
	}
}

func TestEnvoyKeepsGroupAndModelQuotaDescriptorsTogether(t *testing.T) {
	provider := &EnvoyRLSProvider{}
	ctx := Context{UserID: "user", Groups: []string{"group"}, Model: "wide"}
	descriptors := provider.buildDescriptors(ctx)
	if len(descriptors) != 2 || len(descriptors[0].GetEntries()) != 2 ||
		descriptors[0].GetEntries()[1].GetValue() != "wide" ||
		len(descriptors[1].GetEntries()) != 1 || descriptors[1].GetEntries()[0].GetKey() != "group" {
		t.Fatalf("rate limit descriptors = %v, want user/model and group together", descriptors)
	}
}

func TestExternalQuotaDenialRefundsLocalReservation(t *testing.T) {
	limiter := NewLocalLimiter([]Rule{{Name: "local", RequestsPerUnit: 1, Unit: time.Hour}})
	external := &mockProvider{name: "external", decision: &Decision{Allowed: false}}
	resolver := NewRateLimitResolver(external, limiter)
	ctx := Context{Model: "small"}
	reservation, decision := resolver.ReserveLocal(ctx)
	if !decision.Allowed {
		t.Fatalf("local precheck was rejected: %+v", decision)
	}
	decision, err := resolver.Finalize(ctx, reservation)
	if err != nil || decision.Allowed {
		t.Fatalf("external check = %+v, %v", decision, err)
	}
	decision, err = limiter.Check(ctx)
	if err != nil || !decision.Allowed {
		t.Fatalf("external denial kept local quota: %+v, %v", decision, err)
	}
}

// An immediate check that a later provider rejects, by a denial or by an
// error with fail_open off, releases the local quota it charged. A fail-open
// error admits the check, so the check keeps its charge.
func TestCheckRefundsLocalQuotaAfterProviderDenial(t *testing.T) {
	for _, tc := range []struct {
		name     string
		failOpen bool
		external mockProvider
		admitted bool
		wantErr  bool
	}{
		{name: "denial", external: mockProvider{decision: &Decision{Allowed: false}}},
		{name: "fail-closed error", external: mockProvider{err: fmt.Errorf("connection refused")}, wantErr: true},
		{name: "fail-open error", failOpen: true, external: mockProvider{err: fmt.Errorf("connection refused")}, admitted: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			limiter := NewLocalLimiter([]Rule{{Name: "local", RequestsPerUnit: 1, Unit: time.Hour}})
			external := tc.external
			external.name = "external"
			resolver := NewRateLimitResolver(limiter, &external)
			resolver.SetFailOpen(tc.failOpen)
			ctx := Context{UserID: "user", Model: "small"}
			decision, err := resolver.Check(ctx)
			if decision.Allowed != tc.admitted || (err != nil) != tc.wantErr {
				t.Fatalf("first check = %+v, %v; want allowed=%v, error=%v", decision, err, tc.admitted, tc.wantErr)
			}
			// The one-request window has room for the next check only if the
			// first one was rejected and released its charge.
			external.decision, external.err = &Decision{Allowed: true}, nil
			decision, err = resolver.Check(ctx)
			if err != nil || decision.Allowed == tc.admitted {
				t.Fatalf("second check = %+v, %v; want allowed=%v", decision, err, !tc.admitted)
			}
			if tc.admitted && decision.Provider != limiter.Name() {
				t.Fatalf("second check denied by %q, want %q", decision.Provider, limiter.Name())
			}
		})
	}
}

// ── ParseUnit ──

func TestParseUnit(t *testing.T) {
	tests := []struct {
		input string
		want  time.Duration
	}{
		{"second", time.Second},
		{"minute", time.Minute},
		{"hour", time.Hour},
		{"day", 24 * time.Hour},
		{"SECOND", time.Second},
		{"MINUTE", time.Minute},
		{"unknown", time.Minute}, // default
	}
	for _, tc := range tests {
		if got := ParseUnit(tc.input); got != tc.want {
			t.Errorf("ParseUnit(%q) = %v, want %v", tc.input, got, tc.want)
		}
	}
}

// ── mockProvider ──

type mockProvider struct {
	name     string
	decision *Decision
	err      error
	reported []TokenUsage
}

func (m *mockProvider) Name() string { return m.name }
func (m *mockProvider) Check(_ Context) (*Decision, error) {
	if m.err != nil {
		return nil, m.err
	}
	return m.decision, nil
}

func (m *mockProvider) Report(_ Context, usage TokenUsage) error {
	m.reported = append(m.reported, usage)
	return nil
}

// ── RateLimitResolver — nil safety ──

func TestRateLimitResolverNil(t *testing.T) {
	var resolver *RateLimitResolver

	d, err := resolver.Check(Context{})
	if err != nil {
		t.Fatalf("nil resolver should not error: %v", err)
	}
	if !d.Allowed {
		t.Error("nil resolver should allow")
	}

	// Report should not panic
	resolver.Report(Context{}, TokenUsage{})

	if got := resolver.ProviderNames(); got != nil {
		t.Errorf("nil resolver ProviderNames = %v, want nil", got)
	}
	if resolver.FailOpen() {
		t.Error("nil resolver FailOpen should be false")
	}
}

// ── RateLimitResolver — empty chain ──

func TestRateLimitResolverEmpty(t *testing.T) {
	resolver := NewRateLimitResolver()

	d, err := resolver.Check(Context{})
	if err != nil {
		t.Fatalf("empty resolver should not error: %v", err)
	}
	if !d.Allowed {
		t.Error("empty resolver should allow")
	}
}

// ── RateLimitResolver — all allow ──

func TestRateLimitResolverAllAllow(t *testing.T) {
	providerA := &mockProvider{
		name: "A",
		decision: &Decision{
			Allowed:   true,
			Remaining: 50,
			Limit:     100,
			ResetAt:   time.Now().Add(30 * time.Second),
		},
	}
	providerB := &mockProvider{
		name: "B",
		decision: &Decision{
			Allowed:   true,
			Remaining: 20,
			Limit:     50,
			ResetAt:   time.Now().Add(60 * time.Second),
		},
	}

	resolver := NewRateLimitResolver(providerA, providerB)
	d, err := resolver.Check(Context{UserID: "alice", Model: "gpt-4"})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !d.Allowed {
		t.Error("expected allowed when all providers allow")
	}
	if d.Remaining != 20 {
		t.Errorf("Remaining = %d, want 20 (most restrictive)", d.Remaining)
	}
	if d.Limit != 50 {
		t.Errorf("Limit = %d, want 50 (most restrictive)", d.Limit)
	}
}

// ── RateLimitResolver — first deny ──

func TestRateLimitResolverFirstDeny(t *testing.T) {
	providerA := &mockProvider{
		name: "A",
		decision: &Decision{
			Allowed:    false,
			Remaining:  0,
			Limit:      100,
			RetryAfter: 10 * time.Second,
		},
	}
	providerB := &mockProvider{
		name: "B",
		decision: &Decision{
			Allowed:   true,
			Remaining: 50,
			Limit:     100,
		},
	}

	resolver := NewRateLimitResolver(providerA, providerB)
	d, err := resolver.Check(Context{UserID: "alice"})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if d.Allowed {
		t.Error("expected denied when first provider denies")
	}
	if d.Provider != "A" {
		t.Errorf("Provider = %q, want %q", d.Provider, "A")
	}
}

// ── RateLimitResolver — second deny ──

func TestRateLimitResolverSecondDeny(t *testing.T) {
	providerA := &mockProvider{
		name: "A",
		decision: &Decision{
			Allowed:   true,
			Remaining: 50,
			Limit:     100,
		},
	}
	providerB := &mockProvider{
		name: "B",
		decision: &Decision{
			Allowed:    false,
			Remaining:  0,
			Limit:      10,
			RetryAfter: 5 * time.Second,
		},
	}

	resolver := NewRateLimitResolver(providerA, providerB)
	d, err := resolver.Check(Context{UserID: "alice"})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if d.Allowed {
		t.Error("expected denied when second provider denies")
	}
	if d.Provider != "B" {
		t.Errorf("Provider = %q, want %q", d.Provider, "B")
	}
}

// ── RateLimitResolver — fail-closed (default) ──

func TestRateLimitResolverFailClosed(t *testing.T) {
	providerA := &mockProvider{
		name: "A",
		err:  fmt.Errorf("connection refused"),
	}

	resolver := NewRateLimitResolver(providerA)
	d, err := resolver.Check(Context{UserID: "alice"})
	if err == nil {
		t.Fatal("expected error in fail-closed mode")
	}
	if d.Allowed {
		t.Error("expected denied in fail-closed mode on error")
	}
}

// ── RateLimitResolver — fail-open ──

func TestRateLimitResolverFailOpen(t *testing.T) {
	providerA := &mockProvider{
		name: "A",
		err:  fmt.Errorf("connection refused"),
	}
	providerB := &mockProvider{
		name: "B",
		decision: &Decision{
			Allowed:   true,
			Remaining: 50,
			Limit:     100,
		},
	}

	resolver := NewRateLimitResolver(providerA, providerB)
	resolver.SetFailOpen(true)

	d, err := resolver.Check(Context{UserID: "alice"})
	if err != nil {
		t.Fatalf("fail-open should not error: %v", err)
	}
	if !d.Allowed {
		t.Error("expected allowed in fail-open mode")
	}
}

// ── RateLimitResolver — SetFailOpen / FailOpen ──

func TestRateLimitResolverFailOpenToggle(t *testing.T) {
	resolver := NewRateLimitResolver()

	if resolver.FailOpen() {
		t.Error("default FailOpen should be false")
	}
	resolver.SetFailOpen(true)
	if !resolver.FailOpen() {
		t.Error("FailOpen should be true after SetFailOpen(true)")
	}
	resolver.SetFailOpen(false)
	if resolver.FailOpen() {
		t.Error("FailOpen should be false after SetFailOpen(false)")
	}
}

// ── RateLimitResolver — ProviderNames ──

func TestRateLimitResolverProviderNames(t *testing.T) {
	resolver := NewRateLimitResolver(
		&mockProvider{name: "envoy-ratelimit"},
		&mockProvider{name: "local-limiter"},
	)
	names := resolver.ProviderNames()
	if len(names) != 2 || names[0] != "envoy-ratelimit" || names[1] != "local-limiter" {
		t.Errorf("ProviderNames() = %v, want [envoy-ratelimit local-limiter]", names)
	}
}

// ── RateLimitResolver — Report ──

func TestRateLimitResolverReport(t *testing.T) {
	pA := &mockProvider{name: "A", decision: &Decision{Allowed: true}}
	pB := &mockProvider{name: "B", decision: &Decision{Allowed: true}}

	resolver := NewRateLimitResolver(pA, pB)
	usage := TokenUsage{InputTokens: 10, OutputTokens: 20, TotalTokens: 30}
	resolver.Report(Context{}, usage)

	if len(pA.reported) != 1 || pA.reported[0].TotalTokens != 30 {
		t.Errorf("provider A report = %v, want [%v]", pA.reported, usage)
	}
	if len(pB.reported) != 1 || pB.reported[0].TotalTokens != 30 {
		t.Errorf("provider B report = %v, want [%v]", pB.reported, usage)
	}
}

// ── LocalLimiter — RPM ──

func TestLocalLimiterRPM(t *testing.T) {
	limiter := NewLocalLimiter([]Rule{
		{
			Name:            "test-rpm",
			Match:           RuleMatch{User: "*"},
			RequestsPerUnit: 3,
			Unit:            time.Minute,
		},
	})

	ctx := Context{UserID: "alice", Model: "gpt-4"}

	// First 3 requests should be allowed
	for i := 0; i < 3; i++ {
		d, err := limiter.Check(ctx)
		if err != nil {
			t.Fatalf("request %d: unexpected error: %v", i+1, err)
		}
		if !d.Allowed {
			t.Fatalf("request %d: expected allowed", i+1)
		}
	}

	// 4th should be denied
	d, err := limiter.Check(ctx)
	if err != nil {
		t.Fatalf("request 4: unexpected error: %v", err)
	}
	if d.Allowed {
		t.Error("request 4: expected denied (RPM exhausted)")
	}
	if d.Remaining != 0 {
		t.Errorf("Remaining = %d, want 0", d.Remaining)
	}
}

// ── LocalLimiter — TPM ──

func TestLocalLimiterTPM(t *testing.T) {
	limiter := NewLocalLimiter([]Rule{
		{
			Name:          "test-tpm",
			Match:         RuleMatch{User: "*"},
			TokensPerUnit: 100,
			Unit:          time.Minute,
		},
	})

	ctx := Context{UserID: "alice", Model: "gpt-4", TokenCount: 40}

	// 40 + 40 = 80 < 100 → allowed
	d, err := limiter.Check(ctx)
	if err != nil {
		t.Fatalf("request 1: unexpected error: %v", err)
	}
	if !d.Allowed {
		t.Fatal("request 1: expected allowed")
	}

	d, err = limiter.Check(ctx)
	if err != nil {
		t.Fatalf("request 2: unexpected error: %v", err)
	}
	if !d.Allowed {
		t.Fatal("request 2: expected allowed (80 tokens used)")
	}

	// 80 + 40 = 120 > 100 → denied
	d, err = limiter.Check(ctx)
	if err != nil {
		t.Fatalf("request 3: unexpected error: %v", err)
	}
	if d.Allowed {
		t.Error("request 3: expected denied (TPM exhausted)")
	}
}

// ── LocalLimiter — group matching ──

func TestLocalLimiterGroupMatch(t *testing.T) {
	limiter := NewLocalLimiter([]Rule{
		{
			Name:            "free-rpm",
			Match:           RuleMatch{Group: "free-tier"},
			RequestsPerUnit: 2,
			Unit:            time.Minute,
		},
		{
			Name:            "premium-rpm",
			Match:           RuleMatch{Group: "premium-tier"},
			RequestsPerUnit: 100,
			Unit:            time.Minute,
		},
	})

	freeCtx := Context{UserID: "carol", Groups: []string{"free-tier"}, Model: "gpt-4"}
	premiumCtx := Context{UserID: "bob", Groups: []string{"premium-tier"}, Model: "gpt-4"}

	// Free user: 2 allowed, 3rd denied
	for i := 0; i < 2; i++ {
		d, _ := limiter.Check(freeCtx)
		if !d.Allowed {
			t.Fatalf("free request %d: expected allowed", i+1)
		}
	}
	d, _ := limiter.Check(freeCtx)
	if d.Allowed {
		t.Error("free request 3: expected denied")
	}

	// Premium user: should still be allowed
	d, _ = limiter.Check(premiumCtx)
	if !d.Allowed {
		t.Error("premium request 1: expected allowed")
	}
}

// ── LocalLimiter — model matching ──

func TestLocalLimiterModelMatch(t *testing.T) {
	limiter := NewLocalLimiter([]Rule{
		{
			Name:            "expensive-model",
			Match:           RuleMatch{User: "*", Model: "gpt-4"},
			RequestsPerUnit: 5,
			Unit:            time.Minute,
		},
	})

	gpt4Ctx := Context{UserID: "alice", Model: "gpt-4"}
	gpt3Ctx := Context{UserID: "alice", Model: "gpt-3.5-turbo"}

	// gpt-4: should match rule
	d, _ := limiter.Check(gpt4Ctx)
	if !d.Allowed || d.Limit != 5 {
		t.Errorf("gpt-4: expected allowed with limit 5, got allowed=%v limit=%d", d.Allowed, d.Limit)
	}

	// gpt-3.5-turbo: should NOT match (no rule applies)
	d, _ = limiter.Check(gpt3Ctx)
	if !d.Allowed {
		t.Error("gpt-3.5-turbo: expected allowed (no matching rule)")
	}
}

// ── LocalLimiter — Report ──

func TestLocalLimiterReport(t *testing.T) {
	limiter := NewLocalLimiter([]Rule{
		{
			Name:          "test-tpm",
			Match:         RuleMatch{User: "*"},
			TokensPerUnit: 100,
			Unit:          time.Minute,
		},
	})

	ctx := Context{UserID: "alice", Model: "gpt-4", TokenCount: 30}

	// Check consumes 30 input tokens
	d, _ := limiter.Check(ctx)
	if !d.Allowed {
		t.Fatal("expected allowed")
	}

	// Report 50 output tokens → total = 30 + 50 = 80
	_ = limiter.Report(ctx, TokenUsage{OutputTokens: 50})

	// Next request with 30 input tokens: 80 + 30 = 110 > 100 → denied
	d, _ = limiter.Check(ctx)
	if d.Allowed {
		t.Error("expected denied after report pushed usage over limit")
	}
}

func TestLocalLimiterOverdrawnTokens(t *testing.T) {
	for _, tc := range []struct {
		name            string
		requestsPerUnit int
		tokens          int
		wantAllowed     bool
		wantLimit       int64
	}{
		{"zero cost", 0, 0, true, 1000},
		{"positive cost", 0, 1, false, 1000},
		{"rpm exhausted", 1, 0, false, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			limiter := NewLocalLimiter([]Rule{{
				Name: "budget", RequestsPerUnit: tc.requestsPerUnit, TokensPerUnit: 1000, Unit: time.Hour,
			}})
			ctx := Context{UserID: "alice", Model: "gpt-4", TokenCount: 10}
			if d, err := limiter.Check(ctx); err != nil || !d.Allowed {
				t.Fatalf("initial check = %+v, %v, want admission", d, err)
			}
			if err := limiter.Report(ctx, TokenUsage{OutputTokens: 1000}); err != nil {
				t.Fatal(err)
			}

			ctx.TokenCount = tc.tokens
			d, err := limiter.Check(ctx)
			if err != nil {
				t.Fatal(err)
			}
			if d.Allowed != tc.wantAllowed || d.Remaining != 0 || d.Limit != tc.wantLimit {
				t.Errorf("allowed=%v remaining=%d limit=%d, want allowed=%v remaining=0 limit=%d",
					d.Allowed, d.Remaining, d.Limit, tc.wantAllowed, tc.wantLimit)
			}

			key := limiter.bucketKey(0, "budget", ctx.UserID, ctx.Model, "tpm")
			v, ok := limiter.buckets.Load(key)
			if !ok {
				t.Fatal("token bucket not found")
			}
			if got := v.(*bucket).count; got != 1010 {
				t.Errorf("consumed tokens = %d, want 1010", got)
			}
		})
	}
}

// ── LocalLimiter — window reset ──

func TestLocalLimiterWindowReset(t *testing.T) {
	limiter := NewLocalLimiter([]Rule{
		{
			Name:            "test-rpm",
			Match:           RuleMatch{User: "*"},
			RequestsPerUnit: 1,
			Unit:            50 * time.Millisecond,
		},
	})

	ctx := Context{UserID: "alice"}

	d, _ := limiter.Check(ctx)
	if !d.Allowed {
		t.Fatal("first request should be allowed")
	}

	d, _ = limiter.Check(ctx)
	if d.Allowed {
		t.Fatal("second request should be denied")
	}

	// Wait for window reset
	time.Sleep(60 * time.Millisecond)

	d, _ = limiter.Check(ctx)
	if !d.Allowed {
		t.Error("request after window reset should be allowed")
	}
}

// A bucket whose window ended carries nothing into its next window, so the
// limiter drops it instead of keeping one per user and model it ever saw. A
// live window survives the sweep.
func TestLocalLimiterDropsExpiredBuckets(t *testing.T) {
	limiter := NewLocalLimiter([]Rule{
		{Name: "short", RequestsPerUnit: 1, Unit: 20 * time.Millisecond},
		{Name: "hourly", Match: RuleMatch{User: "alice"}, RequestsPerUnit: 1, Unit: time.Hour},
	})
	alice := Context{UserID: "alice", Model: "m"}
	if d, _ := limiter.Check(alice); !d.Allowed {
		t.Fatal("first request should be allowed")
	}
	for i := range 100 {
		_, _ = limiter.Check(Context{UserID: fmt.Sprint(i), Model: "m"})
	}
	time.Sleep(30 * time.Millisecond)
	if d, _ := limiter.Check(alice); d.Allowed {
		t.Fatal("the live hourly window was dropped with the expired ones")
	}
	buckets := 0
	limiter.buckets.Range(func(_, _ any) bool {
		buckets++
		return true
	})
	// alice's hourly bucket and her new short window
	if buckets != 2 {
		t.Fatalf("buckets = %d, want 2", buckets)
	}
}

// ── LocalLimiter — no rules matches all ──

func TestLocalLimiterNoRules(t *testing.T) {
	limiter := NewLocalLimiter(nil)
	d, err := limiter.Check(Context{UserID: "alice"})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !d.Allowed {
		t.Error("no rules should allow all")
	}
}

// ── LocalLimiter — denied requests must not consume quota ──

func TestLocalLimiterDeniedRequestRefundsRPMInSameRule(t *testing.T) {
	limiter := NewLocalLimiter([]Rule{
		{
			Name:            "combined",
			Match:           RuleMatch{User: "*"},
			RequestsPerUnit: 2,
			TokensPerUnit:   5,
			Unit:            time.Minute,
		},
	})

	// Each oversized request is denied by TPM; the RPM slot consumed before
	// the TPM check must be refunded.
	for i := 0; i < 3; i++ {
		d, err := limiter.Check(Context{UserID: "alice", Model: "gpt-4", TokenCount: 6})
		if err != nil {
			t.Fatalf("denied request %d: unexpected error: %v", i+1, err)
		}
		if d.Allowed {
			t.Fatalf("denied request %d: expected TPM denial", i+1)
		}
	}

	// With refunds, the full RPM budget is still available.
	for i := 0; i < 2; i++ {
		d, err := limiter.Check(Context{UserID: "alice", Model: "gpt-4", TokenCount: 1})
		if err != nil {
			t.Fatalf("valid request %d: unexpected error: %v", i+1, err)
		}
		if !d.Allowed {
			t.Fatalf("valid request %d: denied, but TPM denials must not consume RPM quota", i+1)
		}
	}
}

func TestLocalLimiterDeniedRequestRefundsEarlierRule(t *testing.T) {
	limiter := NewLocalLimiter([]Rule{
		{
			Name:            "loose-rpm",
			Match:           RuleMatch{User: "*"},
			RequestsPerUnit: 3,
			Unit:            time.Minute,
		},
		{
			Name:          "strict-tpm",
			Match:         RuleMatch{User: "*"},
			TokensPerUnit: 5,
			Unit:          time.Minute,
		},
	})

	// Denied by the second rule; the first rule's quota must be refunded.
	for i := 0; i < 4; i++ {
		d, err := limiter.Check(Context{UserID: "alice", Model: "gpt-4", TokenCount: 6})
		if err != nil {
			t.Fatalf("denied request %d: unexpected error: %v", i+1, err)
		}
		if d.Allowed {
			t.Fatalf("denied request %d: expected strict-tpm denial", i+1)
		}
	}

	for i := 0; i < 3; i++ {
		d, err := limiter.Check(Context{UserID: "alice", Model: "gpt-4", TokenCount: 1})
		if err != nil {
			t.Fatalf("valid request %d: unexpected error: %v", i+1, err)
		}
		if !d.Allowed {
			t.Fatalf("valid request %d: denied, but strict-tpm denials must not consume loose-rpm quota", i+1)
		}
	}
}

func TestLocalLimiterRefundSkipsRolledWindow(t *testing.T) {
	limiter := NewLocalLimiter([]Rule{
		{
			Name:            "short-window",
			Match:           RuleMatch{User: "*"},
			RequestsPerUnit: 1,
			Unit:            20 * time.Millisecond,
		},
	})

	ctx := Context{UserID: "alice", Model: "gpt-4"}
	if d, _ := limiter.Check(ctx); !d.Allowed {
		t.Fatal("first request should be allowed")
	}

	// After the window rolls, a stale refund must not credit the new window.
	key := limiter.bucketKey(0, "short-window", "alice", "gpt-4", "rpm")
	v, ok := limiter.buckets.Load(key)
	if !ok {
		t.Fatal("bucket not found")
	}
	b := v.(*bucket)
	staleWindowEnd := b.windowEnd

	time.Sleep(30 * time.Millisecond)

	if d, _ := limiter.Check(ctx); !d.Allowed {
		t.Fatal("request in the new window should be allowed")
	}
	b.refund(1, staleWindowEnd)

	d, _ := limiter.Check(ctx)
	if d.Allowed {
		t.Error("stale refund credited the new window; request should have been denied")
	}
}

func TestLocalLimiterDuplicateAndEmptyRuleNames(t *testing.T) {
	cases := []struct {
		name   string
		names  [2]string
		limits [2]int
	}{
		{name: "duplicate name [100, 5]", names: [2]string{"budget", "budget"}, limits: [2]int{100, 5}},
		{name: "duplicate name [5, 100]", names: [2]string{"budget", "budget"}, limits: [2]int{5, 100}},
		{name: "empty name [100, 5]", names: [2]string{"", ""}, limits: [2]int{100, 5}},
		{name: "empty name [5, 100]", names: [2]string{"", ""}, limits: [2]int{5, 100}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			limiter := NewLocalLimiter([]Rule{
				{
					Name:            tc.names[0],
					Match:           RuleMatch{User: "*"},
					RequestsPerUnit: tc.limits[0],
					Unit:            time.Minute,
				},
				{
					Name:            tc.names[1],
					Match:           RuleMatch{User: "*"},
					RequestsPerUnit: tc.limits[1],
					Unit:            time.Minute,
				},
			})

			ctx := Context{UserID: "alice", Model: "gpt-4"}
			for i := 1; i <= 5; i++ {
				d, err := limiter.Check(ctx)
				if err != nil {
					t.Fatal(err)
				}
				if !d.Allowed {
					t.Fatalf("request %d should be allowed", i)
				}
				if d.Limit != 5 {
					t.Fatalf("request %d limit = %d, want 5", i, d.Limit)
				}
				if d.Remaining > d.Limit {
					t.Fatalf("request %d remaining (%d) > limit (%d)", i, d.Remaining, d.Limit)
				}
				wantRemaining := int64(5 - i)
				if d.Remaining != wantRemaining {
					t.Fatalf("request %d remaining = %d, want %d", i, d.Remaining, wantRemaining)
				}
			}

			d, err := limiter.Check(ctx)
			if err != nil {
				t.Fatal(err)
			}
			if d.Allowed {
				t.Fatal("6th request should be denied by 5 RPM rule")
			}
			if d.Limit != 5 || d.Remaining != 0 {
				t.Fatalf("6th request got limit=%d remaining=%d, want limit=5 remaining=0", d.Limit, d.Remaining)
			}
		})
	}
}

func TestLocalLimiterDuplicateRuleNamesTPMReport(t *testing.T) {
	limiter := NewLocalLimiter([]Rule{
		{
			Name:          "budget",
			Match:         RuleMatch{User: "*"},
			TokensPerUnit: 1000,
			Unit:          time.Minute,
		},
		{
			Name:          "budget",
			Match:         RuleMatch{User: "*"},
			TokensPerUnit: 100,
			Unit:          time.Minute,
		},
	})

	ctx := Context{UserID: "alice", Model: "gpt-4", TokenCount: 60}
	d, err := limiter.Check(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if !d.Allowed || d.Limit != 100 || d.Remaining != 40 {
		t.Fatalf("got allowed=%v limit=%d remaining=%d, want allowed=true limit=100 remaining=40", d.Allowed, d.Limit, d.Remaining)
	}

	if err = limiter.Report(ctx, TokenUsage{OutputTokens: 30}); err != nil {
		t.Fatal(err)
	}

	// Second rule has 100 - 60 - 30 = 10 remaining, so 20 tokens should be denied.
	d, err = limiter.Check(Context{UserID: "alice", Model: "gpt-4", TokenCount: 20})
	if err != nil {
		t.Fatal(err)
	}
	if d.Allowed {
		t.Fatal("expected request exceeding tighter TPM rule after Report to be denied")
	}
}
