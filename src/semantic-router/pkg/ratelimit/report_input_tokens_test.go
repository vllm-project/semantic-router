package ratelimit

import (
	"testing"
	"time"
)

// A tokens_per_unit budget holds the tokens the provider billed. Check charges
// the Router's estimate of the input; Report settles it against the provider's
// prompt tokens, in both directions, and adds the output.
func TestReportSettlesTheInputEstimateWithTheProviderPromptTokens(t *testing.T) {
	for _, tc := range []struct {
		name                    string
		estimate, billedIn, out int
		wantAdmitted            int
	}{
		{name: "estimate far below the bill", estimate: 10, billedIn: 90, out: 5, wantAdmitted: 1},
		{name: "estimate matches the bill", estimate: 90, billedIn: 90, out: 5, wantAdmitted: 1},
		{name: "estimate above the bill is refunded", estimate: 60, billedIn: 20, out: 5, wantAdmitted: 2},
		{name: "no prompt count leaves the estimate charged", estimate: 10, billedIn: 0, out: 5, wantAdmitted: 7},
	} {
		t.Run(tc.name, func(t *testing.T) {
			limiter := NewLocalLimiter([]Rule{{Name: "tpm", TokensPerUnit: 100, Unit: time.Minute}})
			ctx := Context{UserID: "u", Model: "m", TokenCount: tc.estimate}
			admitted, billed := 0, 0
			for i := 0; i < 20; i++ {
				decision, err := limiter.Check(ctx)
				if err != nil {
					t.Fatal(err)
				}
				if !decision.Allowed {
					break
				}
				admitted++
				ctx.AdmittedAt = time.Now()
				billed += tc.billedIn + tc.out
				if err := limiter.Report(ctx, TokenUsage{InputTokens: tc.billedIn, OutputTokens: tc.out, TotalTokens: tc.billedIn + tc.out}); err != nil {
					t.Fatal(err)
				}
			}
			if admitted != tc.wantAdmitted {
				t.Fatalf("admitted %d requests (%d billed tokens) under a 100-token budget, want %d", admitted, billed, tc.wantAdmitted)
			}
		})
	}
}

// A refund for an overestimate never takes the bucket below empty.
func TestReportRefundNeverCreditsMoreThanWasCharged(t *testing.T) {
	limiter := NewLocalLimiter([]Rule{{Name: "tpm", TokensPerUnit: 100, Unit: time.Minute}})
	ctx := Context{UserID: "u", Model: "m", TokenCount: 50}
	if decision, _ := limiter.Check(ctx); !decision.Allowed {
		t.Fatal("first request denied")
	}
	ctx.AdmittedAt = time.Now()
	if err := limiter.Report(ctx, TokenUsage{InputTokens: 1, OutputTokens: 0, TotalTokens: 1}); err != nil {
		t.Fatal(err)
	}
	other := Context{UserID: "u", Model: "m", TokenCount: 99}
	if decision, _ := limiter.Check(other); !decision.Allowed {
		t.Fatal("a refunded bucket should admit what the provider did not bill")
	}
	if decision, _ := limiter.Check(Context{UserID: "u", Model: "m", TokenCount: 1}); decision.Allowed {
		t.Fatal("the budget was credited past its limit")
	}
}

// A request that settles after its window ended must not credit the next
// window with the reservation it made in the old one.
func TestReportRefundStaysInTheWindowThatChargedIt(t *testing.T) {
	limiter := NewLocalLimiter([]Rule{{Name: "tpm", TokensPerUnit: 100, Unit: 100 * time.Millisecond}})
	first := Context{UserID: "u", Model: "m", TokenCount: 60}
	if decision, _ := limiter.Check(first); !decision.Allowed {
		t.Fatal("first request denied")
	}
	first.AdmittedAt = time.Now()
	time.Sleep(150 * time.Millisecond)
	second := Context{UserID: "u", Model: "m", TokenCount: 90}
	if decision, _ := limiter.Check(second); !decision.Allowed {
		t.Fatal("second request denied in the new window")
	}
	if err := limiter.Report(first, TokenUsage{InputTokens: 10}); err != nil {
		t.Fatal(err)
	}
	if decision, _ := limiter.Check(Context{UserID: "u", Model: "m", TokenCount: 11}); decision.Allowed {
		t.Fatal("a refund from the old window was credited to the new one")
	}
}
