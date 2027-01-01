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

// A request that calls several models reports each call under its model: a rule
// for one model counts the calls to it, and any other rule them all. Check
// charged the estimate to the model it admitted, which the first call settles
// there whichever model it was to.
func TestReportCountsACallForItsModel(t *testing.T) {
	for match, want := range map[string]int64{"": 100, "admitted": 30, "called": 70, "other": 0} {
		limiter := NewLocalLimiter([]Rule{{Match: RuleMatch{Model: match}, TokensPerUnit: 1000, Unit: time.Minute}})
		ctx := Context{UserID: "u", Model: "admitted", TokenCount: 25}
		if _, err := limiter.Check(ctx); err != nil {
			t.Fatal(err)
		}
		ctx.AdmittedAt = time.Now()
		_ = limiter.Report(ctx, TokenUsage{Model: "called", InputTokens: 60, OutputTokens: 10, TotalTokens: 70})
		ctx.TokenCount = 0
		_ = limiter.Report(ctx, TokenUsage{Model: "admitted", InputTokens: 20, OutputTokens: 10, TotalTokens: 30})
		model := match
		if model == "" {
			model = "admitted"
		}
		left, err := limiter.Check(Context{UserID: "u", Model: model})
		if err != nil {
			t.Fatal(err)
		}
		if used := 1000 - left.Remaining; used != want {
			t.Errorf("a rule for model %q was charged %d tokens, want %d", match, used, want)
		}
	}
}
