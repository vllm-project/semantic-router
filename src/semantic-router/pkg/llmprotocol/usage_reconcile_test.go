package llmprotocol

import (
	"math"
	"testing"
)

func reported(v int64) TokenCount { return TokenCount{Value: Int64(v), Provenance: UsageAuthoritative} }

// A provider whose usage does not add up (a Gemini model counting its thoughts
// outside its output total, say) gets a reply with derived totals and a
// diagnostic, not an error; usage that adds up is untouched; negative and
// overflowing counts are still refused.
func TestReconcileUsageTotalsNeverFailsAReplyOverItsTotals(t *testing.T) {
	usage := Usage{
		State:         UsageAvailable,
		InputUncached: reported(900), InputCacheRead: reported(100), InputCacheWrite: reported(0), InputTotal: reported(1000),
		OutputReasoning: reported(600), OutputOther: reported(400), OutputTotal: reported(400), Total: reported(1400),
	}
	if err := ValidateUsage(usage); err != nil {
		t.Fatalf("output and overall totals that do not add up never fail the reply: %v", err)
	}
	diagnostics := ReconcileUsageTotals(&usage)
	if err := ValidateUsage(usage); err != nil {
		t.Fatalf("reconciled usage validates: %v", err)
	}
	if *usage.OutputTotal.Value != 1000 || usage.OutputTotal.Provenance != UsageDerived ||
		*usage.Total.Value != 2000 || usage.Total.Provenance != UsageDerived {
		t.Fatalf("the totals are the sums of their parts, derived: output %v, total %v", *usage.OutputTotal.Value, *usage.Total.Value)
	}
	if *usage.OutputReasoning.Value != 600 || *usage.InputTotal.Value != 1000 || usage.InputTotal.Provenance != UsageAuthoritative {
		t.Fatal("the provider's parts and a total that adds up stay as reported")
	}
	if len(diagnostics) != 2 || diagnostics[0].Field != "usage.output_total" || diagnostics[1].Field != "usage.total" ||
		diagnostics[0].Action != DiagnosticApproximated {
		t.Fatalf("one diagnostic per replaced total: %+v", diagnostics)
	}

	// Reasoning above an output total whose breakdown is incomplete raises it to that count.
	partial := Usage{State: UsageAvailable, InputTotal: reported(10), OutputReasoning: reported(50), OutputTotal: reported(5), Total: reported(15)}
	if d := ReconcileUsageTotals(&partial); len(d) != 2 || *partial.OutputTotal.Value != 50 || *partial.Total.Value != 60 || ValidateUsage(partial) != nil {
		t.Fatalf("partial breakdown: %+v %v", d, ValidateUsage(partial))
	}

	// Input that does not add up is the cache accounting's to refuse.
	input := Usage{State: UsageAvailable, InputCacheRead: reported(11), InputTotal: reported(10), OutputTotal: reported(5), Total: reported(15)}
	if d := ReconcileUsageTotals(&input); d != nil || ValidateUsage(input) == nil {
		t.Fatalf("an input total below its cache read stays refused: %+v", d)
	}

	fine := Usage{State: UsageAvailable, InputTotal: reported(10), OutputTotal: reported(5), Total: reported(15)}
	if d := ReconcileUsageTotals(&fine); d != nil || *fine.Total.Value != 15 || fine.Total.Provenance != UsageAuthoritative {
		t.Fatalf("usage that adds up is untouched: %+v", d)
	}

	negative := Usage{State: UsageAvailable, OutputReasoning: reported(-1), OutputTotal: reported(5), Total: reported(5)}
	ReconcileUsageTotals(&negative)
	if err := ValidateUsage(negative); err == nil {
		t.Fatal("a negative count is still refused")
	}
	huge := Usage{State: UsageAvailable, OutputReasoning: reported(math.MaxInt64), OutputOther: reported(1), OutputTotal: reported(5)}
	ReconcileUsageTotals(&huge)
	if err := ValidateUsage(huge); err == nil {
		t.Fatal("an overflowing breakdown is still refused")
	}
	if d := ReconcileUsageTotals(&Usage{State: UsageUnavailable}); d != nil {
		t.Fatal("unavailable usage has nothing to reconcile")
	}
}
