package llmprotocol

import "math"

// ReconcileUsageTotals makes a provider's output and overall totals add up
// instead of failing the reply over them, as when a model counts its
// reasoning outside its output total. A total that its complete breakdown does
// not equal, or that its known parts exceed, becomes the sum of those parts,
// marked derived; the provider's parts are kept as reported. It returns one
// diagnostic per total it replaced. Input and cache accounting are left as
// they are (their evidence rules refuse what does not add up there), as are
// negative and overflowing counts, which ValidateUsage refuses.
func ReconcileUsageTotals(usage *Usage) Diagnostics {
	if usage == nil || usage.State != UsageAvailable {
		return nil
	}
	var out Diagnostics
	reconcile := func(field string, total *TokenCount, parts ...TokenCount) {
		matches, overflow := countEqualsSum(*total, parts...)
		if matches || overflow || negativeCount(append(parts, *total)...) {
			return
		}
		sum, ok := sumOfKnown(parts...)
		if !ok {
			return
		}
		*total = TokenCount{Value: &sum, Provenance: UsageDerived}
		out = append(out, Diagnostic{
			Field:  "usage." + field,
			Action: DiagnosticApproximated,
			Reason: "the provider's usage totals did not add up; the total is the sum of its parts",
		})
	}
	reconcile("output_total", &usage.OutputTotal, usage.OutputReasoning, usage.OutputOther)
	reconcile("total", &usage.Total, usage.InputTotal, usage.OutputTotal)
	return out
}

func negativeCount(counts ...TokenCount) bool {
	for _, count := range counts {
		if count.Value != nil && *count.Value < 0 {
			return true
		}
	}
	return false
}

// sumOfKnown adds the parts that carry a value; false when none does or the
// sum overflows.
func sumOfKnown(parts ...TokenCount) (int64, bool) {
	var sum int64
	known := false
	for _, part := range parts {
		if part.Value == nil {
			continue
		}
		if *part.Value > math.MaxInt64-sum {
			return 0, false
		}
		sum += *part.Value
		known = true
	}
	return sum, known
}
