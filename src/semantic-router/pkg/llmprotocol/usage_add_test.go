package llmprotocol

import (
	"math"
	"testing"
)

func TestAddUsageSumsEveryCountOfTwoCalls(t *testing.T) {
	authoritative := func(value int64) TokenCount { return TokenCount{Value: Int64(value), Provenance: UsageAuthoritative} }
	first := Usage{
		State: UsageAvailable, InputUncached: authoritative(15), InputCacheRead: authoritative(5),
		InputTotal: authoritative(20), OutputReasoning: authoritative(2), OutputOther: authoritative(3),
		OutputTotal: authoritative(5), Total: authoritative(25),
	}
	second := Usage{
		State: UsageAvailable, InputUncached: authoritative(1), InputCacheRead: authoritative(20),
		InputTotal: authoritative(21), OutputReasoning: TokenCount{Value: Int64(0), Provenance: UsageDerived},
		OutputOther: authoritative(7), OutputTotal: authoritative(7), Total: authoritative(28),
	}
	sum, err := AddUsage(first, second)
	if err != nil {
		t.Fatal(err)
	}
	for name, test := range map[string]struct {
		count      TokenCount
		want       int64
		provenance UsageProvenance
	}{
		"input uncached":   {sum.InputUncached, 16, UsageAuthoritative},
		"input cache read": {sum.InputCacheRead, 25, UsageAuthoritative},
		"input total":      {sum.InputTotal, 41, UsageAuthoritative},
		"output reasoning": {sum.OutputReasoning, 2, UsageDerived},
		"output other":     {sum.OutputOther, 10, UsageAuthoritative},
		"output total":     {sum.OutputTotal, 12, UsageAuthoritative},
		"total":            {sum.Total, 53, UsageAuthoritative},
	} {
		if test.count.Value == nil || *test.count.Value != test.want || test.count.Provenance != test.provenance {
			t.Errorf("%s = %+v, want %d %s", name, test.count, test.want, test.provenance)
		}
	}
	if sum.State != UsageAvailable || sum.InputCacheWrite.Value != nil || sum.InputCacheWrite.Provenance != UsageUnknown {
		t.Fatalf("a count neither call reported must stay unknown: %+v", sum)
	}
}

func TestAddUsageIsUnknownWhenEitherCallsUsageIs(t *testing.T) {
	known := Usage{State: UsageAvailable, InputTotal: TokenCount{Value: Int64(1), Provenance: UsageAuthoritative}}
	for name, pair := range map[string][2]Usage{
		"first unknown":  {{State: UsageUnavailable}, known},
		"second unknown": {known, {State: UsageUnavailable}},
	} {
		sum, err := AddUsage(pair[0], pair[1])
		if err != nil || sum.State != UsageUnavailable {
			t.Errorf("%s: AddUsage = %+v, %v", name, sum, err)
		}
	}
	huge := Usage{State: UsageAvailable, Total: TokenCount{Value: Int64(math.MaxInt64), Provenance: UsageAuthoritative}}
	if _, err := AddUsage(huge, huge); err == nil {
		t.Fatal("an overflowing sum must fail")
	}
}

func TestAddUsageSumsTheChargesOfTwoCalls(t *testing.T) {
	charged := func(amount float64) Usage {
		return Usage{State: UsageAvailable, BilledCost: Float64(amount)}
	}
	sum, err := AddUsage(charged(0.125), charged(0.25))
	if err != nil {
		t.Fatal(err)
	}
	if sum.BilledCost == nil || *sum.BilledCost != 0.375 {
		t.Fatalf("BilledCost = %v, want 0.375", sum.BilledCost)
	}

	// Two free calls are a known charge of 0, not a missing one.
	free, err := AddUsage(charged(0), charged(0))
	if err != nil {
		t.Fatal(err)
	}
	if free.BilledCost == nil || *free.BilledCost != 0 {
		t.Fatalf("BilledCost of two free calls = %v, want 0", free.BilledCost)
	}

	for name, pair := range map[string][2]Usage{
		"first uncharged":  {{State: UsageAvailable}, charged(0.25)},
		"second uncharged": {charged(0.125), {State: UsageAvailable}},
		"overflowing":      {charged(math.MaxFloat64), charged(math.MaxFloat64)},
	} {
		sum, err := AddUsage(pair[0], pair[1])
		if err != nil || sum.BilledCost != nil {
			t.Errorf("%s: BilledCost = %v, %v; want none", name, sum.BilledCost, err)
		}
	}
}

func TestAudioUsageDetailAggregation(t *testing.T) {
	known := func(value int64) TokenCount {
		return TokenCount{Value: Int64(value), Provenance: UsageAuthoritative}
	}
	call := func(audio TokenCount) Usage {
		return Usage{
			State: UsageAvailable, OutputTotal: known(8),
			OutputReasoning: known(2), OutputOther: known(6), OutputAudio: audio,
		}
	}
	for _, test := range []struct {
		name          string
		first, second TokenCount
		want          *int64
	}{
		{"reported", known(4), known(3), Int64(7)},
		{"zero_then_positive", known(0), known(3), Int64(3)},
		{"two_explicit_zeroes", known(0), known(0), Int64(0)},
		{"positive_then_unknown", known(4), TokenCount{}, nil},
		{"unknown_then_zero", TokenCount{}, known(0), nil},
	} {
		t.Run(test.name, func(t *testing.T) {
			sum, err := AddUsage(call(test.first), call(test.second))
			if err != nil {
				t.Fatal(err)
			}
			if test.want == nil {
				if sum.OutputAudio.Value != nil || sum.OutputAudio.Provenance != UsageUnknown {
					t.Fatalf("partial sum must stay unknown: %+v", sum.OutputAudio)
				}
			} else if sum.OutputAudio.Value == nil || *sum.OutputAudio.Value != *test.want ||
				sum.OutputAudio.Provenance != UsageAuthoritative {
				t.Fatalf("summed audio detail = %+v, want %d", sum.OutputAudio, *test.want)
			}
			if *sum.OutputTotal.Value != 16 || *sum.OutputOther.Value != 12 {
				t.Fatalf("audio must not inflate totals: %+v", sum)
			}
			if err := ValidateUsage(sum); err != nil {
				t.Fatal(err)
			}
		})
	}
}
