package metrics

import (
	"testing"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
)

func TestRecordProviderCacheUsageKeepsMissingApartFromZero(t *testing.T) {
	model := t.Name()
	t.Cleanup(func() {
		ProviderCacheReadTokens.DeleteLabelValues(model)
		for _, state := range []string{"complete", "partial", "unavailable", "invalid", "bogus"} {
			ProviderCacheResponses.DeleteLabelValues(model, state)
		}
	})
	responses := func(state string) float64 {
		return testutil.ToFloat64(ProviderCacheResponses.WithLabelValues(model, state))
	}

	RecordProviderCacheUsage(model, "unavailable", nil)
	RecordProviderCacheUsage(model, "partial", nil)
	require.False(t, ProviderCacheReadTokens.DeleteLabelValues(model), "usage without a read count created a read series")

	zero, reads := 0, 12
	RecordProviderCacheUsage(model, "complete", &zero)
	require.True(t, ProviderCacheReadTokens.DeleteLabelValues(model), "an explicit zero read lost its series")
	RecordProviderCacheUsage(model, "complete", &reads)
	RecordProviderCacheUsage(model, "invalid", &reads)
	require.Equal(t, 12.0, testutil.ToFloat64(ProviderCacheReadTokens.WithLabelValues(model)))

	RecordProviderCacheUsage(model, "bogus", &reads)
	require.False(t, ProviderCacheResponses.DeleteLabelValues(model, "bogus"), "an unknown state created a series")
	require.Equal(t, 2.0, responses("complete"))
	require.Equal(t, 1.0, responses("partial"))
	require.Equal(t, 1.0, responses("unavailable"))
	require.Equal(t, 1.0, responses("invalid"))
}
