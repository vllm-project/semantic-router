package metrics

import (
	"testing"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
)

func TestProviderCacheWriteFreeAndUnpriced(t *testing.T) {
	model := t.Name()
	t.Cleanup(func() {
		ProviderCacheWriteTokens.DeleteLabelValues(model, "5m")
		ProviderCacheWriteCost.DeleteLabelValues(model, "5m", "EUR")
	})
	RecordProviderCacheWrite(model, "5m", 10, "EUR", nil)
	require.False(t, ProviderCacheWriteCost.DeleteLabelValues(model, "5m", "EUR"), "an unpriced write created a series")
	free := 0.0
	RecordProviderCacheWrite(model, "5m", 20, "EUR", &free)
	require.True(t, ProviderCacheWriteCost.DeleteLabelValues(model, "5m", "EUR"), "a free write lost its zero price")
	require.Equal(t, 30.0, testutil.ToFloat64(ProviderCacheWriteTokens.WithLabelValues(model, "5m")))
}
