package sessionpolicy

import (
	"fmt"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// A session keeps off a vendor until its cool-down ends. Another server error
// extends it, an ended one is forgotten, and at most MaxAvoids are kept.
func TestASessionKeepsOffAVendorForItsCooldown(t *testing.T) {
	var m Memory
	now := sessionStart
	m.AvoidVendor("gateway-anthropic", 500, now, now.Add(10*time.Minute))
	require.True(t, m.Avoiding("gateway-anthropic", now.Add(9*time.Minute)))
	require.False(t, m.Avoiding("gateway-anthropic", now.Add(10*time.Minute)), "the cool-down ends")
	require.False(t, m.Avoiding("gateway", now))

	m.AvoidVendor("gateway-anthropic", 502, now.Add(5*time.Minute), now.Add(15*time.Minute))
	require.Len(t, m.Avoids, 1, "a vendor is kept off once")
	require.True(t, m.Avoiding("gateway-anthropic", now.Add(14*time.Minute)))
	require.Equal(t, 502, m.Avoids[0].Status)

	for index := range MaxAvoids + 1 {
		m.AvoidVendor(fmt.Sprintf("vendor-%d", index), 503, now, now.Add(time.Duration(index+1)*time.Minute))
	}
	require.Len(t, m.Avoids, MaxAvoids)
	require.False(t, m.Avoiding("vendor-0", now), "the cool-down that ends first goes first")

	m.AvoidVendor("gateway", 500, now.Add(20*time.Minute), now.Add(30*time.Minute))
	require.Len(t, m.Avoids, 1, "the ended cool-downs are forgotten")
}

// An answer a fallback served marks the session's current model as reached by
// failover; the next answer the routed model serves clears it.
func TestAFailoverServedAnswerIsRecordedAsFailover(t *testing.T) {
	s := newSession()
	s.instruct("Plan a TTL cache module.", ContinuityNew, "neutral")
	s.memory.Served(Usage{At: sessionStart, Model: "gemini", PromptTokens: 100, FailedOver: true})
	require.Equal(t, HowFailover, s.memory.Current.How)
	require.Equal(t, "gemini", s.memory.Current.Model)
	s.memory.Served(Usage{At: sessionStart, Model: "gemini", PromptTokens: 100})
	require.Empty(t, s.memory.Current.How)
}
