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

// A vendor's first server error keeps the session off it for at most a
// minute; one within ten minutes of the last gets the configured cool-down.
// The memory keeps the vendor past its cool-down until then, and forgets it
// after, so an error ten minutes on is a first one again.
func TestAVendorsCooldownEscalatesOnASecondError(t *testing.T) {
	var m Memory
	now := sessionStart
	require.False(t, m.FailedWithin("gateway-anthropic", now))
	require.Equal(t, ShortCooldown, Cooldown(10*time.Minute, false))
	require.Equal(t, 30*time.Second, Cooldown(30*time.Second, false), "a configured cool-down shorter than a minute stands")
	m.AvoidVendor("gateway-anthropic", 500, now, now.Add(Cooldown(10*time.Minute, false)))

	later := now.Add(2 * time.Minute)
	require.False(t, m.Avoiding("gateway-anthropic", later), "the short cool-down ended")
	require.True(t, m.FailedWithin("gateway-anthropic", later), "the error is remembered for the window")
	m.AvoidVendor("gateway-anthropic", 500, later, later.Add(Cooldown(10*time.Minute, true)))
	require.True(t, m.Avoiding("gateway-anthropic", later.Add(9*time.Minute)), "a second error within the window keeps the session off for the full cool-down")

	m.AvoidVendor("gateway", 503, later.Add(25*time.Minute), later.Add(26*time.Minute))
	require.False(t, m.FailedWithin("gateway-anthropic", later.Add(25*time.Minute)))
	require.Len(t, m.Avoids, 1, "a vendor whose cool-down and window ended is forgotten")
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
