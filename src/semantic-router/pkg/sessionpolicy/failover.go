package sessionpolicy

import (
	"slices"
	"time"
)

// HowFailover is Current.How when a fallback after a vendor's server error
// served the session's last answer.
const HowFailover = "failover"

// MaxAvoids bounds the vendors a session keeps off at once.
const MaxAvoids = 4

// A vendor's cool-down escalates: a single server error keeps the session off
// it for at most ShortCooldown, and a second one within FailureWindow of the
// first for the full configured cool-down, so a one-off blip keeps a session
// on its fallback for about a minute.
const (
	ShortCooldown = time.Minute
	FailureWindow = 10 * time.Minute
)

// Cooldown is how long a session keeps off a vendor after its server error:
// the configured cool-down when the vendor already failed the session within
// FailureWindow, otherwise at most ShortCooldown.
func Cooldown(configured time.Duration, failedBefore bool) time.Duration {
	if failedBefore {
		return configured
	}
	return min(configured, ShortCooldown)
}

// Avoid is a vendor the session keeps off until a time, after the vendor's
// upstream answered one of its requests with a server error at At.
type Avoid struct {
	Vendor string `json:"v"`
	Until  int64  `json:"until"`
	Status int    `json:"s,omitempty"`
	At     int64  `json:"at,omitempty"`
}

// AvoidVendor keeps the session off vendor until until, after its upstream
// answered status at now. A vendor already avoided is avoided until the later
// of the two times, and until now only remembers the error. The memory keeps at
// most MaxAvoids, dropping the ones that end first, and keeps a vendor whose
// cool-down ended until FailureWindow after its last error, so a second error
// within it can be told apart.
func (m *Memory) AvoidVendor(vendor string, status int, now, until time.Time) {
	if vendor == "" {
		return
	}
	var kept []Avoid
	found := false
	for _, avoid := range m.Avoids {
		if avoid.Until <= now.Unix() && avoid.At+int64(FailureWindow/time.Second) <= now.Unix() {
			continue
		}
		if avoid.Vendor == vendor {
			avoid.Until, avoid.Status, avoid.At, found = max(avoid.Until, until.Unix()), status, now.Unix(), true
		}
		kept = append(kept, avoid)
	}
	if !found && !until.Before(now) {
		kept = append(kept, Avoid{Vendor: vendor, Until: until.Unix(), Status: status, At: now.Unix()})
	}
	slices.SortStableFunc(kept, func(a, b Avoid) int { return int(b.Until - a.Until) })
	if len(kept) > MaxAvoids {
		kept = kept[:MaxAvoids]
	}
	m.Avoids = kept
}

// Avoiding reports whether the session keeps off vendor at now.
func (m *Memory) Avoiding(vendor string, now time.Time) bool {
	for _, avoid := range m.Avoids {
		if avoid.Vendor == vendor && avoid.Until > now.Unix() {
			return true
		}
	}
	return false
}

// FailedWithin reports whether vendor's upstream answered the session with a
// server error within FailureWindow before now.
func (m *Memory) FailedWithin(vendor string, now time.Time) bool {
	for _, avoid := range m.Avoids {
		if avoid.Vendor == vendor && avoid.At > 0 && now.Unix()-avoid.At < int64(FailureWindow/time.Second) {
			return true
		}
	}
	return false
}
