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

// Avoid is a vendor the session keeps off until a time, after the vendor's
// upstream answered one of its requests with a server error.
type Avoid struct {
	Vendor string `json:"v"`
	Until  int64  `json:"until"`
	Status int    `json:"s,omitempty"`
}

// AvoidVendor keeps the session off vendor until until, after its upstream
// answered status at now. A vendor already avoided is avoided until the later
// of the two times. The memory keeps at most MaxAvoids, dropping the ones
// that end first, and forgets the ones that ended.
func (m *Memory) AvoidVendor(vendor string, status int, now, until time.Time) {
	if vendor == "" {
		return
	}
	var kept []Avoid
	found := false
	for _, avoid := range m.Avoids {
		if avoid.Until <= now.Unix() {
			continue
		}
		if avoid.Vendor == vendor {
			avoid.Until, avoid.Status, found = max(avoid.Until, until.Unix()), status, true
		}
		kept = append(kept, avoid)
	}
	if !found && until.After(now) {
		kept = append(kept, Avoid{Vendor: vendor, Until: until.Unix(), Status: status})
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
