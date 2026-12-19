package runtimemetrics

// Demand is the request-shaped capacity need selection already knows. It is
// built from InputTokens and ExpectedOutputTokens; selectors must not invent
// extra heuristics here. Affinity is retained for analysis routing later; it
// does not currently change admission, because pool-wide cache ratios are not
// request affinity.
type Demand struct {
	TokensNeeded int
	Affinity     bool
}

// Verdict is the admission result for one model pool against one Demand.
// Unknown means evidence was missing, stale, or not applicable: selection must
// treat it as "no capacity opinion", never as idle or busy.
type Verdict int

const (
	Feasible Verdict = iota
	Unknown
	Infeasible
)

func (v Verdict) String() string {
	switch v {
	case Feasible:
		return "feasible"
	case Infeasible:
		return "infeasible"
	default:
		return "unknown"
	}
}

// Capacity gates only apply when the request is large enough that token
// pressure can matter. Short prompts stay on the workers-only path.
const shortRequestTokens = 512

// KVNearFull is the usage ratio at which a large request is refused. Below
// this, KV is not treated as a hard capacity conflict. 0.75 is decision-grade
// near-full: waiting until 0.9 often means the pool is already failing first.
const KVNearFull = 0.75

// QueueAbsoluteHot is used when peer queue observations are missing. A lone
// deep queue is still a capacity conflict; relativity is preferred when peers
// exist.
const QueueAbsoluteHot uint64 = 8

// Admit decides whether a model's validated pressure can accept Demand.
// Decision-grade rules only:
//   - headroom vs TokensNeeded, when headroom is present and the request is large;
//   - KV near-full, when KV is present and the request is large.
//
// Queue relativity needs peers and is applied by selection, not here.
// Cache ratios and Program forecasts never enter Admit.
func Admit(d Demand, p Pressure) (Verdict, string) {
	if d.TokensNeeded < 0 {
		d.TokensNeeded = 0
	}
	large := d.TokensNeeded >= shortRequestTokens
	sawCapacity := false

	if p.HeadroomTokens != nil {
		sawCapacity = true
		if large && uint64(d.TokensNeeded) > *p.HeadroomTokens {
			return Infeasible, "headroom"
		}
	}
	if p.KVUsage != nil {
		sawCapacity = true
		if large && *p.KVUsage >= KVNearFull {
			return Infeasible, "kv"
		}
	}
	if !sawCapacity {
		return Unknown, "no_capacity_evidence"
	}
	if !large {
		// Evidence exists but is not applicable to a short request.
		return Unknown, "short_request"
	}
	return Feasible, "ok"
}

// QueueHot reports whether this pool's queue is a decision-grade hotspot.
// Prefer peer-relative comparison when at least two observed queues exist.
// Callers must omit unobserved peers rather than invent idle zeros. When
// fewer than two observations remain, fall back to an absolute depth so a
// single overloaded pool is still refused.
func QueueHot(own *uint64, peerQueues []uint64) bool {
	if own == nil || *own == 0 {
		return false
	}
	if len(peerQueues) < 2 {
		return *own >= QueueAbsoluteHot
	}
	median := queueMedian(peerQueues)
	// Absolute quiet fleets are not hotspots; require both a non-trivial own
	// queue and a clear gap over the median.
	if median == 0 && *own < 4 {
		return false
	}
	return float64(*own) >= float64(median)*2 && *own >= median+2
}

func queueMedian(values []uint64) uint64 {
	if len(values) == 0 {
		return 0
	}
	sorted := append([]uint64(nil), values...)
	for i := 1; i < len(sorted); i++ {
		for j := i; j > 0 && sorted[j-1] > sorted[j]; j-- {
			sorted[j-1], sorted[j] = sorted[j], sorted[j-1]
		}
	}
	mid := len(sorted) / 2
	if len(sorted)%2 == 0 {
		return (sorted[mid-1] + sorted[mid]) / 2
	}
	return sorted[mid]
}
