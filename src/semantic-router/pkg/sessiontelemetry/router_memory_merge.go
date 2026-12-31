package sessiontelemetry

import (
	"errors"
	"sort"
	"time"
)

// RouterSessionStateMerger is implemented by stores that can fold a locally
// observed snapshot into the shared one without clobbering a concurrent writer.
// The merge must be atomic with respect to other writers: a read-modify-write
// without compare-and-swap does not satisfy this. Stores that do not implement
// it keep the whole-snapshot Save contract.
type RouterSessionStateMerger interface {
	Merge(local RouterSessionSnapshot, ttl time.Duration) error
}

// mergeStoredSnapshot folds a stored payload, read through the store codec,
// into the local snapshot. An unreadable payload is an error rather than an
// empty base, because writing over it would discard the facts this merge exists
// to keep.
func mergeStoredSnapshot(stored []byte, local RouterSessionSnapshot) (RouterSessionSnapshot, error) {
	remote, found, err := decodeRedisRouterSessionSnapshot(stored, local.SessionID)
	if err != nil {
		return RouterSessionSnapshot{}, err
	}
	if !found {
		// The codec also rejects payloads owned by a different session. A
		// merge cannot safely overwrite facts it cannot read or attribute.
		return RouterSessionSnapshot{}, errors.New("stored session snapshot is not readable for this session")
	}
	return mergeRouterSessionSnapshots(remote, local), nil
}

// mergeRouterSessionSnapshots folds a remote snapshot into the locally observed
// one. Every rule is monotonic: a merge may add facts but never drop or
// regress one, so retries and out-of-order persistence are safe.
func mergeRouterSessionSnapshots(remote, local RouterSessionSnapshot) RouterSessionSnapshot {
	if local.SessionID == "" {
		return remote
	}
	if remote.SessionID != local.SessionID {
		return local
	}
	// A remote snapshot the local replica has already moved well past is idle
	// history, not a concurrent writer: reusing it would resurrect a session
	// that has since expired.
	if local.LastSeen.After(remote.LastSeen) && local.LastSeen.Sub(remote.LastSeen) > routerMemoryTTL {
		return local
	}

	return mergeRouterSessionFacts(remote, local, newerRouterSessionSnapshot(remote, local), time.Now())
}

// Fold the counters and evidence into the chosen session without changing
// which dispatch owns the model, candidate, user and policy.
func mergeRouterSessionFacts(remote, local, merged RouterSessionSnapshot, now time.Time) RouterSessionSnapshot {
	size, windowTTL := mergedWindowPolicy(remote, local)

	merged.RecentOutcomes = mergeTurnOutcomeWindows(remote.RecentOutcomes, local.RecentOutcomes, size, windowTTL, now)
	merged.SwitchTimestamps = mergeSwitchTimestamps(remote.SwitchTimestamps, local.SwitchTimestamps, windowTTL, now)
	merged.LastSwitchAt = laterTime(remote.LastSwitchAt, local.LastSwitchAt)
	merged.LastCacheReceipt = local.LastCacheReceipt
	if laterCacheReceipt(remote, local) {
		merged.LastCacheReceipt = remote.LastCacheReceipt
	}

	// Counters are per-replica accumulations of a shared baseline. Taking the
	// maximum keeps whatever each replica observed without double counting a
	// replayed save; it cannot sum concurrent per-replica deltas.
	merged.TurnCount = max(remote.TurnCount, local.TurnCount)
	merged.SwitchCount = max(remote.SwitchCount, local.SwitchCount)
	merged.UserTurnCount = max(remote.UserTurnCount, local.UserTurnCount)
	merged.LastReleaseUserTurn = max(remote.LastReleaseUserTurn, local.LastReleaseUserTurn)
	merged.ModelTurns = mergeModelTurns(remote.ModelTurns, local.ModelTurns)
	merged.CumulativePromptTokens = max(remote.CumulativePromptTokens, local.CumulativePromptTokens)
	merged.CumulativeCachedTokens = max(remote.CumulativeCachedTokens, local.CumulativeCachedTokens)
	merged.CumulativeCacheWriteTokens = max(remote.CumulativeCacheWriteTokens, local.CumulativeCacheWriteTokens)
	merged.CumulativeEstimatedCachedTokens = max(remote.CumulativeEstimatedCachedTokens, local.CumulativeEstimatedCachedTokens)
	merged.CumulativeCompletionTokens = max(remote.CumulativeCompletionTokens, local.CumulativeCompletionTokens)
	merged.CumulativeCost = max(remote.CumulativeCost, local.CumulativeCost)
	merged.CumulativeEstimatedCacheSavings = max(remote.CumulativeEstimatedCacheSavings, local.CumulativeEstimatedCacheSavings)

	// The widest configured policy wins so neither writer's window is narrowed.
	merged.OutcomeWindowSize = max(remote.OutcomeWindowSize, local.OutcomeWindowSize)
	merged.OutcomeWindowTTLSeconds = max(remote.OutcomeWindowTTLSeconds, local.OutcomeWindowTTLSeconds)
	// IdleFor is recomputed by the loader for the reader's clock.
	merged.IdleFor = 0
	return merged
}

// laterCacheReceipt reports whether remote's cache receipt is later than local's.
func laterCacheReceipt(remote, local RouterSessionSnapshot) bool {
	return remote.LastCacheReceipt != nil &&
		(local.LastCacheReceipt == nil || remote.LastCacheReceipt.At.After(local.LastCacheReceipt.At))
}

// newerRouterSessionSnapshot returns the view with the later LastSeen; the
// local snapshot wins ties because it is the one this replica just observed.
func newerRouterSessionSnapshot(remote, local RouterSessionSnapshot) RouterSessionSnapshot {
	if remote.LastSeen.After(local.LastSeen) {
		return remote
	}
	return local
}

// mergedWindowPolicy picks the widest window the two writers configured, so a
// merge never trims evidence a reader on either replica would still consider.
func mergedWindowPolicy(remote, local RouterSessionSnapshot) (int, time.Duration) {
	size := max(remote.OutcomeWindowSize, local.OutcomeWindowSize)
	ttlSeconds := max(remote.OutcomeWindowTTLSeconds, local.OutcomeWindowTTLSeconds)
	if ttlSeconds <= 0 {
		return normalizeWindowPolicy(size, 0)
	}
	return normalizeWindowPolicy(size, time.Duration(ttlSeconds)*time.Second)
}

// These are overlapping snapshots, not streams of new events. For outcomes
// without request IDs, only exact copies can be matched across snapshots.
// Keep the larger multiplicity so replay is stable and repeated observations
// within one window survive. Identified turns still merge by request and model.
func mergeTurnOutcomeWindows(remote, local []TurnOutcome, size int, ttl time.Duration, now time.Time) []TurnOutcome {
	remote = pruneTurnOutcomes(remote, ttl, now)
	local = pruneTurnOutcomes(local, ttl, now)
	if len(remote) == 0 {
		return trimTurnOutcomes(local, size)
	}
	if len(local) == 0 {
		return trimTurnOutcomes(remote, size)
	}

	// Match before trimming. Keep overlaps in local order so an older copy
	// replayed at the same millisecond cannot displace a retained observation.
	matched := make([]bool, len(remote))
	merged := make([]TurnOutcome, len(remote), len(remote)+len(local))
	for _, observation := range local {
		// Equal-time local copies form the suffix of a previous merge.
		for i := len(remote) - 1; i >= 0; i-- {
			prior := remote[i]
			if matched[i] {
				continue
			}
			if sameTurn(prior, observation) {
				observation = mergeTurnOutcome(prior, observation)
			} else if prior != observation {
				continue
			}
			matched[i] = true
			break
		}
		merged = append(merged, observation)
	}
	// Place unmatched shared observations first for equal timestamps.
	start := len(remote)
	for i := len(remote) - 1; i >= 0; i-- {
		if !matched[i] {
			start--
			merged[start] = remote[i]
		}
	}
	merged = merged[start:]
	sort.SliceStable(merged, func(i, j int) bool { return merged[i].Timestamp < merged[j].Timestamp })
	return trimTurnOutcomes(merged, size)
}

// mergeSwitchTimestamps unions and de-duplicates the model-change series so a
// replayed save cannot inflate the oscillation guard.
func mergeSwitchTimestamps(remote, local []int64, ttl time.Duration, now time.Time) []int64 {
	if len(remote) == 0 && len(local) == 0 {
		return nil
	}
	seen := make(map[int64]struct{}, len(remote)+len(local))
	merged := make([]int64, 0, len(remote)+len(local))
	for _, series := range [][]int64{remote, local} {
		for _, ts := range series {
			if _, duplicate := seen[ts]; duplicate {
				continue
			}
			seen[ts] = struct{}{}
			merged = append(merged, ts)
		}
	}
	sort.Slice(merged, func(i, j int) bool { return merged[i] < merged[j] })
	return pruneSwitchTimestamps(merged, ttl, now)
}

func mergeModelTurns(remote, local map[string]int) map[string]int {
	if len(remote) == 0 && len(local) == 0 {
		return nil
	}
	merged := make(map[string]int, len(remote)+len(local))
	for _, turns := range []map[string]int{remote, local} {
		for model, count := range turns {
			if count > merged[model] {
				merged[model] = count
			}
		}
	}
	return merged
}

func laterTime(a, b time.Time) time.Time {
	if a.After(b) {
		return a
	}
	return b
}
