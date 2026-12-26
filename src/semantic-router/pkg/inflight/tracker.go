/*
Copyright 2025 vLLM Semantic Router.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

// Package inflight tracks the number of concurrent in-flight chat completion
// requests per model. It is the data source for load-aware selection (e.g.
// the multi_factor selector). The tracker is self-healing: each Begin call
// records a start timestamp, and any entries older than DefaultMaxAge are
// considered abandoned and dropped from the count. This means a missed End
// (panic, lost stream, etc.) self-corrects after at most DefaultMaxAge,
// rather than leaking forever as a naive counter would.
//
// The package mirrors the pkg/latency global-state pattern intentionally so
// selectors can call simple package-level read functions without threading a
// tracker handle through SelectionContext.
package inflight

import (
	"strings"
	"sync"
	"time"
)

// DefaultMaxAge bounds how long an inflight entry is trusted before being
// treated as abandoned. Chosen to comfortably exceed the longest reasonable
// LLM streaming completion while still recovering from missed End calls in
// minutes, not days. Configurable via SetMaxAge.
const DefaultMaxAge = 10 * time.Minute

type entry struct {
	id    uint64
	start time.Time
}

type modelState struct {
	entries map[uint64]entry
}

// sync.Mutex, not sync.RWMutex: every exported method (SetMaxAge, Begin,
// Move, End, Get, Snapshot, Reset) takes the write lock, and Get/Snapshot mutate
// map state via evictAndCount, so no production read path exists. An RWMutex
// would pay reader-count maintenance on every Begin and End — the two hottest
// calls on the request path, since load-aware selection consults Get per
// candidate — for a read lock no code path can ever take. See also the
// pkg/latency precedent (TPOTCache/TTFTCache on the same shape).
var (
	mu          sync.Mutex
	states      = map[string]*modelState{}
	maxAge      = DefaultMaxAge
	nextTokenID uint64 // Never reset; stale tokens must not match later requests.
)

// SetMaxAge overrides DefaultMaxAge for the global tracker. Non-positive
// values are ignored. Exposed primarily for tests; production callers should
// rely on the default.
func SetMaxAge(d time.Duration) {
	if d <= 0 {
		return
	}
	mu.Lock()
	defer mu.Unlock()
	maxAge = d
}

// Begin records the start of an in-flight request for model and returns a
// token that must be passed to End to clear the entry. An empty model name
// is ignored and the returned token will be a no-op when passed to End. Begin
// panics if the process-wide token space is exhausted.
func Begin(model string) uint64 {
	model = strings.TrimSpace(model)
	if model == "" {
		return 0
	}
	mu.Lock()
	defer mu.Unlock()
	return beginLocked(model, time.Now())
}

func beginLocked(model string, start time.Time) uint64 {
	if nextTokenID == ^uint64(0) {
		panic("inflight: request token space exhausted")
	}
	st, ok := states[model]
	if !ok {
		st = &modelState{entries: map[uint64]entry{}}
		states[model] = st
	}
	// Keep token IDs process-wide so deleting an empty or expired model state
	// cannot make a late or duplicate End match a newer request.
	nextTokenID++
	id := nextTokenID
	st.entries[id] = entry{id: id, start: start}
	return id
}

// Move atomically transfers a request to another model without resetting its
// age. Changing models gives the caller a fresh token so a late End cannot
// clear a later visit to the same model. An empty destination ends the
// request. A released or evicted token stays gone.
func Move(from, to string, token uint64) uint64 {
	from, to = strings.TrimSpace(from), strings.TrimSpace(to)
	mu.Lock()
	defer mu.Unlock()
	st := states[from]
	if st == nil {
		return 0
	}
	e, ok := st.entries[token]
	if !ok {
		return 0
	}
	if from == to {
		return token
	}
	var next uint64
	if to != "" {
		next = beginLocked(to, e.start)
	}
	endLocked(from, token)
	return next
}

// End clears the in-flight entry identified by (model, token). Calling End
// with token == 0 or with a token that no longer exists (already evicted
// by age or already ended) is a no-op.
func End(model string, token uint64) {
	model = strings.TrimSpace(model)
	if model == "" || token == 0 {
		return
	}
	mu.Lock()
	defer mu.Unlock()
	endLocked(model, token)
}

func endLocked(model string, token uint64) {
	st, ok := states[model]
	if !ok {
		return
	}
	delete(st.entries, token)
	if len(st.entries) == 0 {
		delete(states, model)
	}
}

// Get returns the current in-flight count for model, after evicting any
// entries older than the configured max age.
func Get(model string) int {
	model = strings.TrimSpace(model)
	if model == "" {
		return 0
	}
	mu.Lock()
	defer mu.Unlock()
	return evictAndCount(model, time.Now())
}

// Snapshot returns a copy of in-flight counts across all known models,
// post-eviction. Useful for the Prometheus gauge mirror.
func Snapshot() map[string]int {
	mu.Lock()
	defer mu.Unlock()
	now := time.Now()
	out := make(map[string]int, len(states))
	for model := range states {
		c := evictAndCount(model, now)
		if c > 0 {
			out[model] = c
		}
	}
	return out
}

// Reset clears all in-flight state. For tests only.
func Reset() {
	mu.Lock()
	defer mu.Unlock()
	states = map[string]*modelState{}
	maxAge = DefaultMaxAge
}

// evictAndCount drops abandoned entries for model and returns the remaining
// count. Caller MUST hold mu (write lock) before calling. May delete the
// model entry from states if it is empty after eviction.
func evictAndCount(model string, now time.Time) int {
	st, ok := states[model]
	if !ok {
		return 0
	}
	for id, e := range st.entries {
		if now.Sub(e.start) > maxAge {
			delete(st.entries, id)
		}
	}
	if len(st.entries) == 0 {
		delete(states, model)
		return 0
	}
	return len(st.entries)
}
