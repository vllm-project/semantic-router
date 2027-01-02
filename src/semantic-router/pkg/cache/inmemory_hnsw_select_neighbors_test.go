package cache

import "testing"

func TestHNSWSelectNeighborsSkipsInvalidCandidatesWithoutInjectingNodeZero(t *testing.T) {
	h := newHNSWIndex(4, 16)
	queryEmb := []float32{1, 0}
	entries := []CacheEntry{
		{Embedding: []float32{-1, 0}},   // node 0: not in candidates
		{Embedding: []float32{-0.2, 0}}, // dist = +0.2
		{Embedding: []float32{-0.5, 0}}, // dist = +0.5
		{Embedding: []float32{-0.8, 0}}, // dist = +0.8
		{Embedding: []float32{1, 0, 0}}, // dimension mismatch
	}

	selected := h.selectNeighbors([]int{1, 2, 3, 4, -1}, 2, queryEmb, entries)
	if len(selected) != 2 {
		t.Fatalf("selectNeighbors len=%d, want 2: %v", len(selected), selected)
	}
	if selected[0] != 1 || selected[1] != 2 {
		t.Fatalf("selectNeighbors=%v, want [1 2]", selected)
	}

	// When fewer than m candidates are valid, result is clamped without panicking.
	clamped := h.selectNeighbors([]int{4, -1, 99, 2}, 3, queryEmb, entries)
	if len(clamped) != 1 || clamped[0] != 2 {
		t.Fatalf("clamped selectNeighbors=%v, want [2]", clamped)
	}
}
