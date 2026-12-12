package cache

import "testing"

func lfuBucketState(p *LFUPolicy) (live int, buckets int, minFreq int64, keys map[int64]int) {
	p.mu.RLock()
	defer p.mu.RUnlock()

	keys = make(map[int64]int, len(p.freqBucket))
	for freq, bucket := range p.freqBucket {
		keys[freq] = bucket.size
	}
	return len(p.nodeMap), len(p.freqBucket), p.minFreq, keys
}

func TestLFUPolicyOnAccessDeletesEmptyBucket(t *testing.T) {
	p := NewLFUPolicy()
	entries := []CacheEntry{
		{RequestID: "a"},
		{RequestID: "b"},
	}

	p.OnInsert(0, "a")
	p.OnInsert(1, "b")

	// Promoting "a" leaves "b" in bucket 1, so bucket 1 stays alive.
	p.OnAccess(0, "a")
	live, buckets, minFreq, keys := lfuBucketState(p)
	if live != 2 || buckets != 2 || minFreq != 1 || keys[1] != 1 || keys[2] != 1 {
		t.Fatalf("after first OnAccess: live=%d buckets=%d minFreq=%d keys=%v, want live=2 buckets=2 minFreq=1 keys={1:1 2:1}",
			live, buckets, minFreq, keys)
	}

	// Promoting "b" empties bucket 1; bucket 1 must be deleted and minFreq becomes 2.
	p.OnAccess(1, "b")
	live, buckets, minFreq, keys = lfuBucketState(p)
	if live != 2 || buckets != 1 || minFreq != 2 {
		t.Fatalf("after second OnAccess: live=%d buckets=%d minFreq=%d keys=%v, want live=2 buckets=1 minFreq=2",
			live, buckets, minFreq, keys)
	}
	if _, exists := keys[1]; exists {
		t.Fatalf("empty bucket 1 still present in freqBucket: %v", keys)
	}
	if keys[2] != 2 {
		t.Fatalf("bucket 2 size = %d, want 2", keys[2])
	}

	// Tie-breaking within bucket 2 remains LRU: "a" entered bucket 2 before "b".
	if victim := p.SelectVictim(entries); victim != 0 {
		t.Fatalf("SelectVictim() = %d, want 0", victim)
	}
	if evicted := p.Evict(); evicted != 0 {
		t.Fatalf("first Evict() = %d, want 0", evicted)
	}
	if evicted := p.Evict(); evicted != 1 {
		t.Fatalf("second Evict() = %d, want 1", evicted)
	}
	_, buckets, _, keys = lfuBucketState(p)
	if buckets != 0 {
		t.Fatalf("after draining policy: buckets=%d keys=%v, want 0", buckets, keys)
	}
}

func TestLFUPolicyOnInsertReinsertDeletesEmptyBucket(t *testing.T) {
	p := NewLFUPolicy()

	p.OnInsert(0, "solo")
	for range 4 {
		p.OnAccess(0, "solo")
	}
	p.OnInsert(1, "shared-1")
	p.OnInsert(2, "shared-2")
	for range 2 {
		p.OnAccess(1, "shared-1")
		p.OnAccess(2, "shared-2")
	}

	// Re-inserting "solo" empties bucket 5 and moves it back to bucket 1.
	p.OnInsert(0, "solo")
	live, buckets, minFreq, keys := lfuBucketState(p)
	if _, exists := keys[5]; exists {
		t.Fatalf("empty bucket 5 still present after OnInsert re-insert: live=%d buckets=%d keys=%v", live, buckets, keys)
	}
	if live != 3 || buckets != 2 || minFreq != 1 {
		t.Fatalf("after re-inserting solo: live=%d buckets=%d minFreq=%d keys=%v, want live=3 buckets=2 minFreq=1",
			live, buckets, minFreq, keys)
	}
	if keys[1] != 1 || keys[3] != 2 {
		t.Fatalf("unexpected bucket sizes after re-inserting solo: %v, want {1:1 3:2}", keys)
	}

	// Re-inserting "shared-1" leaves "shared-2" in bucket 3, so bucket 3 stays alive.
	p.OnInsert(1, "shared-1")
	live, buckets, _, keys = lfuBucketState(p)
	if live != 3 || buckets != 2 || keys[1] != 2 || keys[3] != 1 {
		t.Fatalf("after re-inserting shared-1: live=%d buckets=%d keys=%v, want live=3 buckets=2 keys={1:2 3:1}",
			live, buckets, keys)
	}

	// Eviction order: "solo" (older in bucket 1), "shared-1" (bucket 1), "shared-2" (bucket 3), then -1.
	wantOrder := []int{0, 1, 2, -1}
	for i, want := range wantOrder {
		if got := p.Evict(); got != want {
			t.Fatalf("Evict #%d = %d, want %d", i+1, got, want)
		}
	}
	_, buckets, _, keys = lfuBucketState(p)
	if buckets != 0 {
		t.Fatalf("after draining policy: buckets=%d keys=%v, want 0", buckets, keys)
	}
}

func TestLFUPolicyOnRemoveDeletesEmptyBucket(t *testing.T) {
	p := NewLFUPolicy()
	entries := []CacheEntry{
		{RequestID: "cold", HitCount: 0},
		{RequestID: "warm-1", HitCount: 2},
		{RequestID: "warm-2", HitCount: 2},
	}

	p.OnInsert(0, "cold")
	p.OnInsert(1, "warm-1")
	p.OnInsert(2, "warm-2")
	for range 2 {
		p.OnAccess(1, "warm-1")
	}
	for range 2 {
		p.OnAccess(2, "warm-2")
	}

	// Removing "cold" empties bucket 1, which minFreq currently points at.
	p.OnRemove(0, "cold")
	live, buckets, _, keys := lfuBucketState(p)
	if _, exists := keys[1]; exists {
		t.Fatalf("empty minFreq bucket 1 still present after OnRemove: live=%d buckets=%d keys=%v", live, buckets, keys)
	}
	if live != 2 || buckets != 1 {
		t.Fatalf("after OnRemove(cold): live=%d buckets=%d keys=%v, want live=2 buckets=1",
			live, buckets, keys)
	}

	// With freqBucket[minFreq] missing, SelectVictim and Evict must still find bucket 3
	// and preserve LRU tie-breaking ("warm-1" reached bucket 3 before "warm-2").
	if victim := p.SelectVictim(entries); victim != 1 {
		t.Fatalf("SelectVictim() with missing minFreq bucket = %d, want 1", victim)
	}
	if evicted := p.Evict(); evicted != 1 {
		t.Fatalf("Evict() with missing minFreq bucket = %d, want 1", evicted)
	}

	// Removing the last survivor empties bucket 3.
	p.OnRemove(2, "warm-2")
	live, buckets, _, keys = lfuBucketState(p)
	if live != 0 || buckets != 0 {
		t.Fatalf("after OnRemove(warm-2): live=%d buckets=%d keys=%v, want live=0 buckets=0",
			live, buckets, keys)
	}

	// With all buckets deleted, Evict and SelectVictim(nil) return -1.
	if evicted := p.Evict(); evicted != -1 {
		t.Fatalf("Evict() on empty policy = %d, want -1", evicted)
	}
	if victim := p.SelectVictim(nil); victim != -1 {
		t.Fatalf("SelectVictim(nil) on empty policy = %d, want -1", victim)
	}
}

func TestLFUPolicyEvictDeletesEmptyBucket(t *testing.T) {
	p := NewLFUPolicy()
	entries := []CacheEntry{
		{RequestID: "cold"},
		{RequestID: "mid-1"},
		{RequestID: "mid-2"},
		{RequestID: "hot"},
	}

	p.OnInsert(0, "cold")
	p.OnInsert(1, "mid-1")
	p.OnInsert(2, "mid-2")
	p.OnInsert(3, "hot")
	for range 3 {
		p.OnAccess(1, "mid-1")
	}
	for range 3 {
		p.OnAccess(2, "mid-2")
	}
	for range 6 {
		p.OnAccess(3, "hot")
	}

	// Evicting "cold" empties and deletes bucket 1.
	if evicted := p.Evict(); evicted != 0 {
		t.Fatalf("first Evict() = %d, want 0", evicted)
	}
	live, buckets, _, keys := lfuBucketState(p)
	if _, exists := keys[1]; exists {
		t.Fatalf("empty minFreq bucket 1 still present after Evict: live=%d buckets=%d keys=%v", live, buckets, keys)
	}
	if live != 3 || buckets != 2 {
		t.Fatalf("after evicting cold: live=%d buckets=%d keys=%v, want live=3 buckets=2",
			live, buckets, keys)
	}

	// Lookups with missing freqBucket[minFreq] still scan to bucket 4 and respect LRU order.
	if victim := p.SelectVictim(entries); victim != 1 {
		t.Fatalf("SelectVictim() after deleting minFreq bucket = %d, want 1", victim)
	}
	if evicted := p.Evict(); evicted != 1 {
		t.Fatalf("second Evict() = %d, want 1", evicted)
	}
	live, buckets, _, keys = lfuBucketState(p)
	if live != 2 || buckets != 2 || keys[4] != 1 || keys[7] != 1 {
		t.Fatalf("after evicting mid-1: live=%d buckets=%d keys=%v, want live=2 buckets=2 keys={4:1 7:1}",
			live, buckets, keys)
	}

	// Evicting "mid-2" empties and deletes bucket 4.
	if evicted := p.Evict(); evicted != 2 {
		t.Fatalf("third Evict() = %d, want 2", evicted)
	}
	live, buckets, _, keys = lfuBucketState(p)
	if live != 1 || buckets != 1 || keys[7] != 1 {
		t.Fatalf("after evicting mid-2: live=%d buckets=%d keys=%v, want live=1 buckets=1 keys={7:1}",
			live, buckets, keys)
	}

	// Evicting "hot" empties and deletes bucket 7; subsequent Evict returns -1.
	if evicted := p.Evict(); evicted != 3 {
		t.Fatalf("fourth Evict() = %d, want 3", evicted)
	}
	live, buckets, _, keys = lfuBucketState(p)
	if live != 0 || buckets != 0 {
		t.Fatalf("after evicting hot: live=%d buckets=%d keys=%v, want live=0 buckets=0",
			live, buckets, keys)
	}
	if evicted := p.Evict(); evicted != -1 {
		t.Fatalf("fifth Evict() = %d, want -1", evicted)
	}
}

func TestLFUPolicyTwoLiveEntriesAfterHotRemoval(t *testing.T) {
	p := NewLFUPolicy()
	p.OnInsert(0, "warm")
	p.OnInsert(1, "hot")

	const hits = 10000
	for range hits {
		p.OnAccess(1, "hot")
	}

	p.OnRemove(1, "hot")
	p.OnInsert(1, "after")

	live, buckets, _, keys := lfuBucketState(p)
	if live != 2 || buckets != 1 || keys[1] != 2 {
		t.Fatalf("after removing hot and inserting replacement: live=%d buckets=%d want live=2 buckets=1",
			live, buckets)
	}
	if _, exists := keys[hits+1]; exists {
		t.Fatalf("empty hot bucket %d still present after removal", hits+1)
	}

	// "warm" was inserted before "after", so it must be evicted first.
	if evicted := p.Evict(); evicted != 0 {
		t.Fatalf("first Evict() = %d, want 0", evicted)
	}
	if evicted := p.Evict(); evicted != 1 {
		t.Fatalf("second Evict() = %d, want 1", evicted)
	}
	_, buckets, _, _ = lfuBucketState(p)
	if buckets != 0 {
		t.Fatalf("after draining policy: buckets=%d, want 0", buckets)
	}
}
