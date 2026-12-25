package cache

import "testing"

func TestLFUPolicyEvictAndSelectVictimAcrossLargeMinFreqGap(t *testing.T) {
	p := NewLFUPolicy()
	p.OnInsert(0, "hot")
	for range 1005 {
		p.OnAccess(0, "hot")
	}

	// Inserting a fresh entry resets minFreq to 1; removing it leaves a >1000 gap
	// before the next non-empty frequency bucket (1006).
	p.OnInsert(1, "cold")
	p.OnRemove(1, "cold")

	if victim := p.SelectVictim(nil); victim != 0 {
		t.Fatalf("SelectVictim across >1000 freq gap: got %d, want 0", victim)
	}
	if evicted := p.Evict(); evicted != 0 {
		t.Fatalf("Evict across >1000 freq gap: got %d, want 0", evicted)
	}
	if evicted := p.Evict(); evicted != -1 {
		t.Fatalf("Evict on empty policy: got %d, want -1", evicted)
	}
}
