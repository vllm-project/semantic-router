//go:build !windows

package cache

import (
	"context"
	"fmt"
	"sync"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/testutil/storagetest"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestInMemoryCacheShadowCacheIntegration(t *testing.T) {
	autoOff := false
	c := NewInMemoryCache(InMemoryCacheOptions{
		EmbeddingProvider:   storagetest.Vectors{Size: 64},
		Enabled:             true,
		SimilarityThreshold: 0.99,
		MaxEntries:          2,
		TTLSeconds:          300,
		EvictionPolicy:      ShadowCacheEvictionPolicyType,
		ShadowCache: &ShadowCacheOptions{
			PrefixCap:       1,
			WindowSize:      32,
			SampleK:         -1,
			MarginPMult:     0.1,
			DefaultPPer1K:   8.0,
			DefaultR:        1.0,
			AutoCalibratePR: &autoOff,
		},
	})
	defer func() { _ = c.Close() }()

	makeProtoBody := func(doc, q string) []byte {
		b, err := MarshalSemanticRequest(llmprotocol.Request{
			Model: "mistral",
			Instructions: []llmprotocol.InstructionBlock{
				{Role: llmprotocol.RoleSystem, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: doc}}},
			},
			Messages: []llmprotocol.Message{
				{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: q}}},
			},
		})
		if err != nil {
			t.Fatalf("MarshalSemanticRequest: %v", err)
		}
		return b
	}

	ctx := context.Background()
	if err := c.AddEntry(ctx, "r1", "mistral", "alpha question", makeProtoBody("DocA", "alpha question"), []byte("ans1"), 300); err != nil {
		t.Fatalf("AddEntry r1: %v", err)
	}
	if err := c.AddEntry(ctx, "r2", "mistral", "beta question", makeProtoBody("DocB", "beta question"), []byte("ans2"), 300); err != nil {
		t.Fatalf("AddEntry r2: %v", err)
	}
	// Hit r1 repeatedly so DocA is hot.
	for i := 0; i < 4; i++ {
		if _, found, err := c.FindSimilar("mistral", "alpha question"); err != nil || !found {
			t.Fatalf("expected hit on alpha question (found=%v err=%v)", found, err)
		}
	}
	// First-time singleton miss must be rejected by ShadowCache when cache is full (capacity preserved at 2).
	if err := c.AddEntry(ctx, "r3", "mistral", "one-off noise", makeProtoBody("DocC", "one-off noise"), []byte("ans3"), 300); err != nil {
		t.Fatalf("AddEntry r3: %v", err)
	}
	if len(c.entries) != 2 {
		t.Fatalf("expected MaxEntries=2 preserved, got %d", len(c.entries))
	}
	if _, found, _ := c.FindSimilar("mistral", "one-off noise"); found {
		t.Fatalf("expected singleton noise query to be rejected from full ShadowCache")
	}

	// Recurring query on hot DocA across distinct request IDs should eventually evict cold DocB splinter.
	for i := 0; i < 4; i++ {
		reqID := fmt.Sprintf("r-doca-%d", i)
		if err := c.AddEntry(ctx, reqID, "mistral", "gamma question", makeProtoBody("DocA", "gamma question"), []byte("ans-gamma"), 300); err != nil {
			t.Fatalf("AddEntry %s: %v", reqID, err)
		}
	}
	if len(c.entries) != 2 {
		t.Fatalf("expected MaxEntries=2 preserved after swap, got %d", len(c.entries))
	}
	if _, found, _ := c.FindSimilar("mistral", "gamma question"); !found {
		t.Fatalf("expected recurring DocA query to be admitted into ShadowCache")
	}
}

func TestInMemoryCacheObserveUpstreamLatencyViaAdapter(t *testing.T) {
	c := NewInMemoryCache(InMemoryCacheOptions{
		EmbeddingProvider: storagetest.Vectors{Size: 64},
		Enabled:           true,
		MaxEntries:        8,
		EvictionPolicy:    ShadowCacheEvictionPolicyType,
	})
	defer func() { _ = c.Close() }()

	adapter := NewLegacyBackendAdapter(c, InMemoryCacheType)
	var obs UpstreamLatencyObserver = adapter
	for i := 0; i < 10; i++ {
		obs.ObserveUpstreamLatency(0.10, 4096, true)
		obs.ObserveUpstreamLatency(1.10, 4096, false)
	}
	pr, ok := c.optimizedShadow.CalibratedPR(4096)
	if !ok || pr < 8.0 {
		t.Fatalf("expected adapter-forwarded latency to calibrate P/R > 8.0, got %.2f (ok=%v)", pr, ok)
	}
}

func TestInMemoryCacheShadowCachePendingStagingAndMaxEntriesOne(t *testing.T) {
	autoOff := false
	c := NewInMemoryCache(InMemoryCacheOptions{
		EmbeddingProvider:   storagetest.Vectors{Size: 64},
		Enabled:             true,
		SimilarityThreshold: 0.99,
		MaxEntries:          1,
		TTLSeconds:          300,
		EvictionPolicy:      ShadowCacheEvictionPolicyType,
		ShadowCache: &ShadowCacheOptions{
			PrefixCap:       1,
			WindowSize:      32,
			SampleK:         -1,
			MarginPMult:     0.1,
			DefaultPPer1K:   8.0,
			DefaultR:        1.0,
			AutoCalibratePR: &autoOff,
		},
	})
	defer func() { _ = c.Close() }()

	docA := []byte(`{"model":"mistral","messages":[{"role":"system","content":"Doc A"},{"role":"user","content":"alpha"}]}`)
	docB := []byte(`{"model":"mistral","messages":[{"role":"system","content":"Doc B"},{"role":"user","content":"singleton"}]}`)

	if err := c.AddPendingRequest("r1", "mistral", "alpha", docA, 300); err != nil {
		t.Fatalf("AddPendingRequest r1: %v", err)
	}
	if err := c.UpdateWithResponse("r1", []byte("ans-alpha"), 300); err != nil {
		t.Fatalf("UpdateWithResponse r1: %v", err)
	}
	for i := 0; i < 3; i++ {
		if _, found, err := c.FindSimilar("mistral", "alpha"); err != nil || !found {
			t.Fatalf("expected resident alpha hit: found=%v err=%v", found, err)
		}
	}

	// On a full MaxEntries=1 cache, AddPendingRequest must stage without evicting resident r1.
	if err := c.AddPendingRequest("r2", "mistral", "singleton", docB, 300); err != nil {
		t.Fatalf("AddPendingRequest r2: %v", err)
	}
	if _, found, err := c.FindSimilar("mistral", "alpha"); err != nil || !found {
		t.Fatalf("expected r1 to remain serviceable while r2 is in flight")
	}
	// Completing rejected singleton must return nil (no "no pending request found" error) and preserve r1.
	if err := c.UpdateWithResponse("r2", []byte("ans-singleton"), 300); err != nil {
		t.Fatalf("UpdateWithResponse r2 (rejected) returned unexpected error: %v", err)
	}
	if len(c.entries) != 1 {
		t.Fatalf("expected MaxEntries=1 preserved, got %d", len(c.entries))
	}
	if _, found, _ := c.FindSimilar("mistral", "alpha"); !found {
		t.Fatalf("expected hot resident alpha to survive rejected pending fill")
	}
}

func TestInMemoryCacheShadowCacheConcurrentHNSWAndTTL(t *testing.T) {
	c := NewInMemoryCache(InMemoryCacheOptions{
		EmbeddingProvider:   storagetest.Vectors{Size: 32},
		Enabled:             true,
		SimilarityThreshold: 0.95,
		MaxEntries:          4,
		TTLSeconds:          1,
		UseHNSW:             true,
		EvictionPolicy:      ShadowCacheEvictionPolicyType,
		ShadowCache: &ShadowCacheOptions{
			PrefixCap:   2,
			WindowSize:  32,
			SampleK:     4,
			MarginPMult: 0.1,
		},
	})
	defer func() { _ = c.Close() }()

	ctx := context.Background()
	var wg sync.WaitGroup
	for g := 0; g < 6; g++ {
		wg.Add(1)
		go func(gid int) {
			defer wg.Done()
			for i := 0; i < 20; i++ {
				doc := fmt.Sprintf("Doc-%d", (gid+i)%3)
				q := fmt.Sprintf("query-%d", (gid+i)%6)
				body := []byte(fmt.Sprintf(`{"model":"m","messages":[{"role":"system","content":%q},{"role":"user","content":%q}]}`, doc, q))
				_ = c.AddEntry(ctx, fmt.Sprintf("req-%d-%d", gid, i), "m", q, body, []byte("ok"), 1)
				_, _, _ = c.FindSimilar("m", q)
				c.ObserveUpstreamLatency(0.1+0.5*float64(i%2), 2048, i%2 == 0)
			}
		}(g)
	}
	wg.Wait()
}
