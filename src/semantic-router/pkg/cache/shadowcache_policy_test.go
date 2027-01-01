package cache

import (
	"fmt"
	"math"
	"slices"
	"sync"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func testLCG(state *uint64) uint64 {
	*state = (*state)*6364136223846793005 + 1442695040888963407
	return *state >> 33
}

func TestShadowCacheRingReplayParity(t *testing.T) {
	win := newShadowRollingWindow(64)
	rng := uint64(123)
	for i := 0; i < 95; i++ {
		doc := testLCG(&rng) % 8
		q := testLCG(&rng) % 4
		win.append(shadowReplayEvent{
			docID: doc + 1,
			keyID: doc*10 + q + 1,
			pCost: 6.0 + float64(doc%3),
			rCost: 1.0,
		})
	}

	cacheKeys := []uint64{1, 2, 11, 12, 21, 31, 41, 51}
	slices.Sort(cacheKeys)
	candKey := uint64(3)
	prefixCap := 3

	fullBase, fullCosts := evaluateFullRing(
		win.docs, win.keys, win.pCosts, win.rCosts,
		win.startIdx(), win.size, cacheKeys, candKey, prefixCap,
	)

	sampleSlots := []int{0, 2, 5, 7}
	sampBase, sampCosts := evaluateSampledRing(
		win.docs, win.keys, win.pCosts, win.rCosts,
		win.startIdx(), win.size, cacheKeys, sampleSlots, candKey, prefixCap,
	)
	if math.Abs(fullBase-sampBase) > 1e-9 {
		t.Fatalf("baseline mismatch: full=%f sampled=%f", fullBase, sampBase)
	}
	for i, slot := range sampleSlots {
		if math.Abs(sampCosts[i]-fullCosts[slot]) > 1e-9 {
			t.Fatalf("slot %d mismatch: sampled=%f full=%f", slot, sampCosts[i], fullCosts[slot])
		}
	}

	setCost := evalCacheSetRing(
		win.docs, win.keys, win.pCosts, win.rCosts,
		win.startIdx(), win.size, cacheKeys, prefixCap,
	)
	if math.Abs(setCost-fullBase) > 1e-9 {
		t.Fatalf("evalCacheSetRing mismatch: got=%f want=%f", setCost, fullBase)
	}
}

func TestShadowCacheBeatsLFUUnderHighPR(t *testing.T) {
	rng := uint64(7)
	type reqItem struct {
		docID uint64
		reqID string
	}
	stream := make([]reqItem, 0, 1200)
	for len(stream) < 1200 {
		d := testLCG(&rng)%8 + 1
		q0 := testLCG(&rng) % 4
		for k := uint64(0); k < 3 && len(stream) < 1200; k++ {
			q := (q0 + k) % 4
			stream = append(stream, reqItem{docID: d, reqID: fmt.Sprintf("d%d_q%d", d, q)})
		}
	}

	const (
		semCap    = 16
		prefixCap = 4
		warmup    = 300
		pCost     = 8.0
		rCost     = 1.0
	)

	lfu := NewLFUPolicy()
	lfuActive := make(map[string]int)
	lfuSlice := make([]string, 0, semCap)
	lfuLRU := make([]uint64, prefixCap)
	lfuLRULen := 0
	lfuCost := 0.0
	for step, item := range stream {
		if idx, hit := lfuActive[item.reqID]; hit {
			lfu.OnAccess(idx, item.reqID)
			continue
		}
		pHit := lruStepInline(lfuLRU, &lfuLRULen, prefixCap, item.docID)
		if step >= warmup {
			if pHit {
				lfuCost += rCost
			} else {
				lfuCost += pCost + rCost
			}
		}
		if len(lfuSlice) >= semCap {
			vIdx := lfu.Evict()
			evID := lfuSlice[vIdx]
			delete(lfuActive, evID)
			last := len(lfuSlice) - 1
			if vIdx != last {
				moved := lfuSlice[last]
				lfuSlice[vIdx] = moved
				lfuActive[moved] = vIdx
				lfu.UpdateIndex(moved, last, vIdx)
			}
			lfuSlice = lfuSlice[:last]
		}
		newIdx := len(lfuSlice)
		lfuSlice = append(lfuSlice, item.reqID)
		lfuActive[item.reqID] = newIdx
		lfu.OnInsert(newIdx, item.reqID)
	}

	autoOff := false
	sc := NewShadowCachePolicy(&ShadowCacheOptions{
		PrefixCap:       prefixCap,
		WindowSize:      256,
		SampleK:         -1,
		MarginPMult:     1.0,
		DefaultPPer1K:   pCost,
		DefaultR:        rCost,
		AutoCalibratePR: &autoOff,
	})
	scActive := make(map[string]int)
	scSlice := make([]string, 0, semCap)
	scLRU := make([]uint64, prefixCap)
	scLRULen := 0
	scCost := 0.0
	for step, item := range stream {
		pfx := fmt.Sprintf("doc_%d", item.docID)
		if idx, hit := scActive[item.reqID]; hit {
			sc.OnAccess(idx, item.reqID)
			continue
		}
		pHit := lruStepInline(scLRU, &scLRULen, prefixCap, item.docID)
		if step >= warmup {
			if pHit {
				scCost += rCost
			} else {
				scCost += pCost + rCost
			}
		}
		if len(scSlice) < semCap {
			newIdx := len(scSlice)
			scSlice = append(scSlice, item.reqID)
			scActive[item.reqID] = newIdx
			sc.OnInsertWithContext(newIdx, item.reqID, pfx, item.reqID, 1024, true)
			continue
		}
		if vIdx, admit := sc.EvaluateCandidateSwapWithQuery(item.reqID, pfx, item.reqID, 1024); admit && vIdx >= 0 && vIdx < len(scSlice) {
			evID := scSlice[vIdx]
			sc.OnRemove(vIdx, evID)
			delete(scActive, evID)
			scSlice[vIdx] = item.reqID
			scActive[item.reqID] = vIdx
			sc.OnInsertWithContext(vIdx, item.reqID, pfx, item.reqID, 1024, false)
		}
	}

	if scCost >= lfuCost {
		t.Fatalf("expected ShadowCache cost (%.1f) < LFU cost (%.1f)", scCost, lfuCost)
	}
	if hhi := sc.DocConcentrationHHI(); hhi < 0.20 {
		t.Fatalf("expected high document concentration HHI >= 0.20, got %.3f", hhi)
	}
}

func TestShadowCacheShortContextPreservesHitRate(t *testing.T) {
	// Under short-context low P/R (P=0.2, R=1.0), ShadowCache should NOT sacrifice
	// hot queries across documents to chase negligible prefix savings.
	autoOff := false
	sc := NewShadowCachePolicy(&ShadowCacheOptions{
		PrefixCap:       2,
		WindowSize:      128,
		SampleK:         -1,
		MarginPMult:     0.5,
		DefaultPPer1K:   0.2,
		DefaultR:        1.0,
		AutoCalibratePR: &autoOff,
	})
	// Fill 4 slots with 4 hot queries across 4 distinct docs.
	for i := 0; i < 4; i++ {
		sc.OnInsertWithContext(i, fmt.Sprintf("hot_%d", i), fmt.Sprintf("doc_%d", i), fmt.Sprintf("q_%d", i), 512, true)
	}
	for r := 0; r < 10; r++ {
		for i := 0; i < 4; i++ {
			sc.OnAccess(i, fmt.Sprintf("hot_%d", i))
		}
	}
	// A less frequent query on doc_0 should NOT evict a much hotter query on doc_3 when P/R = 0.2.
	_, admit1 := sc.EvaluateCandidateSwapWithQuery("cand_1", "doc_0", "rarer_q", 512)
	_, admit2 := sc.EvaluateCandidateSwapWithQuery("cand_2", "doc_0", "rarer_q", 512)
	if admit1 || admit2 {
		t.Fatalf("expected low-P/R regime to reject evicting hotter cross-doc entry (admit1=%v admit2=%v)", admit1, admit2)
	}
}

func TestShadowCacheCalibratorHighAndLowPR(t *testing.T) {
	p := NewShadowCachePolicy(nil)
	if _, ok := p.CalibratedPR(4096); ok {
		t.Fatalf("expected uncalibrated before observations")
	}
	for i := 0; i < 15; i++ {
		p.ObserveLatency(0.10, 4096, true)
		p.ObserveLatency(1.10, 4096, false)
	}
	prHi, ok := p.CalibratedPR(4096)
	if !ok || prHi < 8.0 {
		t.Fatalf("expected calibrated P/R > 8.0, got %.2f (ok=%v)", prHi, ok)
	}

	pShort := NewShadowCachePolicy(nil)
	for i := 0; i < 15; i++ {
		pShort.ObserveLatency(0.10, 1024, true)
		pShort.ObserveLatency(0.13, 1024, false)
	}
	prLo, ok := pShort.CalibratedPR(1024)
	if !ok || prLo > 0.6 {
		t.Fatalf("expected short-context calibrated P/R < 0.6, got %.2f (ok=%v)", prLo, ok)
	}
}

func TestShadowCacheLifecycleAndIndexCompaction(t *testing.T) {
	var _ OptimizedEvictionPolicyWithAccess = (*ShadowCachePolicy)(nil)
	p := NewShadowCachePolicy(&ShadowCacheOptions{PrefixCap: 2, WindowSize: 32})

	p.OnInsertWithPrefix(0, "a1", "docA", 4096)
	p.OnInsertWithPrefix(1, "a2", "docA", 4096)
	p.OnInsertWithPrefix(2, "b1", "docB", 4096)
	p.OnAccess(0, "a1")

	if victim := p.Evict(); victim != 2 {
		t.Fatalf("expected splinter victim index 2, got %d", victim)
	}
	p.UpdateIndex("a2", 1, 0)
	p.OnRemove(0, "a1")
	if victim := p.Evict(); victim != 0 {
		t.Fatalf("expected updated index 0, got %d", victim)
	}
	if victim := p.Evict(); victim != -1 {
		t.Fatalf("expected -1 on empty policy, got %d", victim)
	}
}

func TestShadowCacheDistinctRequestIDsShareSemanticKey(t *testing.T) {
	autoOff := false
	p := NewShadowCachePolicy(&ShadowCacheOptions{
		PrefixCap:       1,
		WindowSize:      32,
		SampleK:         -1,
		MarginPMult:     0.1,
		DefaultPPer1K:   8.0,
		DefaultR:        1.0,
		AutoCalibratePR: &autoOff,
	})
	p.OnInsertWithContext(0, "req-uuid-1", "docA", "cold question", 4096, true)
	if p.window.size != 1 {
		t.Fatalf("expected window size 1, got %d", p.window.size)
	}
	// First miss on recurring query with fresh UUID -> rejected (candFreq == 1)
	if _, admit := p.EvaluateCandidateSwapWithQuery("req-uuid-2", "docB", "What is the SLA?", 4096); admit {
		t.Fatalf("expected first-seen query to be rejected by recurring-query gate")
	}
	// Second & third misses with different UUIDs share semantic key (docB|what is the sla?) -> admitted
	vIdx, admit := p.EvaluateCandidateSwapWithQuery("req-uuid-3", "docB", "what is the sla?", 4096)
	if !admit {
		vIdx, admit = p.EvaluateCandidateSwapWithQuery("req-uuid-4", "docB", "What is the SLA?", 4096)
	}
	if !admit || vIdx != 0 {
		t.Fatalf("expected recurring query across distinct requestIDs to evict slot 0, got admit=%v vIdx=%d", admit, vIdx)
	}
	sizeBeforeInsert := p.window.size
	p.OnRemove(0, "req-uuid-1")
	p.OnInsertWithContext(0, "req-uuid-4", "docB", "What is the SLA?", 4096, false)
	if p.window.size != sizeBeforeInsert {
		t.Fatalf("expected recordWindow=false to prevent double-counting in window: before=%d after=%d", sizeBeforeInsert, p.window.size)
	}
}

func TestShadowCacheDuplicateSemanticKeyEntriesNoDesync(t *testing.T) {
	p := NewShadowCachePolicy(&ShadowCacheOptions{PrefixCap: 2, WindowSize: 32})
	p.OnInsertWithContext(0, "dup-req-1", "docA", "same question", 2048, true)
	p.OnInsertWithContext(1, "dup-req-2", "docA", "same question", 2048, true)

	// Removing first duplicate must retain second duplicate in keyToReqIDs.
	p.OnRemove(0, "dup-req-1")
	if len(p.entries) != 1 || len(p.keyToReqIDs) != 1 {
		t.Fatalf("unexpected tracking state after removing one duplicate: entries=%d keyMap=%d", len(p.entries), len(p.keyToReqIDs))
	}
	// Evaluating another duplicate should cleanly target remaining duplicate at index 1.
	vIdx, admit := p.EvaluateCandidateSwapWithQuery("dup-req-3", "docA", "same question", 2048)
	if !admit || vIdx != 1 {
		t.Fatalf("expected duplicate semantic key to replace remaining slot 1, got admit=%v vIdx=%d", admit, vIdx)
	}
	p.OnRemove(1, "dup-req-2")
	if len(p.entries) != 0 || len(p.keyToReqIDs) != 0 {
		t.Fatalf("expected empty tracking maps after removing all entries: entries=%d keyMap=%d", len(p.entries), len(p.keyToReqIDs))
	}
}

func TestExtractPrefixKeyLLMProtocolRequest(t *testing.T) {
	makeBody := func(doc, question string) []byte {
		body, err := MarshalSemanticRequest(llmprotocol.Request{
			Model: "mistral-small",
			Instructions: []llmprotocol.InstructionBlock{
				{
					Role:    llmprotocol.RoleSystem,
					Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: doc}},
				},
			},
			Messages: []llmprotocol.Message{
				{
					Role:    llmprotocol.RoleUser,
					Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: question}},
				},
			},
		})
		if err != nil {
			t.Fatalf("MarshalSemanticRequest failed: %v", err)
		}
		return body
	}

	k1, _ := extractPrefixKey("mistral-small", makeBody("Enterprise Policy Manual v4", "What is the retention window?"))
	k2, _ := extractPrefixKey("mistral-small", makeBody("Enterprise Policy Manual v4", "Who approves exceptions?"))
	k3, _ := extractPrefixKey("mistral-small", makeBody("Security Runbook v2", "What is the retention window?"))

	if k1 != k2 {
		t.Fatalf("expected identical prefix keys for shared llmprotocol Instructions: %s vs %s", k1, k2)
	}
	if k1 == k3 {
		t.Fatalf("expected distinct prefix keys for different llmprotocol Instructions: %s", k1)
	}
	if k1 == "model:mistral-small" {
		t.Fatalf("expected hashed prefix key, got fallback %s", k1)
	}
}

func TestExtractPrefixKeyOpenAIAnthropicAndResponses(t *testing.T) {
	req1 := []byte(`{"model":"mistral","messages":[{"role":"system","content":"Long shared document A"},{"role":"user","content":"Question 1"}]}`)
	req2 := []byte(`{"model":"mistral","messages":[{"role":"system","content":"Long shared document A"},{"role":"user","content":"Question 2"}]}`)
	req3 := []byte(`{"model":"mistral","messages":[{"role":"system","content":"Long shared document B"},{"role":"user","content":"Question 1"}]}`)

	k1, _ := extractPrefixKey("mistral", req1)
	k2, _ := extractPrefixKey("mistral", req2)
	k3, _ := extractPrefixKey("mistral", req3)
	if k1 != k2 {
		t.Fatalf("expected identical prefix keys for shared OpenAI system doc: %s vs %s", k1, k2)
	}
	if k1 == k3 {
		t.Fatalf("expected distinct prefix keys for different OpenAI docs: %s", k1)
	}

	anth1 := []byte(`{"model":"claude","system":"Shared Anthropic Spec A","messages":[{"role":"user","content":"Q1"}]}`)
	anth2 := []byte(`{"model":"claude","system":"Shared Anthropic Spec A","messages":[{"role":"user","content":"Q2"}]}`)
	anth3 := []byte(`{"model":"claude","system":"Shared Anthropic Spec B","messages":[{"role":"user","content":"Q1"}]}`)
	ak1, _ := extractPrefixKey("claude", anth1)
	ak2, _ := extractPrefixKey("claude", anth2)
	ak3, _ := extractPrefixKey("claude", anth3)
	if ak1 != ak2 || ak1 == ak3 {
		t.Fatalf("Anthropic system prefix extraction mismatch: ak1=%s ak2=%s ak3=%s", ak1, ak2, ak3)
	}

	resp1 := []byte(`{"model":"gpt","instructions":"Shared Responses Context A","input":"Q1"}`)
	resp2 := []byte(`{"model":"gpt","instructions":"Shared Responses Context A","input":"Q2"}`)
	rk1, _ := extractPrefixKey("gpt", resp1)
	rk2, _ := extractPrefixKey("gpt", resp2)
	if rk1 != rk2 || rk1 == "model:gpt" {
		t.Fatalf("Responses instructions prefix extraction mismatch: rk1=%s rk2=%s", rk1, rk2)
	}
}

func TestExtractPrefixKeyPartitionAndFramingIsolation(t *testing.T) {
	makeProto := func(blocks []string, schema string) []byte {
		content := make([]llmprotocol.Content, len(blocks))
		for i, txt := range blocks {
			content[i] = llmprotocol.Content{Kind: llmprotocol.ContentText, Text: txt}
		}
		b, err := MarshalSemanticRequest(llmprotocol.Request{
			Model: "shared-model",
			Instructions: []llmprotocol.InstructionBlock{
				{Role: llmprotocol.RoleSystem, Content: content},
			},
			Tools: []llmprotocol.Tool{
				{Name: "lookup", Description: "fetch record", InputSchema: []byte(schema)},
			},
			Messages: []llmprotocol.Message{
				{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Q1"}}},
			},
		})
		if err != nil {
			t.Fatalf("MarshalSemanticRequest: %v", err)
		}
		return b
	}

	// 1. Cross-partition / cross-model isolation for identical payloads.
	body := makeProto([]string{"Enterprise Doc"}, `{"type":"object","properties":{"id":{"type":"string"}}}`)
	kModelA, _ := extractPrefixKey("model-a", body)
	kModelB, _ := extractPrefixKey("model-b", body)
	if kModelA == kModelB {
		t.Fatalf("expected distinct prefix keys across models/partitions, both got %s", kModelA)
	}

	// 2. Adjacent text-block framing prevents "ab"+"c" == "a"+"bc" collisions.
	kFrame1, _ := extractPrefixKey("model-a", makeProto([]string{"ab", "c"}, `{}`))
	kFrame2, _ := extractPrefixKey("model-a", makeProto([]string{"a", "bc"}, `{}`))
	if kFrame1 == kFrame2 {
		t.Fatalf("expected length-framed blocks to distinguish [ab,c] vs [a,bc]: %s", kFrame1)
	}

	// 3. Tool input schema changes must produce distinct prefix fingerprints.
	kSchema1, _ := extractPrefixKey("model-a", makeProto([]string{"doc"}, `{"type":"object","properties":{"a":{"type":"string"}}}`))
	kSchema2, _ := extractPrefixKey("model-a", makeProto([]string{"doc"}, `{"type":"object","properties":{"b":{"type":"integer"}}}`))
	if kSchema1 == kSchema2 {
		t.Fatalf("expected distinct prefix keys for different tool schemas: %s", kSchema1)
	}

	// 4. Raw Anthropic JSON with BOTH lowercase "system" and structured array "messages" must NOT drop "system".
	anthStructured1 := []byte(`{"model":"claude","system":"Policy Alpha","messages":[{"role":"user","content":[{"type":"text","text":"Q1"}]}]}`)
	anthStructured2 := []byte(`{"model":"claude","system":"Policy Beta","messages":[{"role":"user","content":[{"type":"text","text":"Q1"}]}]}`)
	as1, _ := extractPrefixKey("claude", anthStructured1)
	as2, _ := extractPrefixKey("claude", anthStructured2)
	if as1 == as2 || as1 == "nopfx:claude" || as2 == "nopfx:claude" {
		t.Fatalf("expected structured Anthropic system field to be preserved: as1=%s as2=%s", as1, as2)
	}

	// 5. Prefix-less single-turn requests return nopfx:<model>, yielding non-reusable KV docIDs
	//    while preserving partition-scoped semantic keys for recurring identical queries.
	noPfxBody := []byte(`{"model":"mistral","messages":[{"role":"user","content":"Hello world"}]}`)
	npA, _ := extractPrefixKey("mistral-a", noPfxBody)
	npB, _ := extractPrefixKey("mistral-b", noPfxBody)
	if npA != "nopfx:mistral-a" || npB != "nopfx:mistral-b" {
		t.Fatalf("expected nopfx:<model> keys, got npA=%s npB=%s", npA, npB)
	}
	if shadowDocID(npA, "req-1") == shadowDocID(npA, "req-2") {
		t.Fatalf("expected non-reusable per-request docID for prefix-less prompts")
	}
	if buildSemanticKey("req-1", npA, "Hello") != buildSemanticKey("req-2", npA, "hello") {
		t.Fatalf("expected recurring prefix-less query on same partition to share semantic key")
	}
	if buildSemanticKey("req-1", npA, "Hello") == buildSemanticKey("req-2", npB, "Hello") {
		t.Fatalf("expected prefix-less semantic keys to stay isolated across partitions")
	}
}

func TestShadowCacheDuplicateResidentRefCountReplay(t *testing.T) {
	// Independent brute-force oracle for duplicate resident keys:
	// Two physical residents hold key A (slot 0, refCount=2); one holds key B (slot 1, refCount=1).
	// Evicting one physical copy of A leaves A resident, so A's events remain semantic hits!
	win := newShadowRollingWindow(32)
	keyA := uint64(101)
	keyB := uint64(202)
	candKey := uint64(303)
	for i := 0; i < 6; i++ {
		win.append(shadowReplayEvent{docID: 1, keyID: keyA, pCost: 8.0, rCost: 1.0})
		win.append(shadowReplayEvent{docID: 2, keyID: keyB, pCost: 8.0, rCost: 1.0})
	}
	for i := 0; i < 4; i++ {
		win.append(shadowReplayEvent{docID: 1, keyID: candKey, pCost: 8.0, rCost: 1.0})
	}

	sortedKeys := []uint64{keyA, keyB}
	refCounts := []int{2, 1}
	var scratch shadowReplayScratch
	base, fullCosts := evaluateFullRingWithRefs(
		&scratch, win.docs, win.keys, win.pCosts, win.rCosts,
		win.startIdx(), win.size, sortedKeys, refCounts, candKey, 1,
	)
	sampBase, sampCosts := evaluateSampledRingWithRefs(
		&scratch, win.docs, win.keys, win.pCosts, win.rCosts,
		win.startIdx(), win.size, sortedKeys, refCounts, []int{0, 1}, candKey, 1,
	)
	if math.Abs(base-sampBase) > 1e-9 || math.Abs(fullCosts[0]-sampCosts[0]) > 1e-9 || math.Abs(fullCosts[1]-sampCosts[1]) > 1e-9 {
		t.Fatalf("full vs sampled refCount mismatch: base=%f/%f costs=%v/%v", base, sampBase, fullCosts, sampCosts)
	}
	// Evicting one duplicate copy of A leaves A, B, and candKey ALL resident -> 0 misses -> cost == 0!
	if fullCosts[0] != 0.0 {
		t.Fatalf("expected evicting duplicate key A (refCount=2) to incur 0 cost, got %f", fullCosts[0])
	}
	// Evicting unique key B forces 6 misses on key B -> strictly worse than evicting duplicate A.
	if fullCosts[1] <= fullCosts[0] {
		t.Fatalf("expected evicting unique key B (%f) to cost more than evicting duplicate A (%f)", fullCosts[1], fullCosts[0])
	}

	// End-to-end policy check: with 2 copies of key A and 1 hot copy of key B, policy evicts a duplicate A slot.
	autoOff := false
	p := NewShadowCachePolicy(&ShadowCacheOptions{
		PrefixCap:       1,
		WindowSize:      32,
		SampleK:         -1,
		MarginPMult:     0.1,
		DefaultPPer1K:   8.0,
		DefaultR:        1.0,
		AutoCalibratePR: &autoOff,
	})
	p.OnInsertWithContext(0, "a-dup-1", "docA", "shared qA", 4096, true)
	p.OnInsertWithContext(1, "a-dup-2", "docA", "shared qA", 4096, true)
	p.OnInsertWithContext(2, "b-uniq", "docB", "hot qB", 4096, true)
	for i := 0; i < 6; i++ {
		p.OnAccess(0, "a-dup-1")
		p.OnAccess(2, "b-uniq")
	}
	vIdx, admit := p.EvaluateCandidateSwapWithQuery("cand-1", "docA", "new qC", 4096)
	if !admit {
		vIdx, admit = p.EvaluateCandidateSwapWithQuery("cand-2", "docA", "new qC", 4096)
	}
	if !admit || (vIdx != 0 && vIdx != 1) {
		t.Fatalf("expected duplicate key A slot (0 or 1) to be evicted over unique hot key B (2), got admit=%v vIdx=%d", admit, vIdx)
	}
}

func TestShadowCacheCalibratorDefaultsRepricingAndOptionBounds(t *testing.T) {
	// 1. Auto-calibrate mode falls back to configured DefaultPPer1K/DefaultR before warm+cold arrive.
	autoOn := true
	p := NewShadowCachePolicy(&ShadowCacheOptions{
		PrefixCap:       999999,
		WindowSize:      999999,
		SampleK:         999999,
		EvalInterval:    999999,
		MarginPMult:     math.NaN(),
		DefaultPPer1K:   6.0,
		DefaultR:        2.0,
		AutoCalibratePR: &autoOn,
	})
	if p.opts.PrefixCap != maxShadowPrefixCap || p.opts.WindowSize != maxShadowWindowSize ||
		p.opts.SampleK != maxShadowSampleK || p.opts.EvalInterval != maxShadowEvalInterval ||
		p.opts.MarginPMult != 1.0 {
		t.Fatalf("expected oversized/NaN options to be safely bounded: %+v", p.opts)
	}
	pEst, rEst := p.calibrator.estimatePR(2048)
	if math.Abs(pEst-12.0) > 1e-6 || math.Abs(rEst-2.0) > 1e-6 {
		t.Fatalf("expected pre-calibration fallback to configured defaults (12.0, 2.0), got (%f, %f)", pEst, rEst)
	}

	// 2. NaN/Inf observations must be ignored without poisoning calibrator.
	p.ObserveLatency(math.NaN(), 4096, true)
	p.ObserveLatency(math.Inf(1), 4096, false)
	if _, ok := p.CalibratedPR(4096); ok {
		t.Fatalf("expected NaN/Inf observations to be ignored")
	}

	// 3. Repricing updates previously recorded window events once calibration converges.
	p.OnInsertWithContext(0, "r1", "docA", "q1", 4096, true)
	beforeP := p.window.pCosts[0]
	for i := 0; i < 10; i++ {
		p.ObserveLatency(0.10, 4096, true)
		p.ObserveLatency(2.10, 4096, false)
	}
	p.window.repriceFromCalibrator(p.calibrator)
	afterP := p.window.pCosts[0]
	if math.Abs(beforeP-afterP) < 1.0 {
		t.Fatalf("expected window event to reprice after calibration: before=%f after=%f", beforeP, afterP)
	}
}

func TestShadowCacheRequireRecentNonHarmWarmedGuard(t *testing.T) {
	win := newShadowRollingWindow(32)
	// Warmup half accesses doc 1; recent half accesses doc 1 again.
	// With warmup, doc 1 is already in the KV LRU so recent cost is rCost (1.0), not pCost+rCost (9.0).
	for i := 0; i < 8; i++ {
		win.append(shadowReplayEvent{docID: 1, keyID: uint64(10 + i), pCost: 8.0, rCost: 1.0})
	}
	coldRecent := evalCacheSetRing(win.docs, win.keys, win.pCosts, win.rCosts, 4, 4, nil, 2)
	warmedRecent := evalCacheSetRingWarmed(win.docs, win.keys, win.pCosts, win.rCosts, 0, 4, 4, nil, 2)
	if math.Abs(coldRecent-12.0) > 1e-9 {
		t.Fatalf("expected cold recent cost 12.0 (1 cold + 3 warm), got %f", coldRecent)
	}
	if math.Abs(warmedRecent-4.0) > 1e-9 {
		t.Fatalf("expected warmed recent cost 4.0 (4 warm hits), got %f", warmedRecent)
	}
}

func TestShadowCacheConcurrentAccess(t *testing.T) {
	p := NewShadowCachePolicy(&ShadowCacheOptions{PrefixCap: 4, WindowSize: 64, SampleK: 8})
	for i := 0; i < 16; i++ {
		p.OnInsertWithContext(i, fmt.Sprintf("init-%d", i), fmt.Sprintf("doc-%d", i%4), fmt.Sprintf("q-%d", i), 2048, true)
	}
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(gid int) {
			defer wg.Done()
			for i := 0; i < 50; i++ {
				id := fmt.Sprintf("init-%d", (gid+i)%16)
				p.OnAccess((gid+i)%16, id)
				p.ObserveLatency(0.1+float64(i%2)*0.8, 4096, i%2 == 0)
				_, _ = p.EvaluateCandidateSwapWithQuery(
					fmt.Sprintf("g%d-%d", gid, i),
					fmt.Sprintf("doc-%d", i%6),
					fmt.Sprintf("cand-%d", i%10),
					4096,
				)
				_ = p.DocConcentrationHHI()
				_, _ = p.CalibratedPR(4096)
			}
		}(g)
	}
	wg.Wait()
}

func BenchmarkShadowCachePolicySampled(b *testing.B) {
	autoOff := false
	p := NewShadowCachePolicy(&ShadowCacheOptions{
		PrefixCap:       8,
		WindowSize:      512,
		SampleK:         16,
		MarginPMult:     1.0,
		DefaultPPer1K:   8.0,
		DefaultR:        1.0,
		AutoCalibratePR: &autoOff,
	})
	for i := 0; i < 256; i++ {
		p.OnInsertWithContext(i, fmt.Sprintf("k_%d", i), fmt.Sprintf("doc_%d", i%32), fmt.Sprintf("q_%d", i), 4096, true)
	}
	for i := 0; i < 512; i++ {
		p.OnAccess(i%256, fmt.Sprintf("k_%d", i%256))
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = p.EvaluateCandidateSwapWithQuery(
			fmt.Sprintf("cand_%d", i),
			fmt.Sprintf("doc_%d", i%32),
			fmt.Sprintf("cand_q_%d", i%64),
			4096,
		)
	}
}
