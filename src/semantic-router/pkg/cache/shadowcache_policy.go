package cache

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"hash"
	"hash/fnv"
	"math"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

const (
	maxShadowPrefixCap    = 4096
	maxShadowWindowSize   = 16384
	maxShadowSampleK      = 256
	maxShadowEvalInterval = 1024
)

// ShadowCacheOptions configures the coordinated counterfactual eviction policy.
// Zero values fall back to validated defaults.
type ShadowCacheOptions struct {
	// PrefixCap is the estimated downstream GPU KV prefix-cache capacity in documents (C_p).
	PrefixCap int `yaml:"prefix_cap,omitempty" json:"prefix_cap,omitempty"`
	// WindowSize is the sliding counterfactual replay window length (W).
	WindowSize int `yaml:"window_size,omitempty" json:"window_size,omitempty"`
	// SampleK bounds candidate eviction replays to O(W log B + kW). 0 uses the default (16); negative values run exhaustive replay.
	SampleK int `yaml:"sample_k,omitempty" json:"sample_k,omitempty"`
	// EvalInterval runs counterfactual replay every T misses on a full cache.
	EvalInterval int `yaml:"eval_interval,omitempty" json:"eval_interval,omitempty"`
	// MarginPMult scales the variance-adjusted hysteresis margin gamma * mean(P) * sqrt(W/(32*B)).
	MarginPMult float64 `yaml:"margin_p_mult,omitempty" json:"margin_p_mult,omitempty"`
	// DefaultPPer1K is the fallback cold-prefill cost per 1,024 prompt tokens when auto-calibration is off or warming up.
	DefaultPPer1K float64 `yaml:"default_p_per_1k,omitempty" json:"default_p_per_1k,omitempty"`
	// DefaultR is the fallback warm-decode cost when auto-calibration is off or warming up.
	DefaultR float64 `yaml:"default_r,omitempty" json:"default_r,omitempty"`
	// AutoCalibratePR learns (P, R) online from observed warm/cold upstream latencies.
	AutoCalibratePR *bool `yaml:"auto_calibrate_pr,omitempty" json:"auto_calibrate_pr,omitempty"`
	// RequireRecentNonHarm enforces a split-window recency consistency guard before swapping.
	RequireRecentNonHarm bool `yaml:"require_recent_non_harm,omitempty" json:"require_recent_non_harm,omitempty"`
}

func isFinitePositive(v float64) bool {
	return v > 0 && !math.IsNaN(v) && !math.IsInf(v, 0)
}

func normalizeShadowCacheOptions(opts *ShadowCacheOptions) ShadowCacheOptions {
	autoCal := true
	out := ShadowCacheOptions{
		PrefixCap:            8,
		WindowSize:           512,
		SampleK:              16,
		EvalInterval:         1,
		MarginPMult:          1.0,
		DefaultPPer1K:        1.0,
		DefaultR:             1.0,
		AutoCalibratePR:      &autoCal,
		RequireRecentNonHarm: false,
	}
	if opts == nil {
		return out
	}
	if opts.PrefixCap > 0 {
		out.PrefixCap = min(opts.PrefixCap, maxShadowPrefixCap)
	}
	if opts.WindowSize >= 8 {
		out.WindowSize = min(opts.WindowSize, maxShadowWindowSize)
	}
	if opts.SampleK != 0 {
		if opts.SampleK > maxShadowSampleK {
			out.SampleK = maxShadowSampleK
		} else {
			out.SampleK = opts.SampleK
		}
	}
	if opts.EvalInterval > 0 {
		out.EvalInterval = min(opts.EvalInterval, maxShadowEvalInterval)
	}
	if isFinitePositive(opts.MarginPMult) {
		out.MarginPMult = opts.MarginPMult
	}
	if isFinitePositive(opts.DefaultPPer1K) {
		out.DefaultPPer1K = opts.DefaultPPer1K
	}
	if isFinitePositive(opts.DefaultR) {
		out.DefaultR = opts.DefaultR
	}
	if opts.AutoCalibratePR != nil {
		v := *opts.AutoCalibratePR
		out.AutoCalibratePR = &v
	}
	out.RequireRecentNonHarm = opts.RequireRecentNonHarm
	return out
}

func hashShadowID(s string) uint64 {
	h := fnv.New64a()
	_, _ = h.Write([]byte(s))
	id := h.Sum64()
	if id == 0 {
		return 1
	}
	return id
}

type shadowReplayEvent struct {
	docID        uint64
	keyID        uint64
	promptTokens int
	pCost        float64
	rCost        float64
}

type shadowRollingWindow struct {
	maxLen             int
	docs               []uint64
	keys               []uint64
	promptTokens       []int
	pCosts             []float64
	rCosts             []float64
	writeIdx           int
	size               int
	keyCounts          map[uint64]int
	keyToDoc           map[uint64]uint64
	docRecurringCounts map[uint64]int
}

func newShadowRollingWindow(maxLen int) *shadowRollingWindow {
	if maxLen < 8 {
		maxLen = 8
	}
	return &shadowRollingWindow{
		maxLen:             maxLen,
		docs:               make([]uint64, maxLen),
		keys:               make([]uint64, maxLen),
		promptTokens:       make([]int, maxLen),
		pCosts:             make([]float64, maxLen),
		rCosts:             make([]float64, maxLen),
		keyCounts:          make(map[uint64]int),
		keyToDoc:           make(map[uint64]uint64),
		docRecurringCounts: make(map[uint64]int),
	}
}

func (w *shadowRollingWindow) startIdx() int {
	if w.size == w.maxLen {
		return w.writeIdx
	}
	return 0
}

func (w *shadowRollingWindow) append(ev shadowReplayEvent) {
	if w.size == w.maxLen {
		oldKey := w.keys[w.writeIdx]
		oldDoc := w.docs[w.writeIdx]
		prevOld := w.keyCounts[oldKey]
		if prevOld <= 1 {
			delete(w.keyCounts, oldKey)
			delete(w.keyToDoc, oldKey)
		} else {
			w.keyCounts[oldKey] = prevOld - 1
		}
		if prevOld >= 3 {
			w.docRecurringCounts[oldDoc]--
		} else if prevOld == 2 {
			w.docRecurringCounts[oldDoc] -= 2
		}
		if w.docRecurringCounts[oldDoc] <= 0 {
			delete(w.docRecurringCounts, oldDoc)
		}
	} else {
		w.size++
	}

	w.docs[w.writeIdx] = ev.docID
	w.keys[w.writeIdx] = ev.keyID
	w.promptTokens[w.writeIdx] = ev.promptTokens
	w.pCosts[w.writeIdx] = ev.pCost
	w.rCosts[w.writeIdx] = ev.rCost

	newCnt := w.keyCounts[ev.keyID] + 1
	w.keyCounts[ev.keyID] = newCnt
	w.keyToDoc[ev.keyID] = ev.docID
	if newCnt == 2 {
		w.docRecurringCounts[ev.docID] += 2
	} else if newCnt > 2 {
		w.docRecurringCounts[ev.docID]++
	}

	w.writeIdx++
	if w.writeIdx == w.maxLen {
		w.writeIdx = 0
	}
}

func (w *shadowRollingWindow) repriceFromCalibrator(cal *dampedPhysicsCalibrator) {
	if cal == nil || w.size == 0 {
		return
	}
	n := min(w.size, w.maxLen)
	for i := 0; i < n; i++ {
		if w.promptTokens[i] > 0 {
			w.pCosts[i], w.rCosts[i] = cal.estimatePR(w.promptTokens[i])
		}
	}
}

func (w *shadowRollingWindow) meanP() float64 {
	if w.size == 0 {
		return 0
	}
	n := w.size
	if n > w.maxLen {
		n = w.maxLen
	}
	sum := 0.0
	for i := 0; i < n; i++ {
		sum += w.pCosts[i]
	}
	return sum / float64(n)
}

type dampedPhysicsCalibrator struct {
	autoCalibrate   bool
	defaultPPer1K   float64
	defaultR        float64
	emaMinAlpha     float64
	emaColdSecPer1K float64
	emaBaseRSec     float64
	hasCold         bool
	hasWarm         bool
	nWarmObs        int
	nColdObs        int
}

func newDampedPhysicsCalibrator(autoCal bool, defaultPPer1K, defaultR float64) *dampedPhysicsCalibrator {
	return &dampedPhysicsCalibrator{
		autoCalibrate: autoCal,
		defaultPPer1K: math.Max(1e-4, defaultPPer1K),
		defaultR:      math.Max(1e-4, defaultR),
		emaMinAlpha:   0.05,
	}
}

func (c *dampedPhysicsCalibrator) estimatePR(promptTokens int) (float64, float64) {
	if promptTokens < 1 {
		promptTokens = 1
	}
	tokK := math.Max(0.25, float64(promptTokens)/1024.0)
	if c.autoCalibrate && c.hasCold && c.hasWarm {
		return math.Max(1e-4, tokK*c.emaColdSecPer1K), math.Max(1e-4, c.emaBaseRSec)
	}
	return math.Max(1e-4, tokK*c.defaultPPer1K), c.defaultR
}

func (c *dampedPhysicsCalibrator) observe(latencySec float64, promptTokens int, prefixHit bool) {
	if !c.autoCalibrate || !isFinitePositive(latencySec) {
		return
	}
	if promptTokens < 1 {
		promptTokens = 1
	}
	tokK := math.Max(0.25, float64(promptTokens)/1024.0)
	if prefixHit {
		obsR := math.Max(1e-4, latencySec)
		c.nWarmObs++
		alpha := math.Max(c.emaMinAlpha, 1.0/float64(c.nWarmObs))
		if !c.hasWarm {
			c.emaBaseRSec = obsR
			c.hasWarm = true
		} else {
			c.emaBaseRSec = (1.0-alpha)*c.emaBaseRSec + alpha*obsR
		}
		return
	}
	if c.hasWarm {
		obsP := math.Max(1e-4, latencySec-c.emaBaseRSec) / tokK
		c.nColdObs++
		alpha := math.Max(c.emaMinAlpha, 1.0/float64(c.nColdObs))
		if !c.hasCold {
			c.emaColdSecPer1K = obsP
			c.hasCold = true
		} else {
			c.emaColdSecPer1K = (1.0-alpha)*c.emaColdSecPer1K + alpha*obsP
		}
	}
}

func lruStepInline(lru []uint64, lruLen *int, prefixCap int, doc uint64) bool {
	if prefixCap <= 0 {
		return false
	}
	n := *lruLen
	for i := 0; i < n; i++ {
		if lru[i] == doc {
			for j := i; j > 0; j-- {
				lru[j] = lru[j-1]
			}
			lru[0] = doc
			return true
		}
	}
	if n < prefixCap {
		for j := n; j > 0; j-- {
			lru[j] = lru[j-1]
		}
		lru[0] = doc
		*lruLen = n + 1
	} else {
		for j := prefixCap - 1; j > 0; j-- {
			lru[j] = lru[j-1]
		}
		lru[0] = doc
	}
	return false
}

type shadowReplayScratch struct {
	winDocs  []uint64
	winSlots []int
	winP     []float64
	winR     []float64
	lru      []uint64
}

func (s *shadowReplayScratch) ensure(size, prefixCap int) {
	if cap(s.winDocs) < size {
		s.winDocs = make([]uint64, size)
		s.winSlots = make([]int, size)
		s.winP = make([]float64, size)
		s.winR = make([]float64, size)
	} else {
		s.winDocs = s.winDocs[:size]
		s.winSlots = s.winSlots[:size]
		s.winP = s.winP[:size]
		s.winR = s.winR[:size]
	}
	lruSize := max(prefixCap, 1)
	if cap(s.lru) < lruSize {
		s.lru = make([]uint64, lruSize)
	} else {
		s.lru = s.lru[:lruSize]
	}
}

func evaluateFullRing(
	ringDocs, ringKeys []uint64,
	ringP, ringR []float64,
	startIdx, size int,
	cacheKeys []uint64,
	candKey uint64,
	prefixCap int,
) (float64, []float64) {
	var scratch shadowReplayScratch
	return evaluateFullRingWithRefs(
		&scratch, ringDocs, ringKeys, ringP, ringR,
		startIdx, size, cacheKeys, nil, candKey, prefixCap,
	)
}

func evaluateFullRingWithRefs(
	scratch *shadowReplayScratch,
	ringDocs, ringKeys []uint64,
	ringP, ringR []float64,
	startIdx, size int,
	cacheKeys []uint64,
	keyRefCounts []int,
	candKey uint64,
	prefixCap int,
) (float64, []float64) {
	bufLen := len(ringDocs)
	k := len(cacheKeys)
	scratch.ensure(size, prefixCap)

	winDocs := scratch.winDocs
	winSlots := scratch.winSlots
	winP := scratch.winP
	winR := scratch.winR

	idx := startIdx
	for t := 0; t < size; t++ {
		wk := ringKeys[idx]
		winDocs[t] = ringDocs[idx]
		winP[t] = ringP[idx]
		winR[t] = ringR[idx]
		idx++
		if idx == bufLen {
			idx = 0
		}
		slot := -1
		if wk == candKey {
			slot = k
		} else {
			for j, ck := range cacheKeys {
				if ck == wk {
					slot = j
					break
				}
			}
		}
		winSlots[t] = slot
	}

	lru := scratch.lru
	lruLen := 0
	baselineCost := 0.0
	for t := 0; t < size; t++ {
		s := winSlots[t]
		if s >= 0 && s < k {
			continue
		}
		if lruStepInline(lru, &lruLen, prefixCap, winDocs[t]) {
			baselineCost += winR[t]
		} else {
			baselineCost += winP[t] + winR[t]
		}
	}

	fullCosts := make([]float64, k)
	for evictIdx := 0; evictIdx < k; evictIdx++ {
		// When multiple physical residents share evictIdx's semantic key, removing
		// one copy leaves the remaining copy serviceable so evictIdx still hits.
		stillResident := evictIdx < len(keyRefCounts) && keyRefCounts[evictIdx] > 1
		cCost := 0.0
		lruLen = 0
		for t := 0; t < size; t++ {
			s := winSlots[t]
			if s >= 0 && (s != evictIdx || stillResident) {
				continue
			}
			if lruStepInline(lru, &lruLen, prefixCap, winDocs[t]) {
				cCost += winR[t]
			} else {
				cCost += winP[t] + winR[t]
			}
		}
		fullCosts[evictIdx] = cCost
	}
	return baselineCost, fullCosts
}

// evaluateSampledRing runs O(W log B + m*W) sampled counterfactual ring-buffer replay.
func evaluateSampledRing(
	ringDocs, ringKeys []uint64,
	ringP, ringR []float64,
	startIdx, size int,
	sortedCacheKeys []uint64,
	candEvictSlots []int,
	candKey uint64,
	prefixCap int,
) (float64, []float64) {
	var scratch shadowReplayScratch
	return evaluateSampledRingWithRefs(
		&scratch, ringDocs, ringKeys, ringP, ringR,
		startIdx, size, sortedCacheKeys, nil, candEvictSlots, candKey, prefixCap,
	)
}

func evaluateSampledRingWithRefs(
	scratch *shadowReplayScratch,
	ringDocs, ringKeys []uint64,
	ringP, ringR []float64,
	startIdx, size int,
	sortedCacheKeys []uint64,
	keyRefCounts []int,
	candEvictSlots []int,
	candKey uint64,
	prefixCap int,
) (float64, []float64) {
	bufLen := len(ringDocs)
	b := len(sortedCacheKeys)
	scratch.ensure(size, prefixCap)

	winDocs := scratch.winDocs
	winSlots := scratch.winSlots
	winP := scratch.winP
	winR := scratch.winR

	idx := startIdx
	for t := 0; t < size; t++ {
		wk := ringKeys[idx]
		winDocs[t] = ringDocs[idx]
		winP[t] = ringP[idx]
		winR[t] = ringR[idx]
		idx++
		if idx == bufLen {
			idx = 0
		}
		slot := -1
		if wk == candKey {
			slot = b
		} else if pos, found := slices.BinarySearch(sortedCacheKeys, wk); found {
			slot = pos
		}
		winSlots[t] = slot
	}

	lru := scratch.lru
	lruLen := 0
	baselineCost := 0.0
	for t := 0; t < size; t++ {
		s := winSlots[t]
		if s >= 0 && s < b {
			continue
		}
		if lruStepInline(lru, &lruLen, prefixCap, winDocs[t]) {
			baselineCost += winR[t]
		} else {
			baselineCost += winP[t] + winR[t]
		}
	}

	sampledCosts := make([]float64, len(candEvictSlots))
	for ci, evictIdx := range candEvictSlots {
		stillResident := evictIdx < len(keyRefCounts) && keyRefCounts[evictIdx] > 1
		cCost := 0.0
		lruLen = 0
		for t := 0; t < size; t++ {
			s := winSlots[t]
			if s >= 0 && (s != evictIdx || stillResident) {
				continue
			}
			if lruStepInline(lru, &lruLen, prefixCap, winDocs[t]) {
				cCost += winR[t]
			} else {
				cCost += winP[t] + winR[t]
			}
		}
		sampledCosts[ci] = cCost
	}
	return baselineCost, sampledCosts
}

func evalCacheSetRing(
	ringDocs, ringKeys []uint64,
	ringP, ringR []float64,
	startIdx, size int,
	candidateKeys []uint64,
	prefixCap int,
) float64 {
	return evalCacheSetRingWarmed(
		ringDocs, ringKeys, ringP, ringR,
		startIdx, 0, size, candidateKeys, prefixCap,
	)
}

// evalCacheSetRingWarmed replays warmupLen leading events to prime the KV LRU
// state before scoring the subsequent scoreLen events, avoiding cold-start
// boundary bias on split-window recency checks.
func evalCacheSetRingWarmed(
	ringDocs, ringKeys []uint64,
	ringP, ringR []float64,
	startIdx, warmupLen, scoreLen int,
	candidateKeys []uint64,
	prefixCap int,
) float64 {
	bufLen := len(ringDocs)
	lru := make([]uint64, max(prefixCap, 1))
	lruLen := 0
	totalCost := 0.0

	total := warmupLen + scoreLen
	idx := startIdx
	for i := 0; i < total; i++ {
		wk := ringKeys[idx]
		doc := ringDocs[idx]
		pVal := ringP[idx]
		rVal := ringR[idx]
		idx++
		if idx == bufLen {
			idx = 0
		}
		hit := false
		for _, ck := range candidateKeys {
			if ck == wk {
				hit = true
				break
			}
		}
		if hit {
			continue
		}
		pHit := lruStepInline(lru, &lruLen, prefixCap, doc)
		if i < warmupLen {
			continue
		}
		if pHit {
			totalCost += rVal
		} else {
			totalCost += pVal + rVal
		}
	}
	return totalCost
}

type shadowEntryMeta struct {
	entryIndex   int
	requestID    string
	keyID        uint64
	docID        uint64
	promptTokens int
	insertSeq    uint64
}

// ShadowCachePolicy implements Coordinated Counterfactual Caching (ShadowCache)
// for InMemoryCache. Instead of maximizing upstream hit rate in isolation, it
// replays a sliding request window through a lightweight LRU model of the
// downstream vLLM KV prefix cache and selects evictions that minimize total
// predicted GPU prefill + decode cost.
type ShadowCachePolicy struct {
	mu          sync.RWMutex
	opts        ShadowCacheOptions
	window      *shadowRollingWindow
	calibrator  *dampedPhysicsCalibrator
	scratch     shadowReplayScratch
	entries     map[string]*shadowEntryMeta
	keyToReqIDs map[uint64][]string
	insertSeq   uint64
	missCounter int
	decisions   int64
	swaps       int64
}

// NewShadowCachePolicy creates a ShadowCache eviction policy with optional configuration.
func NewShadowCachePolicy(opts *ShadowCacheOptions) *ShadowCachePolicy {
	norm := normalizeShadowCacheOptions(opts)
	autoCal := true
	if norm.AutoCalibratePR != nil {
		autoCal = *norm.AutoCalibratePR
	}
	return &ShadowCachePolicy{
		opts:        norm,
		window:      newShadowRollingWindow(norm.WindowSize),
		calibrator:  newDampedPhysicsCalibrator(autoCal, norm.DefaultPPer1K, norm.DefaultR),
		entries:     make(map[string]*shadowEntryMeta),
		keyToReqIDs: make(map[uint64][]string),
	}
}

func shadowDocID(prefixKey, requestID string) uint64 {
	if prefixKey == "" || strings.HasPrefix(prefixKey, "nopfx:") {
		// No reusable prompt prefix was detected; assign a per-request non-reusable
		// document ID so unrelated prefix-less prompts never synthesize false KV hits.
		return hashShadowID("__uniq__|" + requestID)
	}
	return hashShadowID(prefixKey)
}

func buildSemanticKey(requestID, prefixKey, query string) string {
	q := strings.ToLower(strings.TrimSpace(query))
	if q == "" {
		return requestID
	}
	return prefixKey + "|" + q
}

func (p *ShadowCachePolicy) removeKeyRefLocked(keyID uint64, requestID string) {
	ids := p.keyToReqIDs[keyID]
	for i, id := range ids {
		if id == requestID {
			ids = append(ids[:i], ids[i+1:]...)
			break
		}
	}
	if len(ids) == 0 {
		delete(p.keyToReqIDs, keyID)
	} else {
		p.keyToReqIDs[keyID] = ids
	}
}

// ObserveLatency feeds measured upstream LLM latency into the damped online (P, R) calibrator.
func (p *ShadowCachePolicy) ObserveLatency(latencySec float64, promptTokens int, prefixHit bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.calibrator.observe(latencySec, promptTokens, prefixHit)
}

// CalibratedPR returns the current online calibrated P/R ratio at refTokens.
func (p *ShadowCachePolicy) CalibratedPR(refTokens int) (float64, bool) {
	p.mu.RLock()
	defer p.mu.RUnlock()
	if !p.calibrator.hasCold || !p.calibrator.hasWarm {
		return 0, false
	}
	pEst, rEst := p.calibrator.estimatePR(refTokens)
	return pEst / math.Max(1e-6, rEst), true
}

// OnInsert implements OptimizedEvictionPolicy with default prefix key.
func (p *ShadowCachePolicy) OnInsert(entryIndex int, requestID string) {
	p.OnInsertWithPrefix(entryIndex, requestID, requestID, 1024)
}

// OnInsertWithPrefix registers an admitted entry tagged with its shared document/prefix key.
func (p *ShadowCachePolicy) OnInsertWithPrefix(entryIndex int, requestID, prefixKey string, promptTokens int) {
	p.OnInsertWithContext(entryIndex, requestID, prefixKey, "", promptTokens, true)
}

// OnInsertWithContext registers an admitted entry with explicit semantic query key and optional window recording.
func (p *ShadowCachePolicy) OnInsertWithContext(entryIndex int, requestID, prefixKey, query string, promptTokens int, recordWindow bool) {
	p.mu.Lock()
	defer p.mu.Unlock()

	if old, ok := p.entries[requestID]; ok {
		p.removeKeyRefLocked(old.keyID, requestID)
		delete(p.entries, requestID)
	}
	docID := shadowDocID(prefixKey, requestID)
	semKey := buildSemanticKey(requestID, prefixKey, query)
	keyID := hashShadowID(semKey)
	p.insertSeq++
	p.entries[requestID] = &shadowEntryMeta{
		entryIndex:   entryIndex,
		requestID:    requestID,
		keyID:        keyID,
		docID:        docID,
		promptTokens: promptTokens,
		insertSeq:    p.insertSeq,
	}
	p.keyToReqIDs[keyID] = append(p.keyToReqIDs[keyID], requestID)
	if recordWindow {
		pEst, rEst := p.calibrator.estimatePR(promptTokens)
		p.window.append(shadowReplayEvent{
			docID:        docID,
			keyID:        keyID,
			promptTokens: max(promptTokens, 1),
			pCost:        pEst,
			rCost:        rEst,
		})
	}
}

// OnAccess records a semantic cache hit in the rolling counterfactual replay window.
func (p *ShadowCachePolicy) OnAccess(entryIndex int, requestID string) {
	p.mu.Lock()
	defer p.mu.Unlock()

	meta, ok := p.entries[requestID]
	if !ok {
		return
	}
	meta.entryIndex = entryIndex
	pEst, rEst := p.calibrator.estimatePR(meta.promptTokens)
	p.window.append(shadowReplayEvent{
		docID:        meta.docID,
		keyID:        meta.keyID,
		promptTokens: max(meta.promptTokens, 1),
		pCost:        pEst,
		rCost:        rEst,
	})
}

// OnRemove removes an entry from active tracking (idempotent).
func (p *ShadowCachePolicy) OnRemove(_ int, requestID string) {
	p.mu.Lock()
	defer p.mu.Unlock()

	if meta, ok := p.entries[requestID]; ok {
		p.removeKeyRefLocked(meta.keyID, requestID)
		delete(p.entries, requestID)
	}
}

// UpdateIndex updates the slice index of an active entry after swap-remove compaction.
func (p *ShadowCachePolicy) UpdateIndex(requestID string, _, newIdx int) {
	p.mu.Lock()
	defer p.mu.Unlock()

	if meta, ok := p.entries[requestID]; ok {
		meta.entryIndex = newIdx
	}
}

// EvaluateCandidateSwap evaluates whether admitting (requestID, prefixKey) into a full
// semantic cache reduces total predicted GPU compute beyond the variance-scaled hysteresis
// threshold. Returns (victimIndex, true) when a swap should occur, or (-1, false) to reject
// admission and preserve the concentrated working set.
func (p *ShadowCachePolicy) EvaluateCandidateSwap(requestID, prefixKey string, promptTokens int) (int, bool) {
	return p.EvaluateCandidateSwapWithQuery(requestID, prefixKey, "", promptTokens)
}

// EvaluateCandidateSwapWithQuery evaluates counterfactual admission using (prefixKey, query)
// so distinct HTTP requestIDs for the same recurring question share one semantic window key.
func (p *ShadowCachePolicy) EvaluateCandidateSwapWithQuery(requestID, prefixKey, query string, promptTokens int) (int, bool) {
	p.mu.Lock()
	defer p.mu.Unlock()

	docID := shadowDocID(prefixKey, requestID)
	semKey := buildSemanticKey(requestID, prefixKey, query)
	keyID := hashShadowID(semKey)
	pEst, rEst := p.calibrator.estimatePR(promptTokens)
	p.window.append(shadowReplayEvent{
		docID:        docID,
		keyID:        keyID,
		promptTokens: max(promptTokens, 1),
		pCost:        pEst,
		rCost:        rEst,
	})

	if len(p.entries) == 0 {
		return -1, false
	}
	p.missCounter++
	if p.opts.EvalInterval > 1 && (p.missCounter%p.opts.EvalInterval != 0) {
		return -1, false
	}
	p.decisions++

	// If an identical semantic key is already active (e.g. concurrent duplicate fill),
	// replace its oldest copy cleanly without perturbing the rest of the working set.
	if dupIDs := p.keyToReqIDs[keyID]; len(dupIDs) > 0 {
		if meta, ok := p.entries[dupIDs[0]]; ok {
			p.swaps++
			return meta.entryIndex, true
		}
	}

	candFreq := p.window.keyCounts[keyID]
	hasStale := false
	hasDuplicateSlot := false
	for k, ids := range p.keyToReqIDs {
		if len(ids) > 1 {
			hasDuplicateSlot = true
		}
		if p.window.keyCounts[k] == 0 {
			hasStale = true
		}
	}
	if candFreq <= 1 && !hasStale && !hasDuplicateSlot {
		return -1, false
	}

	if p.calibrator.autoCalibrate && p.calibrator.hasCold && p.calibrator.hasWarm {
		p.window.repriceFromCalibrator(p.calibrator)
	}

	sortedKeys := make([]uint64, 0, len(p.keyToReqIDs))
	for k := range p.keyToReqIDs {
		sortedKeys = append(sortedKeys, k)
	}
	slices.Sort(sortedKeys)
	keyRefCounts := make([]int, len(sortedKeys))
	for i, k := range sortedKeys {
		keyRefCounts[i] = len(p.keyToReqIDs[k])
	}

	size := p.window.size
	startIdx := p.window.startIdx()
	if size == 0 || len(sortedKeys) == 0 {
		return -1, false
	}

	var baselineCost, bestCost float64
	var bestVictimKey uint64
	hasBestVictim := false

	if p.opts.SampleK > 0 && len(sortedKeys) > p.opts.SampleK {
		chosenKeys := p.selectSampledCandidatesLocked(sortedKeys, p.opts.SampleK)
		candSlots := make([]int, len(chosenKeys))
		for i, ck := range chosenKeys {
			pos, _ := slices.BinarySearch(sortedKeys, ck)
			candSlots[i] = pos
		}
		base, costs := evaluateSampledRingWithRefs(
			&p.scratch,
			p.window.docs, p.window.keys, p.window.pCosts, p.window.rCosts,
			startIdx, size, sortedKeys, keyRefCounts, candSlots, keyID, p.opts.PrefixCap,
		)
		baselineCost = base
		bestPos := 0
		bestCost = costs[0]
		for i := 1; i < len(costs); i++ {
			if costs[i] < bestCost {
				bestCost = costs[i]
				bestPos = i
			}
		}
		if bestCost < baselineCost {
			bestVictimKey = chosenKeys[bestPos]
			hasBestVictim = true
		}
	} else {
		base, fullCosts := evaluateFullRingWithRefs(
			&p.scratch,
			p.window.docs, p.window.keys, p.window.pCosts, p.window.rCosts,
			startIdx, size, sortedKeys, keyRefCounts, keyID, p.opts.PrefixCap,
		)
		baselineCost = base
		bestPos := 0
		bestCost = fullCosts[0]
		for i := 1; i < len(fullCosts); i++ {
			if fullCosts[i] < bestCost {
				bestCost = fullCosts[i]
				bestPos = i
			}
		}
		if bestCost < baselineCost {
			bestVictimKey = sortedKeys[bestPos]
			hasBestVictim = true
		}
	}

	meanP := p.window.meanP()
	denom := math.Max(1.0, 32.0*float64(len(sortedKeys)))
	threshold := p.opts.MarginPMult * meanP * math.Sqrt(float64(size)/denom)
	if !hasBestVictim || (baselineCost-bestCost) <= threshold {
		return -1, false
	}

	if p.opts.RequireRecentNonHarm {
		minRecent := p.opts.WindowSize / 2
		if minRecent < 64 {
			minRecent = 64
		}
		if minRecent > 256 {
			minRecent = 256
		}
		if size >= minRecent {
			half := size / 2
			warmupLen := size - half
			victimStillResident := len(p.keyToReqIDs[bestVictimKey]) > 1
			nextKeys := make([]uint64, 0, len(sortedKeys)+1)
			for _, k := range sortedKeys {
				if k != bestVictimKey || victimStillResident {
					nextKeys = append(nextKeys, k)
				}
			}
			nextKeys = append(nextKeys, keyID)
			baseRecent := evalCacheSetRingWarmed(
				p.window.docs, p.window.keys, p.window.pCosts, p.window.rCosts,
				startIdx, warmupLen, half, sortedKeys, p.opts.PrefixCap,
			)
			candRecent := evalCacheSetRingWarmed(
				p.window.docs, p.window.keys, p.window.pCosts, p.window.rCosts,
				startIdx, warmupLen, half, nextKeys, p.opts.PrefixCap,
			)
			if candRecent > baseRecent {
				return -1, false
			}
		}
	}

	victimIDs := p.keyToReqIDs[bestVictimKey]
	if len(victimIDs) == 0 {
		return -1, false
	}
	victimMeta, ok := p.entries[victimIDs[0]]
	if !ok {
		return -1, false
	}
	p.swaps++
	return victimMeta.entryIndex, true
}

func (p *ShadowCachePolicy) selectSampledCandidatesLocked(sortedKeys []uint64, sampleK int) []uint64 {
	type docGroup struct {
		docID uint64
		keys  []uint64
		freq  int
	}
	byDoc := make(map[uint64]*docGroup)
	for _, k := range sortedKeys {
		ids := p.keyToReqIDs[k]
		if len(ids) == 0 {
			continue
		}
		meta, ok := p.entries[ids[0]]
		if !ok {
			continue
		}
		g, ok := byDoc[meta.docID]
		if !ok {
			g = &docGroup{docID: meta.docID}
			byDoc[meta.docID] = g
		}
		g.keys = append(g.keys, k)
		g.freq += p.window.keyCounts[k]
	}

	groups := make([]*docGroup, 0, len(byDoc))
	for _, g := range byDoc {
		groups = append(groups, g)
	}
	sort.Slice(groups, func(i, j int) bool {
		if len(groups[i].keys) != len(groups[j].keys) {
			return len(groups[i].keys) < len(groups[j].keys)
		}
		if groups[i].freq != groups[j].freq {
			return groups[i].freq < groups[j].freq
		}
		return groups[i].docID < groups[j].docID
	})

	chosen := make([]uint64, 0, sampleK)
	chosenSet := make(map[uint64]bool, sampleK)
	halfBudget := sampleK / 2
	if halfBudget < 1 {
		halfBudget = 1
	}
	for _, g := range groups {
		if len(chosen) >= halfBudget {
			break
		}
		coldest := g.keys[0]
		coldFreq := p.window.keyCounts[coldest]
		for _, k := range g.keys[1:] {
			f := p.window.keyCounts[k]
			if f < coldFreq || (f == coldFreq && k < coldest) {
				coldest = k
				coldFreq = f
			}
		}
		chosen = append(chosen, coldest)
		chosenSet[coldest] = true
	}

	if len(chosen) < sampleK {
		rest := make([]uint64, 0, len(sortedKeys)-len(chosen))
		for _, k := range sortedKeys {
			if !chosenSet[k] {
				rest = append(rest, k)
			}
		}
		sort.Slice(rest, func(i, j int) bool {
			fi, fj := p.window.keyCounts[rest[i]], p.window.keyCounts[rest[j]]
			if fi != fj {
				return fi < fj
			}
			return rest[i] < rest[j]
		})
		need := sampleK - len(chosen)
		if need > len(rest) {
			need = len(rest)
		}
		chosen = append(chosen, rest[:need]...)
	}
	return chosen
}

func (p *ShadowCachePolicy) selectColdestSplinterLocked() *shadowEntryMeta {
	if len(p.entries) == 0 {
		return nil
	}
	docSlots := make(map[uint64]int)
	for _, m := range p.entries {
		docSlots[m.docID]++
	}
	var best *shadowEntryMeta
	bestSlots := math.MaxInt
	bestFreq := math.MaxInt
	for _, m := range p.entries {
		ds := docSlots[m.docID]
		f := p.window.keyCounts[m.keyID]
		if best == nil ||
			ds < bestSlots ||
			(ds == bestSlots && f < bestFreq) ||
			(ds == bestSlots && f == bestFreq && m.insertSeq < best.insertSeq) {
			best = m
			bestSlots = ds
			bestFreq = f
		}
	}
	return best
}

// SelectVictim implements EvictionPolicy.
func (p *ShadowCachePolicy) SelectVictim(entries []CacheEntry) int {
	p.mu.RLock()
	defer p.mu.RUnlock()

	if best := p.selectColdestSplinterLocked(); best != nil {
		return best.entryIndex
	}
	return selectLeastFrequentlyUsed(entries)
}

// Evict implements OptimizedEvictionPolicy for forced capacity eviction.
func (p *ShadowCachePolicy) Evict() int {
	p.mu.Lock()
	defer p.mu.Unlock()

	best := p.selectColdestSplinterLocked()
	if best == nil {
		return -1
	}
	p.removeKeyRefLocked(best.keyID, best.requestID)
	delete(p.entries, best.requestID)
	return best.entryIndex
}

// DocConcentrationHHI returns the Herfindahl-Hirschman Index of cached entries across documents.
func (p *ShadowCachePolicy) DocConcentrationHHI() float64 {
	p.mu.RLock()
	defer p.mu.RUnlock()

	total := len(p.entries)
	if total == 0 {
		return 0
	}
	counts := make(map[uint64]int)
	for _, m := range p.entries {
		counts[m.docID]++
	}
	hhi := 0.0
	ft := float64(total)
	for _, c := range counts {
		share := float64(c) / ft
		hhi += share * share
	}
	return hhi
}

func writeFramedString(h hash.Hash, tag, val string) {
	var hdr [48]byte
	b := strconv.AppendInt(hdr[:0], int64(len(tag)), 10)
	b = append(b, ':')
	b = strconv.AppendInt(b, int64(len(val)), 10)
	b = append(b, ':')
	_, _ = h.Write(b)
	_, _ = h.Write([]byte(tag))
	_, _ = h.Write([]byte(val))
}

func writeFramedBytes(h hash.Hash, tag string, val []byte) {
	var hdr [48]byte
	b := strconv.AppendInt(hdr[:0], int64(len(tag)), 10)
	b = append(b, ':')
	b = strconv.AppendInt(b, int64(len(val)), 10)
	b = append(b, ':')
	_, _ = h.Write(b)
	_, _ = h.Write([]byte(tag))
	_, _ = h.Write(val)
}

func writeFramedContent(h hash.Hash, block llmprotocol.Content) {
	writeFramedString(h, "ck", string(block.Kind))
	if block.Kind == llmprotocol.ContentText &&
		block.ToolCall == nil &&
		block.ToolResult == nil &&
		block.GeneratedImage == nil &&
		block.ReasoningDetail == nil &&
		len(block.Raw) == 0 &&
		block.MediaType == "" &&
		block.URL == "" &&
		block.Data == "" &&
		block.FileID == "" &&
		block.Filename == "" &&
		block.ToolReference == "" {
		writeFramedString(h, "tx", block.Text)
		return
	}
	if raw, err := json.Marshal(block); err == nil {
		writeFramedBytes(h, "cb", raw)
	} else {
		writeFramedString(h, "tx", block.Text)
	}
}

func isNonNullJSON(raw json.RawMessage) bool {
	trimmed := strings.TrimSpace(string(raw))
	return len(trimmed) > 0 && trimmed != "null"
}

// extractPrefixKey derives a partition-scoped, length-framed document/prefix
// fingerprint from either a normalized llmprotocol.Request (used by
// semantic-router's extproc cache path) or a raw OpenAI/Anthropic/Responses
// JSON request payload. When no reusable prefix is detected, it returns
// "nopfx:<model>" so ShadowCache isolates semantic keys by partition without
// synthesizing false model-wide KV prefix hits.
func extractPrefixKey(model string, requestBody []byte) (string, int) {
	promptTokens := len(requestBody) / 4
	if promptTokens < 1 {
		promptTokens = 1
	}
	noPrefixKey := "nopfx:" + model
	if len(requestBody) == 0 {
		return noPrefixKey, promptTokens
	}

	// Inspect exact top-level JSON keys first so permissive case-insensitive
	// struct unmarshalling into llmprotocol.Request never swallows raw wire
	// payloads (e.g. Anthropic JSON with lowercase "system" + structured "messages").
	var top map[string]json.RawMessage
	if err := json.Unmarshal(requestBody, &top); err != nil {
		return noPrefixKey, promptTokens
	}

	_, hasRawSystem := top["system"]
	_, hasProtoInst := top["Instructions"]
	_, hasProtoMsgs := top["Messages"]
	_, hasProtoTools := top["Tools"]

	// 1. Normalized llmprotocol.Request (PascalCase top-level JSON keys, no raw "system").
	if !hasRawSystem && (hasProtoInst || hasProtoMsgs || hasProtoTools) {
		var protoReq llmprotocol.Request
		if err := json.Unmarshal(requestBody, &protoReq); err == nil &&
			(len(protoReq.Instructions) > 0 || len(protoReq.Messages) > 0 || len(protoReq.Tools) > 0) {
			h := sha256.New()
			writeFramedString(h, "ns", model)
			hasPrefix := false
			for _, inst := range protoReq.Instructions {
				hasPrefix = true
				writeFramedString(h, "ir", string(inst.Role))
				writeFramedString(h, "in", inst.Name)
				for _, block := range inst.Content {
					writeFramedContent(h, block)
				}
			}
			for _, tool := range protoReq.Tools {
				hasPrefix = true
				writeFramedString(h, "tk", string(tool.Kind))
				writeFramedString(h, "tn", tool.Name)
				writeFramedString(h, "td", tool.Description)
				if isNonNullJSON(tool.InputSchema) {
					writeFramedBytes(h, "ts", tool.InputSchema)
				}
				if isNonNullJSON(tool.Raw) {
					writeFramedBytes(h, "tr", tool.Raw)
				}
			}
			if len(protoReq.Messages) >= 2 {
				for i := 0; i < len(protoReq.Messages)-1; i++ {
					hasPrefix = true
					msg := protoReq.Messages[i]
					writeFramedString(h, "mr", string(msg.Role))
					writeFramedString(h, "mn", msg.Name)
					for _, block := range msg.Content {
						writeFramedContent(h, block)
					}
				}
			}
			if hasPrefix {
				sum := h.Sum(nil)
				return "pfx:" + hex.EncodeToString(sum[:12]), promptTokens
			}
			return noPrefixKey, promptTokens
		}
	}

	// 2. Raw OpenAI / Anthropic / Responses wire JSON.
	var payload struct {
		System       json.RawMessage `json:"system"`
		Instructions json.RawMessage `json:"instructions"`
		Tools        json.RawMessage `json:"tools"`
		Messages     []struct {
			Role    string          `json:"role"`
			Name    string          `json:"name"`
			Content json.RawMessage `json:"content"`
		} `json:"messages"`
		Prompt string `json:"prompt"`
	}
	if err := json.Unmarshal(requestBody, &payload); err != nil {
		return noPrefixKey, promptTokens
	}
	h := sha256.New()
	writeFramedString(h, "ns", model)
	hasPrefix := false
	if isNonNullJSON(payload.System) {
		hasPrefix = true
		writeFramedBytes(h, "sys", payload.System)
	}
	if isNonNullJSON(payload.Instructions) {
		hasPrefix = true
		writeFramedBytes(h, "inst", payload.Instructions)
	}
	if isNonNullJSON(payload.Tools) {
		hasPrefix = true
		writeFramedBytes(h, "tools", payload.Tools)
	}
	if len(payload.Messages) >= 2 {
		for i := 0; i < len(payload.Messages)-1; i++ {
			hasPrefix = true
			writeFramedString(h, "mr", payload.Messages[i].Role)
			writeFramedString(h, "mn", payload.Messages[i].Name)
			writeFramedBytes(h, "mc", payload.Messages[i].Content)
		}
	} else if len(payload.Prompt) > 0 {
		cut := strings.LastIndex(payload.Prompt, "\nQuestion:")
		if cut > 0 {
			hasPrefix = true
			writeFramedString(h, "pr", payload.Prompt[:cut])
		}
	}
	if !hasPrefix {
		return noPrefixKey, promptTokens
	}
	sum := h.Sum(nil)
	return "pfx:" + hex.EncodeToString(sum[:12]), promptTokens
}
