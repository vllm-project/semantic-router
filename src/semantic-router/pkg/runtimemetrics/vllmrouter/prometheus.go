package vllmrouter

import (
	"bufio"
	"bytes"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"
)

// promSample is one parsed Prometheus text exposition metric line.
type promSample struct {
	Name   string
	Labels map[string]string
	Value  float64
}

// parsePrometheusText parses standard Prometheus text exposition format (0.0.4)
// without external parser dependencies, ignoring comments and timestamps while
// rejecting malformed numeric samples.
func parsePrometheusText(body []byte) ([]promSample, error) {
	scanner := bufio.NewScanner(bytes.NewReader(body))
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)

	var samples []promSample
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		sample, err := parsePrometheusLine(line)
		if err != nil {
			return nil, err
		}
		if math.IsNaN(sample.Value) {
			continue
		}
		samples = append(samples, sample)
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("read prometheus text exposition: %w", err)
	}
	return samples, nil
}

func parsePrometheusLine(line string) (promSample, error) {
	var name string
	var labels map[string]string
	var rest string

	braceOpen := strings.IndexByte(line, '{')
	spaceIdx := strings.IndexAny(line, " \t")
	if braceOpen != -1 && (spaceIdx == -1 || braceOpen < spaceIdx) {
		name = strings.TrimSpace(line[:braceOpen])
		braceClose := findClosingBrace(line, braceOpen)
		if braceClose == -1 {
			return promSample{}, fmt.Errorf("unclosed label brace in prometheus sample")
		}
		labelBlock := line[braceOpen+1 : braceClose]
		parsedLabels, err := parsePrometheusLabels(labelBlock)
		if err != nil {
			return promSample{}, err
		}
		labels = parsedLabels
		rest = strings.TrimSpace(line[braceClose+1:])
	} else {
		if spaceIdx == -1 {
			return promSample{}, fmt.Errorf("missing value in prometheus sample")
		}
		name = strings.TrimSpace(line[:spaceIdx])
		rest = strings.TrimSpace(line[spaceIdx+1:])
	}

	if name == "" {
		return promSample{}, fmt.Errorf("empty metric name in prometheus sample")
	}

	fields := strings.Fields(rest)
	if len(fields) == 0 {
		return promSample{}, fmt.Errorf("missing numeric value in prometheus sample %q", name)
	}
	val, err := strconv.ParseFloat(fields[0], 64)
	if err != nil {
		return promSample{}, fmt.Errorf("invalid numeric value in prometheus sample %q: %w", name, err)
	}
	return promSample{
		Name:   name,
		Labels: labels,
		Value:  val,
	}, nil
}

func findClosingBrace(s string, openIdx int) int {
	inQuotes := false
	escaped := false
	for i := openIdx + 1; i < len(s); i++ {
		ch := s[i]
		if escaped {
			escaped = false
			continue
		}
		if ch == '\\' && inQuotes {
			escaped = true
			continue
		}
		if ch == '"' {
			inQuotes = !inQuotes
			continue
		}
		if ch == '}' && !inQuotes {
			return i
		}
	}
	return -1
}

func parsePrometheusLabels(raw string) (map[string]string, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return nil, nil
	}
	out := make(map[string]string)
	i := 0
	for i < len(trimmed) {
		for i < len(trimmed) && (trimmed[i] == ',' || trimmed[i] == ' ' || trimmed[i] == '\t') {
			i++
		}
		if i >= len(trimmed) {
			break
		}
		eq := strings.IndexByte(trimmed[i:], '=')
		if eq <= 0 {
			return nil, fmt.Errorf("invalid label assignment in prometheus sample")
		}
		key := strings.TrimSpace(trimmed[i : i+eq])
		i += eq + 1
		for i < len(trimmed) && (trimmed[i] == ' ' || trimmed[i] == '\t') {
			i++
		}
		if i >= len(trimmed) || trimmed[i] != '"' {
			return nil, fmt.Errorf("unquoted label value for key %q", key)
		}
		i++ // skip opening quote
		var valBuf strings.Builder
		escaped := false
		closed := false
		for i < len(trimmed) {
			ch := trimmed[i]
			i++
			if escaped {
				switch ch {
				case 'n':
					valBuf.WriteByte('\n')
				case '"', '\\':
					valBuf.WriteByte(ch)
				default:
					valBuf.WriteByte(ch)
				}
				escaped = false
				continue
			}
			if ch == '\\' {
				escaped = true
				continue
			}
			if ch == '"' {
				closed = true
				break
			}
			valBuf.WriteByte(ch)
		}
		if !closed {
			return nil, fmt.Errorf("unterminated label value for key %q", key)
		}
		out[key] = valBuf.String()
	}
	return out, nil
}

// histBucket holds one cumulative bucket (le -> cumulative count).
type histBucket struct {
	upperBound float64
	count      float64
}

type rawHistogram struct {
	buckets map[float64]float64
	sum     float64
	count   float64
	hasSum  bool
	hasCnt  bool
}

type counterSnapshot struct {
	observedAt time.Time
	counters   map[string]float64
	histograms map[string]rawHistogram
}

// prometheusStateTracker tracks cumulative counter and histogram snapshots per
// scraped endpoint so rate deltas and exact delta-histogram quantiles survive
// across scrapes and detect counter resets cleanly.
type prometheusStateTracker struct {
	mu        sync.Mutex
	endpoints map[string]counterSnapshot
}

func newPrometheusStateTracker() *prometheusStateTracker {
	return &prometheusStateTracker{
		endpoints: make(map[string]counterSnapshot),
	}
}

type decodedPrometheusScrape struct {
	Fleet   runtimemetrics.RouterPrometheusEvidence
	ByModel map[string]runtimemetrics.RouterPrometheusEvidence
	Workers map[string]runtimemetrics.WorkerEvidence
	Resets  int
}

func (t *prometheusStateTracker) evaluateRouterScrape(
	endpoint string,
	samples []promSample,
	observedAt time.Time,
) decodedPrometheusScrape {
	if t == nil {
		t = newPrometheusStateTracker()
	}
	t.mu.Lock()
	defer t.mu.Unlock()

	prev, hasPrev := t.endpoints[endpoint]
	dt := 0.0
	if hasPrev && observedAt.After(prev.observedAt) {
		dt = observedAt.Sub(prev.observedAt).Seconds()
	}

	currentCounters := make(map[string]float64)
	currentHistograms := make(map[string]rawHistogram)

	// Per-model and fleet-wide accumulators.
	type modelAcc struct {
		activeRequests    float64
		hasActive         bool
		queuedRequests    float64
		hasQueued         bool
		reqCountKey       []string
		failCountKey      []string
		timeoutCountKey   []string
		retryCountKey     []string
		cbCountKey        []string
		promptTokKey      []string
		genTokKey         []string
		cacheHitsKey      []string
		cacheQueriesKey   []string
		cacheHitGauge     *float64
		policyCounts      map[string]float64
		ttftHistKey       string
		tpotHistKey       string
		e2eHistKey        string
		queueHistKey      string
		upstreamHistKey   string
	}

	fleetAcc := &modelAcc{policyCounts: make(map[string]float64)}
	modelAccs := make(map[string]*modelAcc)
	getModelAcc := func(model string) *modelAcc {
		if model == "" {
			return fleetAcc
		}
		if acc, ok := modelAccs[model]; ok {
			return acc
		}
		acc := &modelAcc{policyCounts: make(map[string]float64)}
		modelAccs[model] = acc
		return acc
	}

	workerGaugeKV := make(map[string]float64)
	workerGaugeRun := make(map[string]uint64)
	workerGaugeWait := make(map[string]uint64)
	workerModelMap := make(map[string]string)

	for _, s := range samples {
		model := extractModelLabel(s.Labels)
		worker := extractWorkerLabel(s.Labels)
		if worker != "" && model != "" {
			workerModelMap[worker] = model
		}
		lowerName := strings.ToLower(s.Name)

		// Check if histogram family (_bucket, _sum, _count).
		if baseName, kind, ok := splitHistogramSuffix(lowerName); ok {
			hKey := baseName + "|" + model
			h := currentHistograms[hKey]
			if h.buckets == nil {
				h.buckets = make(map[float64]float64)
			}
			switch kind {
			case "bucket":
				leStr := s.Labels["le"]
				if leStr != "" && leStr != "+Inf" && leStr != "Inf" {
					if le, err := strconv.ParseFloat(leStr, 64); err == nil && !math.IsNaN(le) && le >= 0 {
						h.buckets[le] += s.Value
					}
				} else if leStr == "+Inf" || leStr == "Inf" {
					h.buckets[math.Inf(1)] += s.Value
				}
			case "sum":
				if s.Value >= 0 && !math.IsInf(s.Value, 0) {
					h.sum += s.Value
					h.hasSum = true
				}
			case "count":
				if s.Value >= 0 && !math.IsInf(s.Value, 0) {
					h.count += s.Value
					h.hasCnt = true
				}
			}
			currentHistograms[hKey] = h

			// Also aggregate into fleet-wide histogram when model != "".
			if model != "" {
				fKey := baseName + "|"
				fh := currentHistograms[fKey]
				if fh.buckets == nil {
					fh.buckets = make(map[float64]float64)
				}
				switch kind {
				case "bucket":
					leStr := s.Labels["le"]
					if leStr != "" && leStr != "+Inf" && leStr != "Inf" {
						if le, err := strconv.ParseFloat(leStr, 64); err == nil && !math.IsNaN(le) && le >= 0 {
							fh.buckets[le] += s.Value
						}
					} else if leStr == "+Inf" || leStr == "Inf" {
						fh.buckets[math.Inf(1)] += s.Value
					}
				case "sum":
					if s.Value >= 0 && !math.IsInf(s.Value, 0) {
						fh.sum += s.Value
						fh.hasSum = true
					}
				case "count":
					if s.Value >= 0 && !math.IsInf(s.Value, 0) {
						fh.count += s.Value
						fh.hasCnt = true
					}
				}
				currentHistograms[fKey] = fh
			}

			accTarget := getModelAcc(model)
			assignHistKey := func(target *modelAcc, key string) {
				switch classifyHistogramName(baseName) {
				case "ttft":
					target.ttftHistKey = key
				case "tpot":
					target.tpotHistKey = key
				case "queue":
					target.queueHistKey = key
				case "upstream":
					target.upstreamHistKey = key
				case "e2e":
					target.e2eHistKey = key
				}
			}
			assignHistKey(accTarget, hKey)
			if model != "" {
				assignHistKey(fleetAcc, baseName+"|")
			}
			continue
		}

		// Gauges vs Counters classification.
		acc := getModelAcc(model)
		assignCounter := func(target *modelAcc, cKey string) {
			if pol := strings.TrimSpace(s.Labels["policy"]); pol != "" && strings.Contains(lowerName, "request") {
				target.policyCounts[pol] += s.Value
			}
			status := strings.ToLower(strings.TrimSpace(s.Labels["status"]))
			reason := strings.ToLower(strings.TrimSpace(s.Labels["reason"]))
			errType := strings.ToLower(strings.TrimSpace(s.Labels["error"]))
			switch {
			case strings.Contains(lowerName, "circuit_breaker") || strings.Contains(lowerName, "circuit_break"):
				target.cbCountKey = appendUniqueKey(target.cbCountKey, cKey)
			case strings.Contains(lowerName, "retry") || strings.Contains(lowerName, "retries"):
				target.retryCountKey = appendUniqueKey(target.retryCountKey, cKey)
			case strings.Contains(lowerName, "timeout") || status == "timeout" || reason == "timeout" || errType == "timeout":
				target.timeoutCountKey = appendUniqueKey(target.timeoutCountKey, cKey)
				target.failCountKey = appendUniqueKey(target.failCountKey, cKey)
			case strings.Contains(lowerName, "error") || strings.Contains(lowerName, "fail") ||
				status == "error" || status == "failed" || strings.HasPrefix(status, "5"):
				target.failCountKey = appendUniqueKey(target.failCountKey, cKey)
			case strings.Contains(lowerName, "prefix_cache_hits") || strings.Contains(lowerName, "cache_hits"):
				target.cacheHitsKey = appendUniqueKey(target.cacheHitsKey, cKey)
			case strings.Contains(lowerName, "prefix_cache_queries") || strings.Contains(lowerName, "cache_queries"):
				target.cacheQueriesKey = appendUniqueKey(target.cacheQueriesKey, cKey)
			case strings.Contains(lowerName, "prompt_tokens"):
				target.promptTokKey = appendUniqueKey(target.promptTokKey, cKey)
			case strings.Contains(lowerName, "generation_tokens") || strings.Contains(lowerName, "completion_tokens"):
				target.genTokKey = appendUniqueKey(target.genTokKey, cKey)
			case strings.Contains(lowerName, "request") && strings.HasSuffix(lowerName, "_total"):
				target.reqCountKey = appendUniqueKey(target.reqCountKey, cKey)
			}
		}
		switch {
		case isActiveRequestsGauge(lowerName):
			if s.Value >= 0 && !math.IsInf(s.Value, 0) {
				acc.activeRequests += s.Value
				acc.hasActive = true
				if model != "" {
					fleetAcc.activeRequests += s.Value
					fleetAcc.hasActive = true
				}
				if worker != "" {
					workerGaugeRun[worker] += uint64(math.Round(s.Value))
				}
			}
		case isQueuedRequestsGauge(lowerName):
			if s.Value >= 0 && !math.IsInf(s.Value, 0) {
				acc.queuedRequests += s.Value
				acc.hasQueued = true
				if model != "" {
					fleetAcc.queuedRequests += s.Value
					fleetAcc.hasQueued = true
				}
				if worker != "" {
					workerGaugeWait[worker] += uint64(math.Round(s.Value))
				}
			}
		case isKVCacheGauge(lowerName):
			ratio := s.Value
			if ratio > 1.0 && ratio <= 100.0 {
				ratio /= 100.0
			}
			if ratio >= 0 && ratio <= 1.0 && worker != "" {
				workerGaugeKV[worker] = ratio
			}
		case isPrefixCacheHitRatioGauge(lowerName):
			ratio := s.Value
			if ratio > 1.0 && ratio <= 100.0 {
				ratio /= 100.0
			}
			if ratio >= 0 && ratio <= 1.0 {
				v := ratio
				acc.cacheHitGauge = &v
				if model != "" {
					fv := ratio
					fleetAcc.cacheHitGauge = &fv
				}
			}
		default:
			if s.Value < 0 || math.IsInf(s.Value, 0) {
				continue
			}
			cKey := lowerName + "|" + model + "|" + formatSortedLabels(s.Labels)
			currentCounters[cKey] += s.Value
			assignCounter(acc, cKey)
			if model != "" {
				fKey := lowerName + "||" + formatSortedLabels(s.Labels)
				currentCounters[fKey] += s.Value
				assignCounter(fleetAcc, fKey)
			}
		}
	}

	resets := 0
	computeRate := func(keys []string) (*float64, bool) {
		if len(keys) == 0 || !hasPrev || dt <= 0 {
			return nil, false
		}
		var totalDelta float64
		var validAny bool
		var sawReset bool
		for _, k := range keys {
			curVal := currentCounters[k]
			prevVal, ok := prev.counters[k]
			if !ok {
				continue
			}
			if curVal < prevVal {
				sawReset = true
				resets++
				continue
			}
			totalDelta += (curVal - prevVal)
			validAny = true
		}
		if !validAny {
			return nil, sawReset
		}
		rate := totalDelta / dt
		return &rate, sawReset
	}

	computeCacheRatio := func(acc *modelAcc) *float64 {
		if acc.cacheHitGauge != nil {
			return cloneFloat(acc.cacheHitGauge)
		}
		if len(acc.cacheHitsKey) == 0 || len(acc.cacheQueriesKey) == 0 {
			return nil
		}
		var hits, queries float64
		if hasPrev && dt > 0 {
			for _, k := range acc.cacheHitsKey {
				if cur, prevVal := currentCounters[k], prev.counters[k]; cur >= prevVal {
					hits += (cur - prevVal)
				}
			}
			for _, k := range acc.cacheQueriesKey {
				if cur, prevVal := currentCounters[k], prev.counters[k]; cur >= prevVal {
					queries += (cur - prevVal)
				}
			}
		}
		if queries <= 0 {
			for _, k := range acc.cacheHitsKey {
				hits += currentCounters[k]
			}
			for _, k := range acc.cacheQueriesKey {
				queries += currentCounters[k]
			}
		}
		if queries <= 0 {
			return nil
		}
		ratio := math.Min(math.Max(hits/queries, 0), 1)
		return &ratio
	}

	buildEvidence := func(acc *modelAcc) runtimemetrics.RouterPrometheusEvidence {
		prov := runtimemetrics.FieldProvenance{
			Source:     runtimemetrics.ProvenanceRouterPrometheus,
			State:      runtimemetrics.SupportAvailable,
			ObservedAt: &observedAt,
		}
		ev := runtimemetrics.RouterPrometheusEvidence{
			Provenance: prov,
		}
		if acc.hasActive {
			v := acc.activeRequests
			ev.ActiveRequests = &v
		}
		if acc.hasQueued {
			v := acc.queuedRequests
			ev.QueuedRequests = &v
		}
		var rReset bool
		ev.RequestRate, rReset = computeRate(acc.reqCountKey)
		if rReset {
			ev.CounterResetDetected = true
		}
		if rate, rst := computeRate(acc.failCountKey); rate != nil || rst {
			ev.FailureRate = rate
			ev.CounterResetDetected = ev.CounterResetDetected || rst
		}
		if rate, rst := computeRate(acc.timeoutCountKey); rate != nil || rst {
			ev.TimeoutRate = rate
			ev.CounterResetDetected = ev.CounterResetDetected || rst
		}
		if rate, rst := computeRate(acc.retryCountKey); rate != nil || rst {
			ev.RetryRate = rate
			ev.CounterResetDetected = ev.CounterResetDetected || rst
		}
		if rate, rst := computeRate(acc.cbCountKey); rate != nil || rst {
			ev.CircuitBreakRate = rate
			ev.CounterResetDetected = ev.CounterResetDetected || rst
		}
		if rate, rst := computeRate(acc.promptTokKey); rate != nil || rst {
			ev.PromptTokenRate = rate
			ev.CounterResetDetected = ev.CounterResetDetected || rst
		}
		if rate, rst := computeRate(acc.genTokKey); rate != nil || rst {
			ev.CompletionTokenRate = rate
			ev.CounterResetDetected = ev.CounterResetDetected || rst
		}
		ev.CacheHitRatio = computeCacheRatio(acc)
		if len(acc.policyCounts) > 0 {
			var total float64
			for _, cnt := range acc.policyCounts {
				total += cnt
			}
			if total > 0 {
				ev.PolicyDistribution = make(map[string]float64, len(acc.policyCounts))
				for pol, cnt := range acc.policyCounts {
					ev.PolicyDistribution[pol] = cnt / total
				}
			}
		}

		ev.TTFTSeconds, rReset = summarizeHistogramDelta(acc.ttftHistKey, currentHistograms, prev.histograms, hasPrev, dt)
		if rReset {
			ev.CounterResetDetected = true
			resets++
		}
		ev.TPOTSeconds, rReset = summarizeHistogramDelta(acc.tpotHistKey, currentHistograms, prev.histograms, hasPrev, dt)
		if rReset {
			ev.CounterResetDetected = true
			resets++
		}
		ev.E2ESeconds, rReset = summarizeHistogramDelta(acc.e2eHistKey, currentHistograms, prev.histograms, hasPrev, dt)
		if rReset {
			ev.CounterResetDetected = true
			resets++
		}
		ev.QueueWaitSeconds, rReset = summarizeHistogramDelta(acc.queueHistKey, currentHistograms, prev.histograms, hasPrev, dt)
		if rReset {
			ev.CounterResetDetected = true
			resets++
		}
		ev.UpstreamSeconds, rReset = summarizeHistogramDelta(acc.upstreamHistKey, currentHistograms, prev.histograms, hasPrev, dt)
		if rReset {
			ev.CounterResetDetected = true
			resets++
		}
		return ev
	}

	out := decodedPrometheusScrape{
		Fleet:   buildEvidence(fleetAcc),
		ByModel: make(map[string]runtimemetrics.RouterPrometheusEvidence, len(modelAccs)),
		Workers: make(map[string]runtimemetrics.WorkerEvidence),
	}
	for model, acc := range modelAccs {
		out.ByModel[model] = buildEvidence(acc)
	}

	for worker, kv := range workerGaugeKV {
		w := out.Workers[worker]
		w.URL = worker
		w.WorkerID = worker
		w.ModelID = workerModelMap[worker]
		v := kv
		w.KVCacheUsageRatio = &v
		w.Provenance = runtimemetrics.FieldProvenance{
			Source:     runtimemetrics.ProvenanceRouterPrometheus,
			State:      runtimemetrics.SupportAvailable,
			ObservedAt: &observedAt,
		}
		out.Workers[worker] = w
	}
	for worker, run := range workerGaugeRun {
		w := out.Workers[worker]
		w.URL = worker
		w.WorkerID = worker
		if w.ModelID == "" {
			w.ModelID = workerModelMap[worker]
		}
		v := run
		w.RunningRequests = &v
		w.Provenance = runtimemetrics.FieldProvenance{
			Source:     runtimemetrics.ProvenanceRouterPrometheus,
			State:      runtimemetrics.SupportAvailable,
			ObservedAt: &observedAt,
		}
		out.Workers[worker] = w
	}
	for worker, wait := range workerGaugeWait {
		w := out.Workers[worker]
		w.URL = worker
		w.WorkerID = worker
		if w.ModelID == "" {
			w.ModelID = workerModelMap[worker]
		}
		v := wait
		w.WaitingRequests = &v
		w.Provenance = runtimemetrics.FieldProvenance{
			Source:     runtimemetrics.ProvenanceRouterPrometheus,
			State:      runtimemetrics.SupportAvailable,
			ObservedAt: &observedAt,
		}
		out.Workers[worker] = w
	}

	out.Resets = resets
	t.endpoints[endpoint] = counterSnapshot{
		observedAt: observedAt,
		counters:   currentCounters,
		histograms: currentHistograms,
	}
	return out
}

func summarizeHistogramDelta(
	key string,
	current map[string]rawHistogram,
	prev map[string]rawHistogram,
	hasPrev bool,
	dt float64,
) (*runtimemetrics.HistogramSummary, bool) {
	if key == "" {
		return nil, false
	}
	curH, ok := current[key]
	if !ok || len(curH.buckets) == 0 {
		return nil, false
	}

	activeBuckets := curH.buckets
	activeSum := curH.sum
	activeCount := curH.count
	var counterReset bool
	var sampleRate *float64

	if hasPrev {
		if prevH, prevOK := prev[key]; prevOK {
			if curH.hasCnt && prevH.hasCnt && curH.count < prevH.count {
				counterReset = true
			} else {
				deltaBuckets := make(map[float64]float64, len(curH.buckets))
				for le, curVal := range curH.buckets {
					prevVal := prevH.buckets[le]
					if curVal < prevVal {
						counterReset = true
						break
					}
					deltaBuckets[le] = curVal - prevVal
				}
				if !counterReset {
					deltaCnt := curH.count - prevH.count
					deltaSum := curH.sum - prevH.sum
					if deltaCnt > 0 {
						activeBuckets = deltaBuckets
						activeCount = deltaCnt
						activeSum = math.Max(deltaSum, 0)
						if dt > 0 {
							r := deltaCnt / dt
							sampleRate = &r
						}
					}
				}
			}
		}
	}

	buckets := make([]histBucket, 0, len(activeBuckets))
	var maxBucketCount float64
	for le, cnt := range activeBuckets {
		if cnt > maxBucketCount {
			maxBucketCount = cnt
		}
		if !math.IsInf(le, 1) {
			buckets = append(buckets, histBucket{upperBound: le, count: cnt})
		}
	}
	if !curH.hasCnt || activeCount < maxBucketCount {
		activeCount = maxBucketCount
	}
	if activeCount <= 0 || len(buckets) == 0 {
		if counterReset {
			return &runtimemetrics.HistogramSummary{CounterReset: true}, true
		}
		return nil, false
	}

	slices.SortFunc(buckets, func(a, b histBucket) int {
		switch {
		case a.upperBound < b.upperBound:
			return -1
		case a.upperBound > b.upperBound:
			return 1
		default:
			return 0
		}
	})
	// Enforce monotonic cumulative counts across sorted buckets.
	for i := 1; i < len(buckets); i++ {
		if buckets[i].count < buckets[i-1].count {
			buckets[i].count = buckets[i-1].count
		}
	}

	p50 := histogramQuantile(0.50, buckets, activeCount)
	p90 := histogramQuantile(0.90, buckets, activeCount)
	p95 := histogramQuantile(0.95, buckets, activeCount)
	p99 := histogramQuantile(0.99, buckets, activeCount)

	var meanPtr *float64
	if curH.hasSum && activeCount > 0 && activeSum >= 0 {
		m := activeSum / activeCount
		meanPtr = &m
	}

	return &runtimemetrics.HistogramSummary{
		SampleCount:  uint64(math.Round(activeCount)),
		SampleRate:   sampleRate,
		Mean:         meanPtr,
		P50:          &p50,
		P90:          &p90,
		P95:          &p95,
		P99:          &p99,
		CounterReset: counterReset,
	}, counterReset
}

func histogramQuantile(q float64, buckets []histBucket, totalCount float64) float64 {
	if len(buckets) == 0 || totalCount <= 0 {
		return 0
	}
	target := q * totalCount
	prevBound := 0.0
	prevCount := 0.0
	for _, b := range buckets {
		if b.count >= target {
			bucketDelta := b.count - prevCount
			if bucketDelta <= 0 {
				return b.upperBound
			}
			fraction := (target - prevCount) / bucketDelta
			return prevBound + fraction*(b.upperBound-prevBound)
		}
		prevBound = b.upperBound
		prevCount = b.count
	}
	return buckets[len(buckets)-1].upperBound
}

func splitHistogramSuffix(metricName string) (string, string, bool) {
	switch {
	case strings.HasSuffix(metricName, "_bucket"):
		return strings.TrimSuffix(metricName, "_bucket"), "bucket", true
	case strings.HasSuffix(metricName, "_sum"):
		return strings.TrimSuffix(metricName, "_sum"), "sum", true
	case strings.HasSuffix(metricName, "_count"):
		return strings.TrimSuffix(metricName, "_count"), "count", true
	default:
		return "", "", false
	}
}

func appendUniqueKey(list []string, key string) []string {
	for _, existing := range list {
		if existing == key {
			return list
		}
	}
	return append(list, key)
}

func extractModelLabel(labels map[string]string) string {
	for _, key := range []string{"model", "model_id", "model_name", "served_model_name"} {
		if v := strings.TrimSpace(labels[key]); v != "" {
			return v
		}
	}
	return ""
}

func extractWorkerLabel(labels map[string]string) string {
	for _, key := range []string{"worker", "worker_url", "worker_addr", "instance", "backend"} {
		if v := strings.TrimSpace(labels[key]); v != "" {
			return v
		}
	}
	return ""
}

func isActiveRequestsGauge(name string) bool {
	return strings.Contains(name, "running_requests") ||
		strings.Contains(name, "active_requests") ||
		strings.Contains(name, "in_flight_requests") ||
		strings.Contains(name, "num_requests_running")
}

func isQueuedRequestsGauge(name string) bool {
	return strings.Contains(name, "waiting_requests") ||
		strings.Contains(name, "queued_requests") ||
		strings.Contains(name, "queue_size") ||
		strings.Contains(name, "queue_depth") ||
		strings.Contains(name, "num_requests_waiting")
}

func isKVCacheGauge(name string) bool {
	return strings.Contains(name, "kv_cache_usage") ||
		strings.Contains(name, "gpu_cache_usage")
}

func isPrefixCacheHitRatioGauge(name string) bool {
	return (strings.Contains(name, "prefix_cache") || strings.Contains(name, "cache_hit")) &&
		(strings.Contains(name, "ratio") || strings.Contains(name, "rate")) &&
		!strings.HasSuffix(name, "_total")
}

func classifyHistogramName(baseName string) string {
	switch {
	case strings.Contains(baseName, "time_to_first_token") || strings.Contains(baseName, "ttft"):
		return "ttft"
	case strings.Contains(baseName, "time_per_output_token") || strings.Contains(baseName, "inter_token_latency") || strings.Contains(baseName, "tpot") || strings.Contains(baseName, "itl"):
		return "tpot"
	case strings.Contains(baseName, "queue_time") || strings.Contains(baseName, "queue_wait") || strings.Contains(baseName, "request_queue"):
		return "queue"
	case strings.Contains(baseName, "upstream_latency") || strings.Contains(baseName, "worker_latency") || strings.Contains(baseName, "forwarding_duration"):
		return "upstream"
	case strings.Contains(baseName, "e2e_request_latency") || strings.Contains(baseName, "request_duration") || strings.Contains(baseName, "request_latency"):
		return "e2e"
	default:
		return ""
	}
}

func formatSortedLabels(labels map[string]string) string {
	if len(labels) == 0 {
		return ""
	}
	keys := make([]string, 0, len(labels))
	for k := range labels {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	var b strings.Builder
	for i, k := range keys {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(k)
		b.WriteByte('=')
		b.WriteString(labels[k])
	}
	return b.String()
}

func cloneFloat(v *float64) *float64 {
	if v == nil {
		return nil
	}
	c := *v
	return &c
}
