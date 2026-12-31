package vllmrouter

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"
)

// wireWorker represents one entry from vLLM Router's GET /workers endpoint.
type wireWorker struct {
	ID             string            `json:"id"`
	URL            string            `json:"url"`
	Model          string            `json:"model_id"`
	Type           string            `json:"worker_type"`
	ConnectionMode string            `json:"connection_mode"`
	Healthy        *bool             `json:"is_healthy"`
	Load           *int              `json:"load"`
	Priority       *int              `json:"priority"`
	Cost           *float64          `json:"cost"`
	CircuitState   string            `json:"circuit_state"`
	Draining       *bool             `json:"draining"`
	Labels         map[string]string `json:"labels"`
}

// decodedWorkersResult holds both the legacy Snapshot and the rich per-worker
// evidence decoded from GET /workers.
type decodedWorkersResult struct {
	Snapshot runtimemetrics.Snapshot
	Workers  []runtimemetrics.WorkerEvidence
}

func decodeWorkers(body []byte, observed time.Time) (runtimemetrics.Snapshot, error) {
	res, err := decodeWorkersRich(body, observed)
	if err != nil {
		return runtimemetrics.Snapshot{}, err
	}
	return res.Snapshot, nil
}

func decodeWorkersRich(body []byte, observed time.Time) (decodedWorkersResult, error) {
	var wire struct {
		Workers *[]wireWorker `json:"workers"`
	}
	if err := json.Unmarshal(body, &wire); err != nil || wire.Workers == nil {
		return decodedWorkersResult{}, fmt.Errorf("invalid vllm-router workers response")
	}
	result := runtimemetrics.Snapshot{ObservedAt: observed, Models: make(map[string]runtimemetrics.Model)}
	seen := make(map[string]bool)
	pdRoles := make(map[string]struct{ prefill, decode bool })
	richWorkers := make([]runtimemetrics.WorkerEvidence, 0, len(*wire.Workers))

	for _, worker := range *wire.Workers {
		circuit := parseCircuitState(worker.CircuitState)
		draining := worker.Draining != nil && *worker.Draining
		wType := parseWorkerType(worker.Type)
		connMode := parseConnectionMode(worker.ConnectionMode)

		switch worker.Type {
		case "prefill", "decode":
			if worker.URL == "" || strings.TrimSpace(worker.Model) == "" || worker.Healthy == nil {
				return decodedWorkersResult{}, fmt.Errorf("invalid vllm-router PD worker")
			}
			accepting := *worker.Healthy && !draining && circuit != runtimemetrics.CircuitStateOpen
			if accepting {
				roles := pdRoles[worker.Model]
				if worker.Type == "prefill" {
					roles.prefill = true
				} else {
					roles.decode = true
				}
				pdRoles[worker.Model] = roles
			}
			// PD ranks are not independent regular replicas. Keep their health
			// roles for availability, but never add their load to regular load.
			if _, ok := result.Models[worker.Model]; !ok {
				result.Models[worker.Model] = runtimemetrics.Model{}
			}
			wID := worker.ID
			if wID == "" {
				wID = worker.URL
			}
			richWorkers = append(richWorkers, runtimemetrics.WorkerEvidence{
				WorkerID:         wID,
				URL:              worker.URL,
				ModelID:          worker.Model,
				WorkerType:       wType,
				ConnectionMode:   connMode,
				Healthy:          worker.Healthy,
				AcceptingNewWork: accepting,
				Draining:         draining,
				CircuitState:     circuit,
				Priority:         worker.Priority,
				CostFactor:       worker.Cost,
				ActiveLoad:       worker.Load,
				Labels:           worker.Labels,
				Provenance: runtimemetrics.FieldProvenance{
					Source:     runtimemetrics.ProvenanceWorkers,
					State:      runtimemetrics.SupportAvailable,
					ObservedAt: &observed,
				},
			})
			continue
		case "regular":
			if worker.URL == "" || seen[worker.URL] || strings.TrimSpace(worker.Model) == "" ||
				worker.Healthy == nil || worker.Load == nil || *worker.Load < 0 {
				return decodedWorkersResult{}, fmt.Errorf("invalid or duplicate vllm-router worker")
			}
			seen[worker.URL] = true
		default:
			continue
		}

		accepting := *worker.Healthy && !draining && circuit != runtimemetrics.CircuitStateOpen
		model := result.Models[worker.Model]
		// Inflight includes draining/unhealthy workers; availability and the
		// soft load signal describe only replicas that can receive new work.
		if *worker.Load > int(^uint(0)>>1)-model.Inflight {
			return decodedWorkersResult{}, fmt.Errorf("vllm-router load overflow")
		}
		model.Inflight += *worker.Load
		if accepting {
			model.HealthyReplicas++
			model.Load += float64(*worker.Load)
		}
		result.Models[worker.Model] = model

		wID := worker.ID
		if wID == "" {
			wID = worker.URL
		}
		richWorkers = append(richWorkers, runtimemetrics.WorkerEvidence{
			WorkerID:         wID,
			URL:              worker.URL,
			ModelID:          worker.Model,
			WorkerType:       wType,
			ConnectionMode:   connMode,
			Healthy:          worker.Healthy,
			AcceptingNewWork: accepting,
			Draining:         draining,
			CircuitState:     circuit,
			Priority:         worker.Priority,
			CostFactor:       worker.Cost,
			ActiveLoad:       worker.Load,
			Labels:           worker.Labels,
			Provenance: runtimemetrics.FieldProvenance{
				Source:     runtimemetrics.ProvenanceWorkers,
				State:      runtimemetrics.SupportAvailable,
				ObservedAt: &observed,
			},
		})
	}
	for name, roles := range pdRoles {
		if roles.prefill && roles.decode {
			model := result.Models[name]
			model.HealthyPool = true
			result.Models[name] = model
		}
	}
	for name, model := range result.Models {
		if model.HealthyReplicas > 0 {
			model.Load /= float64(model.HealthyReplicas)
		}
		result.Models[name] = model
	}
	return decodedWorkersResult{
		Snapshot: result,
		Workers:  richWorkers,
	}, nil
}

// mergeRouterInstanceEvidence reconciles workers, /get_loads entries, router
// Prometheus scrapes, and optional direct worker Prometheus scrapes into a
// unified ExecutionEvidence and updated Snapshot.
func mergeRouterInstanceEvidence(
	baseSnapshot runtimemetrics.Snapshot,
	workers []runtimemetrics.WorkerEvidence,
	loads []decodedLoadEntry,
	promScrapes []decodedPrometheusScrape,
	workerPromScrapes map[string]decodedPrometheusScrape,
	scheduling map[string]runtimemetrics.Scheduling,
	manifest runtimemetrics.CapabilityManifest,
	observedAt time.Time,
) runtimemetrics.Snapshot {
	out := baseSnapshot
	if out.Models == nil {
		out.Models = make(map[string]runtimemetrics.Model)
	}

	// 1. Index workers by URL and merge /get_loads and worker Prometheus metrics.
	workerByURL := make(map[string]runtimemetrics.WorkerEvidence, len(workers)+len(loads))
	workerOrder := make([]string, 0, len(workers)+len(loads))

	for _, w := range workers {
		if existing, ok := workerByURL[w.URL]; ok {
			workerByURL[w.URL] = mergeWorkerPair(existing, w)
		} else {
			workerByURL[w.URL] = w
			workerOrder = append(workerOrder, w.URL)
		}
	}

	for _, l := range loads {
		w, exists := workerByURL[l.URL]
		if !exists {
			healthy := true
			if l.Healthy != nil {
				healthy = *l.Healthy
			}
			accepting := healthy && !l.Draining && l.CircuitState != runtimemetrics.CircuitStateOpen
			w = runtimemetrics.WorkerEvidence{
				WorkerID:         l.URL,
				URL:              l.URL,
				ModelID:          l.ModelID,
				WorkerType:       l.WorkerType,
				Healthy:          l.Healthy,
				AcceptingNewWork: accepting,
				Draining:         l.Draining,
				CircuitState:     l.CircuitState,
				Priority:         l.Priority,
				CostFactor:       l.CostFactor,
				ActiveLoad:       l.ActiveLoad,
				Provenance: runtimemetrics.FieldProvenance{
					Source:     runtimemetrics.ProvenanceGetLoads,
					State:      runtimemetrics.SupportAvailable,
					ObservedAt: &l.ObservedAt,
				},
			}
			workerOrder = append(workerOrder, l.URL)
		} else {
			if w.ModelID == "" && l.ModelID != "" {
				w.ModelID = l.ModelID
			}
			if l.ActiveLoad != nil && (w.ActiveLoad == nil || *l.ActiveLoad > *w.ActiveLoad) {
				w.ActiveLoad = l.ActiveLoad
			}
			if l.Draining {
				w.Draining = true
				w.AcceptingNewWork = false
			}
			if l.CircuitState != runtimemetrics.CircuitStateUnknown {
				w.CircuitState = l.CircuitState
				if l.CircuitState == runtimemetrics.CircuitStateOpen {
					w.AcceptingNewWork = false
				}
			}
		}
		if l.RunningRequests != nil && (w.RunningRequests == nil || *l.RunningRequests > *w.RunningRequests) {
			w.RunningRequests = l.RunningRequests
		}
		if l.WaitingRequests != nil && (w.WaitingRequests == nil || *l.WaitingRequests > *w.WaitingRequests) {
			w.WaitingRequests = l.WaitingRequests
		}
		if l.SwappedRequests != nil && (w.SwappedRequests == nil || *l.SwappedRequests > *w.SwappedRequests) {
			w.SwappedRequests = l.SwappedRequests
		}
		if l.KVCacheUsageRatio != nil && (w.KVCacheUsageRatio == nil || *l.KVCacheUsageRatio > *w.KVCacheUsageRatio) {
			w.KVCacheUsageRatio = l.KVCacheUsageRatio
		}
		if l.PrefixCacheHitRatio != nil && (w.PrefixCacheHitRatio == nil || *l.PrefixCacheHitRatio > *w.PrefixCacheHitRatio) {
			w.PrefixCacheHitRatio = l.PrefixCacheHitRatio
		}
		workerByURL[l.URL] = w
	}

	// Merge router Prometheus per-worker gauges.
	for _, ps := range promScrapes {
		for wURL, pw := range ps.Workers {
			w, exists := workerByURL[wURL]
			if !exists {
				if pw.ModelID == "" {
					continue
				}
				healthy := true
				pw.Healthy = &healthy
				pw.AcceptingNewWork = true
				if pw.WorkerType == "" {
					pw.WorkerType = runtimemetrics.WorkerTypeRegular
				}
				workerByURL[wURL] = pw
				workerOrder = append(workerOrder, wURL)
				continue
			}
			if w.KVCacheUsageRatio == nil && pw.KVCacheUsageRatio != nil {
				w.KVCacheUsageRatio = pw.KVCacheUsageRatio
			}
			if w.RunningRequests == nil && pw.RunningRequests != nil {
				w.RunningRequests = pw.RunningRequests
			}
			if w.WaitingRequests == nil && pw.WaitingRequests != nil {
				w.WaitingRequests = pw.WaitingRequests
			}
			workerByURL[wURL] = w
		}
	}

	// Merge optional direct worker Prometheus scrapes.
	for wURL, ws := range workerPromScrapes {
		w, exists := workerByURL[wURL]
		if !exists {
			continue
		}
		if ws.Fleet.TTFTSeconds != nil {
			w.TTFTSeconds = ws.Fleet.TTFTSeconds
		}
		if ws.Fleet.TPOTSeconds != nil {
			w.TPOTSeconds = ws.Fleet.TPOTSeconds
		}
		if ws.Fleet.E2ESeconds != nil {
			w.E2ESeconds = ws.Fleet.E2ESeconds
		}
		if ws.Fleet.QueueWaitSeconds != nil {
			w.QueueSeconds = ws.Fleet.QueueWaitSeconds
		}
		if ws.Fleet.PromptTokenRate != nil {
			w.PromptTokenRate = ws.Fleet.PromptTokenRate
		}
		if ws.Fleet.CompletionTokenRate != nil {
			w.GenerationTokenRate = ws.Fleet.CompletionTokenRate
		}
		if ws.Fleet.RequestRate != nil {
			w.RequestRate = ws.Fleet.RequestRate
		}
		if ws.Fleet.FailureRate != nil {
			w.ErrorRate = ws.Fleet.FailureRate
		}
		if w.PrefixCacheHitRatio == nil && ws.Fleet.CacheHitRatio != nil {
			w.PrefixCacheHitRatio = ws.Fleet.CacheHitRatio
		}
		for _, pw := range ws.Workers {
			if pw.KVCacheUsageRatio != nil && (w.KVCacheUsageRatio == nil || *pw.KVCacheUsageRatio > *w.KVCacheUsageRatio) {
				w.KVCacheUsageRatio = pw.KVCacheUsageRatio
			}
			if pw.RunningRequests != nil && (w.RunningRequests == nil || *pw.RunningRequests > *w.RunningRequests) {
				w.RunningRequests = pw.RunningRequests
			}
			if pw.WaitingRequests != nil && (w.WaitingRequests == nil || *pw.WaitingRequests > *w.WaitingRequests) {
				w.WaitingRequests = pw.WaitingRequests
			}
		}
		workerByURL[wURL] = w
	}

	// 2. Group workers by ServedModelID and build ModelPoolEvidence.
	pools := make(map[string]runtimemetrics.ModelPoolEvidence)
	workersByModel := make(map[string][]runtimemetrics.WorkerEvidence)
	for _, wURL := range workerOrder {
		w := workerByURL[wURL]
		if strings.TrimSpace(w.ModelID) == "" {
			continue
		}
		workersByModel[w.ModelID] = append(workersByModel[w.ModelID], w)
	}
	for modelName := range out.Models {
		if _, ok := workersByModel[modelName]; !ok {
			workersByModel[modelName] = nil
		}
	}

	// Aggregate router Prometheus scrapes across router instances (summing rates/gauges,
	// taking worst quantiles across router replicas).
	fleetProm, modelProm := combineRouterPrometheusScrapes(promScrapes, observedAt)

	for modelID, modelWorkers := range workersByModel {
		pool := buildModelPoolEvidence(modelID, modelWorkers, modelProm[modelID], manifest.Surfaces)
		pools[modelID] = pool

		existingModel := out.Models[modelID]
		if sched, ok := scheduling[modelID]; ok {
			existingModel.Pressure = pressureOf(sched)
		}
		out.Models[modelID] = runtimemetrics.ReducePoolToModel(pool, existingModel)
	}

	// Also attach any model that appeared only in router Prometheus metrics.
	for modelID, promEv := range modelProm {
		if _, exists := pools[modelID]; exists || promEv == nil {
			continue
		}
		evCopy := promEv.Clone()
		pool := runtimemetrics.ModelPoolEvidence{
			ServedModelID:     modelID,
			RouterMetrics:     evCopy,
			SurfaceProvenance: make(map[runtimemetrics.Provenance]runtimemetrics.FieldProvenance),
		}
		if evCopy.CacheHitRatio != nil {
			pool.PoolPrefixCacheHitRate = cloneFloat(evCopy.CacheHitRatio)
		}
		pool.SurfaceProvenance[runtimemetrics.ProvenanceRouterPrometheus] = evCopy.Provenance
		pools[modelID] = pool
	}

	out.Evidence = &runtimemetrics.ExecutionEvidence{
		ObservedAt:  observedAt,
		RouterFleet: fleetProm,
		Pools:       pools,
		Manifest:    manifest,
	}
	return out
}

func mergeWorkerPair(a, b runtimemetrics.WorkerEvidence) runtimemetrics.WorkerEvidence {
	out := a
	if b.Healthy != nil {
		if out.Healthy == nil {
			out.Healthy = b.Healthy
		} else {
			// Across multiple router instances, if any instance marks the worker unhealthy
			// or open-circuit, be conservative.
			h := *out.Healthy && *b.Healthy
			out.Healthy = &h
		}
	}
	if b.Draining {
		out.Draining = true
	}
	if b.CircuitState == runtimemetrics.CircuitStateOpen ||
		(out.CircuitState == runtimemetrics.CircuitStateUnknown && b.CircuitState != runtimemetrics.CircuitStateUnknown) {
		out.CircuitState = b.CircuitState
	}
	out.AcceptingNewWork = out.Healthy != nil && *out.Healthy && !out.Draining && out.CircuitState != runtimemetrics.CircuitStateOpen
	if b.ActiveLoad != nil {
		if out.ActiveLoad == nil {
			v := *b.ActiveLoad
			out.ActiveLoad = &v
		} else {
			// Sum active load across distinct router instances dispatching to the same worker.
			sum := *out.ActiveLoad + *b.ActiveLoad
			out.ActiveLoad = &sum
		}
	}
	return out
}

func buildModelPoolEvidence(
	modelID string,
	workers []runtimemetrics.WorkerEvidence,
	routerProm *runtimemetrics.RouterPrometheusEvidence,
	surfaces map[runtimemetrics.Provenance]runtimemetrics.SurfaceStatus,
) runtimemetrics.ModelPoolEvidence {
	pool := runtimemetrics.ModelPoolEvidence{
		ServedModelID:     modelID,
		TotalWorkers:      len(workers),
		Workers:           workers,
		RouterMetrics:     routerProm,
		SurfaceProvenance: make(map[runtimemetrics.Provenance]runtimemetrics.FieldProvenance),
	}
	for prov, st := range surfaces {
		pool.SurfaceProvenance[prov] = runtimemetrics.FieldProvenance{
			Source:     prov,
			State:      st.State,
			ObservedAt: st.ObservedAt,
			Reason:     st.Reason,
		}
	}

	var regularHealthyLoadSum float64
	var maxLoad, minLoad *int
	var totalRun, totalWait, maxWait uint64
	var hasRun, hasWait bool
	var worstKV, sumKV float64
	var kvCount int
	var sumCache float64
	var cacheCount int

	var prefillWorkers, decodeWorkers []runtimemetrics.WorkerEvidence

	for _, w := range workers {
		if w.Draining {
			pool.DrainingWorkers++
		}
		switch w.CircuitState {
		case runtimemetrics.CircuitStateOpen:
			pool.OpenCircuitWorkers++
		case runtimemetrics.CircuitStateHalfOpen:
			pool.HalfOpenCircuitWorkers++
		}

		switch w.WorkerType {
		case runtimemetrics.WorkerTypePrefill:
			prefillWorkers = append(prefillWorkers, w)
			continue
		case runtimemetrics.WorkerTypeDecode:
			decodeWorkers = append(decodeWorkers, w)
			continue
		}

		if w.ActiveLoad != nil && *w.ActiveLoad >= 0 {
			pool.RegularInflight += *w.ActiveLoad
			if w.AcceptingNewWork {
				val := *w.ActiveLoad
				if maxLoad == nil || val > *maxLoad {
					v := val
					maxLoad = &v
				}
				if minLoad == nil || val < *minLoad {
					v := val
					minLoad = &v
				}
			}
		}
		if w.AcceptingNewWork {
			pool.HealthyRegularWorkers++
			if w.ActiveLoad != nil && *w.ActiveLoad > 0 {
				regularHealthyLoadSum += float64(*w.ActiveLoad)
			}
		}
		if w.RunningRequests != nil {
			totalRun += *w.RunningRequests
			hasRun = true
		}
		if w.WaitingRequests != nil {
			totalWait += *w.WaitingRequests
			if !hasWait || *w.WaitingRequests > maxWait {
				maxWait = *w.WaitingRequests
			}
			hasWait = true
		}
		if w.AcceptingNewWork && w.KVCacheUsageRatio != nil {
			if kvCount == 0 || *w.KVCacheUsageRatio > worstKV {
				worstKV = *w.KVCacheUsageRatio
			}
			sumKV += *w.KVCacheUsageRatio
			kvCount++
		}
		if w.AcceptingNewWork && w.PrefixCacheHitRatio != nil {
			sumCache += *w.PrefixCacheHitRatio
			cacheCount++
		}
	}

	if pool.HealthyRegularWorkers > 0 {
		pool.AverageRegularLoad = regularHealthyLoadSum / float64(pool.HealthyRegularWorkers)
	}
	pool.MaxWorkerLoad = maxLoad
	pool.MinWorkerLoad = minLoad
	if maxLoad != nil && minLoad != nil && pool.AverageRegularLoad > 0 {
		imbalance := float64(*maxLoad-*minLoad) / math.Max(pool.AverageRegularLoad, 1.0)
		pool.LoadImbalanceRatio = &imbalance
	}
	if hasRun {
		pool.TotalRunningRequests = &totalRun
	}
	if hasWait {
		pool.TotalWaitingRequests = &totalWait
		pool.MaxWaitingRequests = &maxWait
	}
	if kvCount > 0 {
		wkv := worstKV
		mkv := sumKV / float64(kvCount)
		pool.WorstKVCacheUsage = &wkv
		pool.MeanKVCacheUsage = &mkv
	}
	if cacheCount > 0 {
		meanCache := sumCache / float64(cacheCount)
		pool.PoolPrefixCacheHitRate = &meanCache
	} else if routerProm != nil && routerProm.CacheHitRatio != nil {
		pool.PoolPrefixCacheHitRate = cloneFloat(routerProm.CacheHitRatio)
	}

	if len(prefillWorkers) > 0 || len(decodeWorkers) > 0 {
		prefillStage := buildDisaggregatedStage(runtimemetrics.WorkerTypePrefill, prefillWorkers)
		decodeStage := buildDisaggregatedStage(runtimemetrics.WorkerTypeDecode, decodeWorkers)
		complete := prefillStage.HealthyWorkers > 0 && decodeStage.HealthyWorkers > 0
		var reason string
		if !complete {
			switch {
			case prefillStage.HealthyWorkers == 0 && decodeStage.HealthyWorkers == 0:
				reason = "no_healthy_prefill_or_decode_workers"
			case prefillStage.HealthyWorkers == 0:
				reason = "no_healthy_prefill_workers"
			default:
				reason = "no_healthy_decode_workers"
			}
		}
		pool.Disaggregated = &runtimemetrics.DisaggregatedPoolEvidence{
			Enabled:        true,
			Complete:       complete,
			DegradedReason: reason,
			Prefill:        &prefillStage,
			Decode:         &decodeStage,
		}
	}

	return pool
}

func buildDisaggregatedStage(stage runtimemetrics.WorkerType, workers []runtimemetrics.WorkerEvidence) runtimemetrics.DisaggregatedStageEvidence {
	out := runtimemetrics.DisaggregatedStageEvidence{
		Stage:        stage,
		TotalWorkers: len(workers),
	}
	var runSum, waitMax uint64
	var hasRun, hasWait bool
	var worstKV, sumKV float64
	var kvCnt int
	var sumCache float64
	var cacheCnt int

	for _, w := range workers {
		if w.CircuitState == runtimemetrics.CircuitStateOpen {
			out.OpenCircuitWorkers++
		}
		if w.AcceptingNewWork {
			out.HealthyWorkers++
		}
		if w.ActiveLoad != nil && *w.ActiveLoad > 0 {
			out.InflightRequests += *w.ActiveLoad
		}
		if w.RunningRequests != nil {
			runSum += *w.RunningRequests
			hasRun = true
		}
		if w.WaitingRequests != nil {
			if !hasWait || *w.WaitingRequests > waitMax {
				waitMax = *w.WaitingRequests
			}
			hasWait = true
		}
		if w.AcceptingNewWork && w.KVCacheUsageRatio != nil {
			if kvCnt == 0 || *w.KVCacheUsageRatio > worstKV {
				worstKV = *w.KVCacheUsageRatio
			}
			sumKV += *w.KVCacheUsageRatio
			kvCnt++
		}
		if w.AcceptingNewWork && w.PrefixCacheHitRatio != nil {
			sumCache += *w.PrefixCacheHitRatio
			cacheCnt++
		}
	}
	if hasRun {
		out.RunningRequests = &runSum
	}
	if hasWait {
		out.WaitingRequests = &waitMax
	}
	if kvCnt > 0 {
		wkv := worstKV
		mkv := sumKV / float64(kvCnt)
		out.WorstKVUsageRatio = &wkv
		out.MeanKVUsageRatio = &mkv
	}
	if cacheCnt > 0 {
		mc := sumCache / float64(cacheCnt)
		out.PrefixCacheHitRatio = &mc
	}
	return out
}

func combineRouterPrometheusScrapes(
	scrapes []decodedPrometheusScrape,
	observedAt time.Time,
) (*runtimemetrics.RouterPrometheusEvidence, map[string]*runtimemetrics.RouterPrometheusEvidence) {
	if len(scrapes) == 0 {
		return nil, nil
	}
	fleetList := make([]runtimemetrics.RouterPrometheusEvidence, 0, len(scrapes))
	byModelLists := make(map[string][]runtimemetrics.RouterPrometheusEvidence)
	for _, s := range scrapes {
		fleetList = append(fleetList, s.Fleet)
		for m, ev := range s.ByModel {
			byModelLists[m] = append(byModelLists[m], ev)
		}
	}
	fleet := reduceRouterPrometheusSlice(fleetList, observedAt)
	byModel := make(map[string]*runtimemetrics.RouterPrometheusEvidence, len(byModelLists))
	for m, list := range byModelLists {
		byModel[m] = reduceRouterPrometheusSlice(list, observedAt)
	}
	return fleet, byModel
}

func reduceRouterPrometheusSlice(
	items []runtimemetrics.RouterPrometheusEvidence,
	observedAt time.Time,
) *runtimemetrics.RouterPrometheusEvidence {
	if len(items) == 0 {
		return nil
	}
	if len(items) == 1 {
		out := items[0].Clone()
		return out
	}
	out := &runtimemetrics.RouterPrometheusEvidence{
		Provenance: runtimemetrics.FieldProvenance{
			Source:     runtimemetrics.ProvenanceRouterPrometheus,
			State:      runtimemetrics.SupportAvailable,
			ObservedAt: &observedAt,
		},
		PolicyDistribution: make(map[string]float64),
	}
	var cacheSum float64
	var cacheCnt int
	for _, item := range items {
		out.CounterResetDetected = out.CounterResetDetected || item.CounterResetDetected
		out.ActiveRequests = sumFloatPtr(out.ActiveRequests, item.ActiveRequests)
		out.QueuedRequests = sumFloatPtr(out.QueuedRequests, item.QueuedRequests)
		out.RequestRate = sumFloatPtr(out.RequestRate, item.RequestRate)
		out.FailureRate = sumFloatPtr(out.FailureRate, item.FailureRate)
		out.TimeoutRate = sumFloatPtr(out.TimeoutRate, item.TimeoutRate)
		out.RetryRate = sumFloatPtr(out.RetryRate, item.RetryRate)
		out.CircuitBreakRate = sumFloatPtr(out.CircuitBreakRate, item.CircuitBreakRate)
		out.PromptTokenRate = sumFloatPtr(out.PromptTokenRate, item.PromptTokenRate)
		out.CompletionTokenRate = sumFloatPtr(out.CompletionTokenRate, item.CompletionTokenRate)
		if item.CacheHitRatio != nil {
			cacheSum += *item.CacheHitRatio
			cacheCnt++
		}
		for pol, weight := range item.PolicyDistribution {
			out.PolicyDistribution[pol] += weight / float64(len(items))
		}
		out.TTFTSeconds = mergeHistogramSummary(out.TTFTSeconds, item.TTFTSeconds)
		out.TPOTSeconds = mergeHistogramSummary(out.TPOTSeconds, item.TPOTSeconds)
		out.E2ESeconds = mergeHistogramSummary(out.E2ESeconds, item.E2ESeconds)
		out.QueueWaitSeconds = mergeHistogramSummary(out.QueueWaitSeconds, item.QueueWaitSeconds)
		out.UpstreamSeconds = mergeHistogramSummary(out.UpstreamSeconds, item.UpstreamSeconds)
	}
	if cacheCnt > 0 {
		v := cacheSum / float64(cacheCnt)
		out.CacheHitRatio = &v
	}
	if len(out.PolicyDistribution) == 0 {
		out.PolicyDistribution = nil
	}
	return out
}

func sumFloatPtr(a, b *float64) *float64 {
	if a == nil && b == nil {
		return nil
	}
	var sum float64
	if a != nil {
		sum += *a
	}
	if b != nil {
		sum += *b
	}
	return &sum
}

func mergeHistogramSummary(a, b *runtimemetrics.HistogramSummary) *runtimemetrics.HistogramSummary {
	if a == nil {
		return b.Clone()
	}
	if b == nil {
		return a.Clone()
	}
	out := &runtimemetrics.HistogramSummary{
		SampleCount:  a.SampleCount + b.SampleCount,
		SampleRate:   sumFloatPtr(a.SampleRate, b.SampleRate),
		P50:          maxFloatPtr(a.P50, b.P50),
		P90:          maxFloatPtr(a.P90, b.P90),
		P95:          maxFloatPtr(a.P95, b.P95),
		P99:          maxFloatPtr(a.P99, b.P99),
		CounterReset: a.CounterReset || b.CounterReset,
	}
	if a.Mean != nil && b.Mean != nil && out.SampleCount > 0 {
		m := (*a.Mean*float64(a.SampleCount) + *b.Mean*float64(b.SampleCount)) / float64(out.SampleCount)
		out.Mean = &m
	} else if a.Mean != nil {
		out.Mean = cloneFloat(a.Mean)
	} else if b.Mean != nil {
		out.Mean = cloneFloat(b.Mean)
	}
	return out
}

func maxFloatPtr(a, b *float64) *float64 {
	if a == nil {
		return cloneFloat(b)
	}
	if b == nil {
		return cloneFloat(a)
	}
	v := math.Max(*a, *b)
	return &v
}

func dedupeStrings(items []string) []string {
	var out []string
	for _, s := range items {
		trimmed := strings.TrimSpace(s)
		if trimmed != "" && !slices.Contains(out, trimmed) {
			out = append(out, trimmed)
		}
	}
	return out
}
