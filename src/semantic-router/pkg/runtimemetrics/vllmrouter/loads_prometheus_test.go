package vllmrouter

import (
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"slices"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"
)

func boolp(v bool) *bool { return &v }

func TestDecodeLoadsFormatsAndValidation(t *testing.T) {
	now := time.Now().UTC()

	// 1. Envelope {"loads": [...]} with ratio & percentage normalization.
	loadsBody := []byte(`{
		"loads": [
			{
				"worker_url": "http://w1:8000",
				"model_id": "qwen-72b",
				"worker_type": "regular",
				"is_healthy": true,
				"load": 5,
				"running_requests": 4,
				"waiting_requests": 2,
				"swapped_requests": 0,
				"kv_cache_usage_perc": 78.5,
				"prefix_cache_hit_rate": 64.0,
				"circuit_state": "closed",
				"priority": 1,
				"cost": 1.25
			},
			{
				"url": "http://w2:8000",
				"model_id": "qwen-72b",
				"worker_type": "decode",
				"is_healthy": true,
				"active_requests": 3,
				"running_requests": 3,
				"waiting_requests": 1,
				"kv_cache_usage": 0.42,
				"prefix_cache_hit_ratio": 0.81,
				"circuit_state": "half_open",
				"draining": true
			}
		]
	}`)

	entries, err := decodeLoads(loadsBody, now)
	if err != nil {
		t.Fatalf("decodeLoads failed: %v", err)
	}
	if len(entries) != 2 {
		t.Fatalf("expected 2 load entries, got %d", len(entries))
	}
	if entries[0].URL != "http://w1:8000" || entries[0].KVCacheUsageRatio == nil || math.Abs(*entries[0].KVCacheUsageRatio-0.785) > 1e-6 {
		t.Fatalf("unexpected first load entry: %+v", entries[0])
	}
	if entries[0].PrefixCacheHitRatio == nil || math.Abs(*entries[0].PrefixCacheHitRatio-0.64) > 1e-6 {
		t.Fatalf("unexpected prefix cache ratio: %+v", entries[0].PrefixCacheHitRatio)
	}
	if entries[1].WorkerType != runtimemetrics.WorkerTypeDecode || entries[1].CircuitState != runtimemetrics.CircuitStateHalfOpen || !entries[1].Draining {
		t.Fatalf("unexpected second load entry: %+v", entries[1])
	}

	// 2. Top-level array format.
	arrEntries, err := decodeLoads([]byte(`[{"url":"http://w1:8000","model_id":"m","load":1,"kv_cache_usage":0.5}]`), now)
	if err != nil || len(arrEntries) != 1 {
		t.Fatalf("expected top-level array to parse, got len=%d err=%v", len(arrEntries), err)
	}

	// 3. Invalid payloads must be rejected.
	invalidPayloads := []string{
		``,
		`{}`,
		`{"loads": "not-an-array"}`,
		`[{"model_id": "m", "load": 1}]`,                                                // missing URL
		`[{"url": "u1", "load": 1}, {"url": "u1", "load": 2}]`,                          // duplicate URL
		`[{"url": "u1", "load": -3}]`,                                                   // negative load
		`[{"url": "u1", "kv_cache_usage": -0.1}]`,                                       // negative KV usage
		`[{"url": "u1", "kv_cache_usage": 150.0}]`,                                      // KV > 100%
		`[{"url": "u1", "kv_cache_usage_perc": 105.0}]`,                                 // KV perc > 100%
		`[{"url": "u1", "prefix_cache_hit_ratio": -5.0}]`,                               // negative cache hit
		`[{"url": "u1", "cost": -1.0}]`,                                                 // negative cost
	}
	for _, bad := range invalidPayloads {
		if _, err := decodeLoads([]byte(bad), now); err == nil {
			t.Errorf("expected decodeLoads to reject invalid payload: %s", bad)
		}
	}
}

func TestPrometheusParserDeltaHistogramsAndCounterReset(t *testing.T) {
	tracker := newPrometheusStateTracker()
	t0 := time.Now().UTC()

	scrape1 := []byte(`
# HELP vllm_router_active_requests Active requests in router
# TYPE vllm_router_active_requests gauge
vllm_router_active_requests{model="qwen-72b"} 6
vllm_router_queued_requests{model="qwen-72b"} 3
vllm_router_requests_total{model="qwen-72b",policy="cache_aware"} 100
vllm_router_request_errors_total{model="qwen-72b"} 2
vllm_router_prefix_cache_hits_total{model="qwen-72b"} 70
vllm_router_prefix_cache_queries_total{model="qwen-72b"} 100
vllm_router_time_to_first_token_seconds_bucket{model="qwen-72b",le="0.1"} 20
vllm_router_time_to_first_token_seconds_bucket{model="qwen-72b",le="0.25"} 70
vllm_router_time_to_first_token_seconds_bucket{model="qwen-72b",le="0.5"} 95
vllm_router_time_to_first_token_seconds_bucket{model="qwen-72b",le="1.0"} 100
vllm_router_time_to_first_token_seconds_bucket{model="qwen-72b",le="+Inf"} 100
vllm_router_time_to_first_token_seconds_sum{model="qwen-72b"} 21.5
vllm_router_time_to_first_token_seconds_count{model="qwen-72b"} 100
vllm_router_inter_token_latency_seconds_bucket{model="qwen-72b",le="0.01"} 50
vllm_router_inter_token_latency_seconds_bucket{model="qwen-72b",le="0.02"} 95
vllm_router_inter_token_latency_seconds_bucket{model="qwen-72b",le="0.05"} 100
vllm_router_inter_token_latency_seconds_bucket{model="qwen-72b",le="+Inf"} 100
vllm_router_inter_token_latency_seconds_sum{model="qwen-72b"} 1.15
vllm_router_inter_token_latency_seconds_count{model="qwen-72b"} 100
`)

	samples1, err := parsePrometheusText(scrape1)
	if err != nil {
		t.Fatalf("parsePrometheusText scrape1 failed: %v", err)
	}
	res1 := tracker.evaluateRouterScrape("http://router-1:8080/metrics", samples1, t0)
	m1, ok := res1.ByModel["qwen-72b"]
	if !ok {
		t.Fatalf("expected qwen-72b metrics in scrape1, got %+v", res1.ByModel)
	}
	if m1.ActiveRequests == nil || *m1.ActiveRequests != 6 || m1.QueuedRequests == nil || *m1.QueuedRequests != 3 {
		t.Fatalf("unexpected active/queued requests in scrape1: %+v", m1)
	}
	if m1.CacheHitRatio == nil || math.Abs(*m1.CacheHitRatio-0.70) > 1e-6 {
		t.Fatalf("expected CacheHitRatio=0.70, got %+v", m1.CacheHitRatio)
	}
	if m1.TTFTSeconds == nil || !m1.TTFTSeconds.Valid() || m1.TTFTSeconds.P95 == nil {
		t.Fatalf("expected valid TTFTSeconds histogram in scrape1, got %+v", m1.TTFTSeconds)
	}
	if *m1.TTFTSeconds.P95 <= 0.25 || *m1.TTFTSeconds.P95 > 0.50 {
		t.Fatalf("expected TTFT P95 in (0.25, 0.50], got %v", *m1.TTFTSeconds.P95)
	}

	// Scrape 2 (10 seconds later): counters advance -> delta rates and delta histogram computed.
	t1 := t0.Add(10 * time.Second)
	scrape2 := []byte(`
vllm_router_active_requests{model="qwen-72b"} 8
vllm_router_queued_requests{model="qwen-72b"} 4
vllm_router_requests_total{model="qwen-72b",policy="cache_aware"} 150
vllm_router_request_errors_total{model="qwen-72b"} 3
vllm_router_prefix_cache_hits_total{model="qwen-72b"} 115
vllm_router_prefix_cache_queries_total{model="qwen-72b"} 150
vllm_router_time_to_first_token_seconds_bucket{model="qwen-72b",le="0.1"} 25
vllm_router_time_to_first_token_seconds_bucket{model="qwen-72b",le="0.25"} 95
vllm_router_time_to_first_token_seconds_bucket{model="qwen-72b",le="0.5"} 145
vllm_router_time_to_first_token_seconds_bucket{model="qwen-72b",le="1.0"} 150
vllm_router_time_to_first_token_seconds_bucket{model="qwen-72b",le="+Inf"} 150
vllm_router_time_to_first_token_seconds_sum{model="qwen-72b"} 36.5
vllm_router_time_to_first_token_seconds_count{model="qwen-72b"} 150
`)
	samples2, err := parsePrometheusText(scrape2)
	if err != nil {
		t.Fatalf("parsePrometheusText scrape2 failed: %v", err)
	}
	res2 := tracker.evaluateRouterScrape("http://router-1:8080/metrics", samples2, t1)
	m2 := res2.ByModel["qwen-72b"]
	if m2.RequestRate == nil || math.Abs(*m2.RequestRate-5.0) > 1e-5 {
		t.Fatalf("expected RequestRate=5.0 req/s ((150-100)/10s), got %+v", m2.RequestRate)
	}
	if m2.FailureRate == nil || math.Abs(*m2.FailureRate-0.1) > 1e-5 {
		t.Fatalf("expected FailureRate=0.1 err/s, got %+v", m2.FailureRate)
	}
	// Delta cache hit ratio: (115-70)/(150-100) = 45/50 = 0.90.
	if m2.CacheHitRatio == nil || math.Abs(*m2.CacheHitRatio-0.90) > 1e-5 {
		t.Fatalf("expected delta CacheHitRatio=0.90, got %+v", m2.CacheHitRatio)
	}
	if m2.TTFTSeconds == nil || m2.TTFTSeconds.SampleCount != 50 {
		t.Fatalf("expected delta histogram SampleCount=50, got %+v", m2.TTFTSeconds)
	}

	// Scrape 3 (20 seconds later): router process restarts -> counter reset detected!
	t2 := t1.Add(10 * time.Second)
	scrape3 := []byte(`
vllm_router_requests_total{model="qwen-72b",policy="cache_aware"} 12
vllm_router_time_to_first_token_seconds_bucket{model="qwen-72b",le="0.1"} 6
vllm_router_time_to_first_token_seconds_bucket{model="qwen-72b",le="0.25"} 12
vllm_router_time_to_first_token_seconds_bucket{model="qwen-72b",le="+Inf"} 12
vllm_router_time_to_first_token_seconds_sum{model="qwen-72b"} 1.8
vllm_router_time_to_first_token_seconds_count{model="qwen-72b"} 12
`)
	samples3, err := parsePrometheusText(scrape3)
	if err != nil {
		t.Fatalf("parsePrometheusText scrape3 failed: %v", err)
	}
	res3 := tracker.evaluateRouterScrape("http://router-1:8080/metrics", samples3, t2)
	if res3.Resets == 0 {
		t.Fatal("expected Resets > 0 after router counter reset")
	}
	m3 := res3.ByModel["qwen-72b"]
	if !m3.CounterResetDetected || m3.TTFTSeconds == nil || !m3.TTFTSeconds.CounterReset {
		t.Fatalf("expected CounterResetDetected on model and histogram after reset: %+v", m3)
	}
}

func TestVLLMRouterExtendedSurfacesMultiInstanceAndFaultInjection(t *testing.T) {
	var failLoads atomic.Bool
	var failProm atomic.Bool
	var failWorkerProm atomic.Bool

	workerServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if failWorkerProm.Load() {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		_, _ = fmt.Fprint(w, `
vllm:num_requests_running{model_name="qwen-72b"} 5
vllm:num_requests_waiting{model_name="qwen-72b"} 3
vllm:gpu_cache_usage_perc{model_name="qwen-72b"} 0.82
vllm:gpu_prefix_cache_hits_total{model_name="qwen-72b"} 80
vllm:gpu_prefix_cache_queries_total{model_name="qwen-72b"} 100
vllm:time_to_first_token_seconds_bucket{model_name="qwen-72b",le="0.2"} 40
vllm:time_to_first_token_seconds_bucket{model_name="qwen-72b",le="0.5"} 50
vllm:time_to_first_token_seconds_bucket{model_name="qwen-72b",le="+Inf"} 50
vllm:time_to_first_token_seconds_sum{model_name="qwen-72b"} 8.5
vllm:time_to_first_token_seconds_count{model_name="qwen-72b"} 50
`)
	}))
	defer workerServer.Close()

	router1 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/workers":
			_, _ = fmt.Fprintf(w, `{"workers":[
				{"id":"w1","url":%q,"model_id":"qwen-72b","worker_type":"regular","is_healthy":true,"load":5,"connection_mode":"http","circuit_state":"closed"},
				{"id":"w2","url":"http://w2:8000","model_id":"qwen-72b","worker_type":"regular","is_healthy":true,"load":3,"circuit_state":"open"},
				{"id":"p1","url":"http://p1:8000","model_id":"deepseek-pd","worker_type":"prefill","is_healthy":true,"load":4},
				{"id":"d1","url":"http://d1:8000","model_id":"deepseek-pd","worker_type":"decode","is_healthy":true,"load":4}
			]}`, workerServer.URL)
		case "/get_loads":
			if failLoads.Load() {
				w.WriteHeader(http.StatusNotFound)
				return
			}
			_, _ = fmt.Fprintf(w, `{"loads":[
				{"worker_url":%q,"model_id":"qwen-72b","worker_type":"regular","is_healthy":true,"load":5,"running_requests":5,"waiting_requests":2,"kv_cache_usage":0.76,"prefix_cache_hit_ratio":0.68},
				{"worker_url":"http://w2:8000","model_id":"qwen-72b","worker_type":"regular","is_healthy":true,"load":3,"running_requests":3,"waiting_requests":0,"kv_cache_usage":0.40,"circuit_state":"open"},
				{"worker_url":"http://p1:8000","model_id":"deepseek-pd","worker_type":"prefill","is_healthy":true,"load":4,"waiting_requests":3,"kv_cache_usage":0.65},
				{"worker_url":"http://d1:8000","model_id":"deepseek-pd","worker_type":"decode","is_healthy":true,"load":4,"waiting_requests":1,"kv_cache_usage":0.72}
			]}`, workerServer.URL)
		case "/metrics":
			if failProm.Load() {
				w.WriteHeader(http.StatusInternalServerError)
				return
			}
			_, _ = fmt.Fprint(w, `
vllm_router_active_requests{model="qwen-72b"} 8
vllm_router_queued_requests{model="qwen-72b"} 4
vllm_router_requests_total{model="qwen-72b",policy="cache_aware"} 120
vllm_router_time_to_first_token_seconds_bucket{model="qwen-72b",le="0.2"} 90
vllm_router_time_to_first_token_seconds_bucket{model="qwen-72b",le="0.4"} 120
vllm_router_time_to_first_token_seconds_bucket{model="qwen-72b",le="+Inf"} 120
vllm_router_time_to_first_token_seconds_sum{model="qwen-72b"} 22.0
vllm_router_time_to_first_token_seconds_count{model="qwen-72b"} 120
`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer router1.Close()

	// Second router instance in a multi-instance router deployment (returns 503 on one test to verify partial router survival).
	var failRouter2 atomic.Bool
	router2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if failRouter2.Load() {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		switch r.URL.Path {
		case "/workers":
			_, _ = fmt.Fprintf(w, `{"workers":[
				{"id":"w1","url":%q,"model_id":"qwen-72b","worker_type":"regular","is_healthy":true,"load":6,"connection_mode":"http","circuit_state":"closed"}
			]}`, workerServer.URL)
		case "/get_loads":
			_, _ = fmt.Fprintf(w, `{"loads":[
				{"worker_url":%q,"model_id":"qwen-72b","worker_type":"regular","is_healthy":true,"load":6,"running_requests":6,"waiting_requests":4,"kv_cache_usage":0.81}
			]}`, workerServer.URL)
		case "/metrics":
			_, _ = fmt.Fprint(w, `vllm_router_active_requests{model="qwen-72b"} 6`+"\n")
		default:
			http.NotFound(w, r)
		}
	}))
	defer router2.Close()

	adapter := &VLLMRouter{
		URL:                 router1.URL,
		AdditionalURLs:      []string{router2.URL},
		RouterPolicy:        "cache_aware",
		ScrapeLoads:         boolp(true),
		ScrapePrometheus:    boolp(true),
		ScrapeWorkerMetrics: true,
		FeedbackEnabled:     boolp(true),
		Client:              router1.Client(),
	}

	// Phase 1: All surfaces healthy across both router instances + worker Prometheus.
	snap, err := adapter.Snapshot(t.Context())
	if err != nil {
		t.Fatalf("Snapshot failed: %v", err)
	}
	if snap.Evidence == nil {
		t.Fatal("expected non-nil ExecutionEvidence")
	}
	manifest := snap.Evidence.Manifest
	if !manifest.MultiInstanceRouter || manifest.RouterInstancesConfigured != 2 || manifest.RouterInstancesHealthy != 2 {
		t.Fatalf("unexpected multi-instance manifest: %+v", manifest)
	}
	if manifest.Surfaces[runtimemetrics.ProvenanceWorkers].State != runtimemetrics.SupportAvailable ||
		manifest.Surfaces[runtimemetrics.ProvenanceGetLoads].State != runtimemetrics.SupportAvailable ||
		manifest.Surfaces[runtimemetrics.ProvenanceRouterPrometheus].State != runtimemetrics.SupportAvailable ||
		manifest.Surfaces[runtimemetrics.ProvenanceWorkerPrometheus].State != runtimemetrics.SupportAvailable {
		t.Fatalf("expected all 4 surfaces available, got %+v", manifest.Surfaces)
	}

	qwenPool, ok := snap.Evidence.Pools["qwen-72b"]
	if !ok {
		t.Fatal("expected qwen-72b pool in ExecutionEvidence")
	}
	// w2 has circuit_state=open, so only 1 healthy regular worker is eligible!
	if qwenPool.HealthyRegularWorkers != 1 || qwenPool.OpenCircuitWorkers != 1 {
		t.Fatalf("expected 1 healthy regular worker and 1 open-circuit worker, got %+v", qwenPool)
	}
	// Reduced model pressure must be populated from /get_loads + /metrics without /scheduling/diagnostics!
	qwenModel := snap.Models["qwen-72b"]
	if qwenModel.Pressure.KVUsage == nil || *qwenModel.Pressure.KVUsage < 0.80 {
		t.Fatalf("expected KVUsage >= 0.80 from /get_loads + worker metrics, got %+v", qwenModel.Pressure.KVUsage)
	}
	if qwenModel.Pressure.QueuedRequests == nil || *qwenModel.Pressure.QueuedRequests < 4 {
		t.Fatalf("expected QueuedRequests >= 4, got %+v", qwenModel.Pressure.QueuedRequests)
	}

	// Verify PD disaggregated pool evidence.
	pdPool, ok := snap.Evidence.Pools["deepseek-pd"]
	if !ok || pdPool.Disaggregated == nil || !pdPool.Disaggregated.Complete {
		t.Fatalf("expected complete PD pool for deepseek-pd, got %+v", pdPool)
	}
	if !snap.Models["deepseek-pd"].HealthyPool {
		t.Fatal("expected deepseek-pd Model.HealthyPool=true")
	}

	// Phase 2: Fault injection — /get_loads 404, /metrics 500, worker /metrics 503, and router2 503.
	// /workers on router1 remains healthy, so Snapshot MUST succeed and report explicit degraded capabilities.
	failLoads.Store(true)
	failProm.Store(true)
	failWorkerProm.Store(true)
	failRouter2.Store(true)

	degradedSnap, err := adapter.Snapshot(t.Context())
	if err != nil {
		t.Fatalf("Snapshot should survive optional surface failures when /workers on 1 router is healthy: %v", err)
	}
	degManifest := degradedSnap.Evidence.Manifest
	if degManifest.RouterInstancesHealthy != 1 {
		t.Fatalf("expected 1 healthy router instance during partial outage, got %d", degManifest.RouterInstancesHealthy)
	}
	if degManifest.Surfaces[runtimemetrics.ProvenanceGetLoads].State != runtimemetrics.SupportUnsupported {
		t.Fatalf("expected /get_loads 404 to be marked SupportUnsupported, got %+v", degManifest.Surfaces[runtimemetrics.ProvenanceGetLoads])
	}
	if degManifest.Surfaces[runtimemetrics.ProvenanceRouterPrometheus].State != runtimemetrics.SupportUnavailable {
		t.Fatalf("expected /metrics 500 to be marked SupportUnavailable, got %+v", degManifest.Surfaces[runtimemetrics.ProvenanceRouterPrometheus])
	}
	for _, expectedCap := range []string{"partial_router_instance_workers_failure", "get_loads_unsupported", "router_prometheus_unavailable", "worker_prometheus_unavailable"} {
		if !slices.Contains(degManifest.DegradedCapabilities, expectedCap) {
			t.Fatalf("expected degraded capability %q in %+v", expectedCap, degManifest.DegradedCapabilities)
		}
	}
}
