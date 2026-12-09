package vllmrouter

import "testing"

func pressureFrom(t *testing.T, body string) (kv *float64, headroom, queue *uint64, cache *float64) {
	t.Helper()
	scheduling, err := decodeScheduling([]byte(body))
	if err != nil {
		t.Fatal(err)
	}
	p := pressureOf(scheduling)
	return p.KVUsage, p.HeadroomTokens, p.QueuedRequests, p.CachedPromptRatio
}

func TestPressureReducesRanksToWorstCaseWithoutSumming(t *testing.T) {
	kv, headroom, queue, _ := pressureFrom(t, `{"enabled":true,"ranks":[
	{"target_id":"a","observation_fresh":true,"vllm_kv_cache_usage":0.9,"router_estimated_headroom_tokens":500,"router_queued_requests":2,"vllm_waiting_requests":1},
	{"target_id":"b","observation_fresh":true,"vllm_kv_cache_usage":0.3,"router_estimated_headroom_tokens":4000,"router_queued_requests":0,"vllm_waiting_requests":1}]}`)
	if kv == nil || *kv != 0.9 {
		t.Fatalf("KV must be the highest fresh rank: %v", kv)
	}
	if headroom == nil || *headroom != 500 {
		t.Fatalf("headroom must be the tightest rank, not a sum: %v", headroom)
	}
	if queue == nil || *queue != 3 {
		t.Fatalf("queue must be the deepest rank (router plus backend), not a sum of ranks: %v", queue)
	}
}

func TestPressureIgnoresStaleRanksAndMissingValues(t *testing.T) {
	kv, headroom, queue, cache := pressureFrom(t, `{"enabled":true,"ranks":[
	{"target_id":"stale","observation_fresh":false,"vllm_kv_cache_usage":0.99,"router_estimated_headroom_tokens":1,"router_queued_requests":99},
	{"target_id":"unknown","vllm_kv_cache_usage":0.99}]}`)
	if kv != nil || headroom != nil || queue != nil || cache != nil {
		t.Fatalf("stale or unobserved rank became pressure: %v %v %v %v", kv, headroom, queue, cache)
	}
	_, _, queue, _ = pressureFrom(t, `{"enabled":true,"ranks":[{"target_id":"r","observation_fresh":true,"router_queued_requests":0}]}`)
	if queue == nil || *queue != 0 {
		t.Fatal("a measured empty queue must stay a measured zero")
	}
}

func TestPressureCachedRatioIsSampleWeightedAndNeedsSupport(t *testing.T) {
	_, _, _, cache := pressureFrom(t, `{"enabled":true,"ranks":[
	{"target_id":"a","observation_fresh":true,"rolling":{"request_samples":9,"avg_cached_prompt_ratio":0.2}},
	{"target_id":"b","observation_fresh":true,"rolling":{"request_samples":3,"avg_cached_prompt_ratio":1.0}},
	{"target_id":"c","observation_fresh":true,"rolling":{"request_samples":2,"avg_cached_prompt_ratio":1.0}}]}`)
	if cache == nil || *cache < 0.399 || *cache > 0.401 {
		t.Fatalf("expected (9*0.2+3*1.0)/12 = 0.4 with the under-supported rank excluded: %v", cache)
	}
}

func TestPressureNeverDerivesFromProgramForecasts(t *testing.T) {
	scheduling, err := decodeScheduling([]byte(`{"enabled":true,"ranks":[{"target_id":"r","observation_fresh":true,"programs":[{"predicted_output_p95":9999,"output_prediction_support":50,"output_prediction_mature":true}]}]}`))
	if err != nil {
		t.Fatal(err)
	}
	if p := pressureOf(scheduling); p.KVUsage != nil || p.HeadroomTokens != nil || p.QueuedRequests != nil || p.CachedPromptRatio != nil {
		t.Fatalf("Program forecasts leaked into routing pressure: %+v", p)
	}
}

func TestPressureAbsentWhenSchedulerDisabledOrUnsupported(t *testing.T) {
	scheduling, err := decodeScheduling([]byte(`{"enabled":false}`))
	if err != nil {
		t.Fatal(err)
	}
	if p := pressureOf(scheduling); p.KVUsage != nil || p.QueuedRequests != nil {
		t.Fatalf("disabled scheduler produced pressure: %+v", p)
	}
}
