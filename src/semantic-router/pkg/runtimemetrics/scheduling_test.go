package runtimemetrics

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestSchedulingPreservesScopeUnitsMaturityAndMissingValues(t *testing.T) {
	body := []byte(`{"enabled":true,"binding_only":true,"prediction_mode":"shadow","token_count_mode":"prepared_exact","retained_requests":3,"ranks":[{"target_id":"rank-0","dp_rank":0,"configured_token_capacity":1000,"router_estimated_used_tokens":700,"router_estimated_headroom_tokens":300,"capacity_accounting_source":"router_estimate","vllm_kv_cache_usage":0.8,"vllm_waiting_requests":0,"observation_age_seconds":12,"observation_fresh":false,"router_queued_requests":3,"router_active_acting_programs":2,"rolling":{"request_samples":2,"request_window_complete":false,"avg_e2e_seconds":1.2,"avg_cached_prompt_ratio":0.6,"avg_context_growth_tokens":128},"programs":[{"program":"PRIVATE-CANARY","session_id":"PRIVATE-CANARY","predicted_output_tokens":256,"predicted_output_p95":512,"output_prediction_support":2,"output_prediction_mature":false,"predicted_return_probability":0.7,"shared_prefix_tokens":512}]}]}`)
	got, err := decodeScheduling(body)
	if err != nil {
		t.Fatal(err)
	}
	if got.Mode.BindingOnly == nil || !*got.Mode.BindingOnly || got.Mode.PredictionMode != "shadow" || *got.Mode.RetainedRequests != 3 {
		t.Fatal("scheduler mode/provenance lost")
	}
	rank := got.Ranks[0]
	if rank.BackendRunning != nil || rank.BackendWaiting == nil || *rank.BackendWaiting != 0 {
		t.Fatal("missing observation became measured zero")
	}
	if rank.ObservationFresh == nil || *rank.ObservationFresh || *rank.ObservationAgeSeconds != 12 {
		t.Fatal("stale observation became fresh")
	}
	if *rank.Rolling.E2ESeconds != 1.2 || *rank.Rolling.Complete || *rank.Rolling.Samples != 2 {
		t.Fatal("rolling mean/support changed")
	}
	if *rank.Forecasts[0].OutputMature || *rank.Forecasts[0].OutputP95 != 512 {
		t.Fatal("prediction maturity lost")
	}
	output, _ := json.Marshal(got)
	if strings.Contains(string(output), "vllm_kv_cache_usage") {
		t.Fatal("vendor wire names leaked into normalized evidence")
	}
	if strings.Contains(string(output), "PRIVATE-CANARY") {
		t.Fatal("program identity leaked into analysis")
	}
}

func TestSchedulingRejectsMalformedEvidence(t *testing.T) {
	for _, body := range []string{`{}`, `{"enabled":true}`, `{"enabled":true,"ranks":[{"target_id":"x","vllm_kv_cache_usage":1.1}]}`, `{"enabled":true,"ranks":[{"target_id":"x","vllm_waiting_requests":-1}]}`, `{"enabled":true,"ranks":[{"target_id":"x"},{"target_id":"x"}]}`, `{"enabled":true,"ranks":[{"target_id":"x","programs":[{"predicted_return_probability":2}]}]}`} {
		if _, err := decodeScheduling([]byte(body)); err == nil {
			t.Errorf("accepted %s", body)
		}
	}
	got, err := decodeScheduling([]byte(`{"enabled":false}`))
	if err != nil || got.Status != "disabled" {
		t.Fatalf("disabled: %+v %v", got, err)
	}
}

func TestOptionalSchedulingFailurePreservesWorkersAndNegotiatesCapability(t *testing.T) {
	for _, code := range []int{404, 503, 200} {
		t.Run(fmt.Sprint(code), func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/workers" {
					fmt.Fprint(w, `{"workers":[{"url":"a","model_id":"m","worker_type":"regular","is_healthy":true,"load":4}]}`)
					return
				}
				w.WriteHeader(code)
				if code == 200 {
					fmt.Fprint(w, `{"enabled":true,"ranks":[{"target_id":"r","vllm_waiting_requests":3,"observation_age_seconds":0.1,"observation_fresh":true}]}`)
				}
			}))
			defer server.Close()
			source := &VLLMRouter{URL: server.URL, SchedulingEndpoints: map[string]string{"m": server.URL}, Client: server.Client()}
			got, err := source.Snapshot(t.Context())
			if err != nil || got.Models["m"].Inflight != 4 {
				t.Fatalf("optional feature broke base facts: %+v %v", got, err)
			}
			want := map[int]string{404: "unsupported", 503: "unavailable", 200: "available"}[code]
			if code == 200 && got.Scheduling["m"].ObservedAt == nil {
				t.Fatal("missing scheduler observation timestamp")
			}
			if code != 200 && got.Scheduling["m"].ObservedAt != nil {
				t.Fatal("failed observation acquired timestamp")
			}
			if got.Scheduling["m"].Status != want {
				t.Fatalf("capability: %+v", got.Scheduling)
			}
		})
	}
}
