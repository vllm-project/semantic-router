package vllmrouter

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
	for _, leaked := range []string{"vllm_kv_cache_usage", "router_minus_vllm", "PRIVATE-CANARY"} {
		if strings.Contains(string(output), leaked) {
			t.Fatalf("%q leaked into backend-neutral evidence", leaked)
		}
	}
}

func TestSchedulingDecodesBackendTelemetryWithoutVendorNames(t *testing.T) {
	body := []byte(`{"enabled":true,"cross_rank_headroom_ratio":0.5,"resume_order":"fcfs","usage_tracking_saturated":true,"token_count_verification_settlements":3,"token_count_model_pools":["m"],"ranks":[{"target_id":"r","observed_active_reasoning_tokens":100,"observed_active_program_tokens":200,"tracked_active_reasoning_requests":5,"active_program_token_delta_since_observation":-12.5,"future_pause_relief_tokens":50,"active_acting_private_tokens":20,"router_minus_vllm_used_tokens":-10,"router_in_flight_requests":7,"router_queued_programs":2,"rolling":{"ttl_pause_samples":4,"avg_rounds_since_ttl_pause":3.5},"programs":[{"predicted_output_p95":512,"output_prediction_support":10,"output_prediction_mature":true,"output_prediction_online_support":8,"output_prediction_backoff_level":1,"last_output_actual_tokens":400,"predicted_return_probability":0.8,"return_prediction_online_support":6,"last_return_actual_seconds":2.5}]}]}`)
	got, err := decodeScheduling(body)
	if err != nil {
		t.Fatal(err)
	}
	if got.Mode.CrossRankHeadroomRatio == nil || *got.Mode.CrossRankHeadroomRatio != 0.5 || got.Mode.ResumeOrder != "fcfs" {
		t.Fatal("global scheduling mode lost")
	}
	rank := got.Ranks[0]
	if rank.BackendActiveProgramTokens == nil || *rank.BackendActiveProgramTokens != 200 {
		t.Fatal("backend active program tokens lost")
	}
	if rank.EstimateMinusBackendUsedTokens == nil || *rank.EstimateMinusBackendUsedTokens != -10 {
		t.Fatal("signed estimate error lost")
	}
	if rank.ActiveProgramTokenDelta == nil || *rank.ActiveProgramTokenDelta != -12.5 {
		t.Fatal("signed token delta rejected or lost")
	}
	if rank.Rolling.TTLPauseSamples == nil || *rank.Rolling.TTLPauseSamples != 4 {
		t.Fatal("ttl pause samples lost")
	}
	if f := rank.Forecasts[0]; f.OutputOnlineSupport == nil || *f.OutputOnlineSupport != 8 {
		t.Fatal("online support lost")
	}
}

func TestSchedulingRejectsMalformedEvidence(t *testing.T) {
	for _, body := range []string{`{}`, `{"enabled":true}`, `{"enabled":true,"ranks":[{"target_id":"x","vllm_kv_cache_usage":1.1}]}`, `{"enabled":true,"ranks":[{"target_id":"x","vllm_waiting_requests":-1}]}`, `{"enabled":true,"ranks":[{"target_id":"x"},{"target_id":"x"}]}`, `{"enabled":true,"ranks":[{"target_id":"x","programs":[{"predicted_return_probability":2}]}]}`, `{"enabled":true,"cross_rank_headroom_ratio":-0.1,"ranks":[{"target_id":"x"}]}`} {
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
			pressure := got.Models["m"].Pressure
			if code == 200 && (pressure.QueuedRequests == nil || *pressure.QueuedRequests != 3) {
				t.Fatalf("fresh backend queue missing from model pressure: %+v", pressure)
			}
			if code != 200 && pressure.QueuedRequests != nil {
				t.Fatalf("unavailable scheduler produced pressure: %+v", pressure)
			}
		})
	}
}

func TestDecodeAllowsCrossRankHeadroomAboveOne(t *testing.T) {
	body := []byte(`{"enabled":true,"cross_rank_headroom_ratio":1.2,"ranks":[{"target_id":"r0","vllm_kv_cache_usage":0.2,"router_queued_requests":5,"observation_fresh":true,"observation_age_seconds":0.1,"rolling":{}}]}`)
	got, err := decodeScheduling(body)
	if err != nil || got.Status != "available" || len(got.Ranks) != 1 {
		t.Fatalf("1.2 headroom ratio rejected: status=%s err=%v ranks=%d", got.Status, err, len(got.Ranks))
	}
	if got.Mode.CrossRankHeadroomRatio == nil || *got.Mode.CrossRankHeadroomRatio != 1.2 {
		t.Fatalf("ratio not preserved: %+v", got.Mode.CrossRankHeadroomRatio)
	}
}
