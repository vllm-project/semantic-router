package dynamo

import (
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"
)

func TestDynamoSchedulingPreservesModelScopeAndTokenUnits(t *testing.T) {
	got := snapshotFrom(t, &Dynamo{}, readyPool+`dynamo_frontend_active_requests{model="m"} 5
dynamo_frontend_router_worker_state{model="m",router_worker_id="a",state="available",worker_type="aggregated"} 1
dynamo_frontend_model_total_kv_blocks{model="m"} 100
dynamo_frontend_model_kv_cache_block_size{model="m"} 16
dynamo_frontend_worker_active_decode_blocks{worker_id="a",worker_type="aggregated",dp_rank="1"} 0
dynamo_frontend_worker_active_decode_blocks{worker_id="a",worker_type="aggregated",dp_rank="0"} 40
dynamo_frontend_worker_active_requests{worker_id="a",worker_type="aggregated",dp_rank="0",request_phase="prefill"} 1
dynamo_frontend_worker_active_requests{worker_id="a",worker_type="aggregated",dp_rank="0",request_phase="decode"} 2
dynamo_frontend_router_queue_pending_requests{model="m",worker_type="aggregated",policy_class="default"} 2
dynamo_frontend_model_ready{model="other"} 1
dynamo_frontend_router_workers{model="other",state="available",worker_type="aggregated"} 1
dynamo_frontend_router_worker_state{model="other",router_worker_id="b",state="available",worker_type="aggregated"} 1
dynamo_frontend_active_requests{model="other"} 1
dynamo_frontend_worker_active_decode_blocks{worker_id="b",worker_type="aggregated",dp_rank="0"} 99
`)
	s := got.Scheduling["m"]
	if s.Status != "available" || s.Scope != "frontend_model/rank" || s.ObservedAt == nil || !s.ObservedAt.Equal(got.ObservedAt) {
		t.Fatalf("wrong observation scope or timestamp: %+v", s)
	}
	if len(s.Ranks) != 2 || s.Ranks[0].TargetID != "a/0" || s.Ranks[1].TargetID != "a/1" {
		t.Fatalf("wrong rank membership or order: %+v", s.Ranks)
	}
	if other := got.Scheduling["other"].Ranks; len(other) != 1 || other[0].TargetID != "b/0" || other[0].CapacityTokens != nil {
		t.Fatalf("rank or capacity leaked across models: %+v", other)
	}
	r := s.Ranks[0]
	if r.DPRank == nil || *r.DPRank != 0 || r.RouterInFlightRequests == nil || *r.RouterInFlightRequests != 3 {
		t.Fatal("lost rank identity or phase bookings")
	}
	if r.CapacitySource != "dynamo_frontend_blocks" || r.CapacityTokens == nil || *r.CapacityTokens != 1600 ||
		r.EstimatedUsedTokens == nil || *r.EstimatedUsedTokens != 640 || r.HeadroomTokens == nil || *r.HeadroomTokens != 960 {
		t.Fatal("wrong block-to-token conversion")
	}
	pressure := got.Models["m"].Pressure
	if r.KVUsageRatio == nil || *r.KVUsageRatio != 0.4 || pressure.KVUsage == nil || *pressure.KVUsage != *r.KVUsageRatio ||
		pressure.HeadroomTokens == nil || *pressure.HeadroomTokens != *r.HeadroomTokens {
		t.Fatal("pool pressure disagrees with the busiest rank")
	}
	if r.RouterQueuedRequests != nil || r.BackendRunning != nil || r.BackendWaiting != nil || r.ObservationFresh != nil {
		t.Fatal("pool queue or frontend estimates leaked into rank-local observations")
	}
	r = s.Ranks[1]
	if r.DPRank == nil || *r.DPRank != 1 || r.EstimatedUsedTokens == nil || *r.EstimatedUsedTokens != 0 || r.RouterInFlightRequests != nil {
		t.Fatal("measured zero blocks and missing bookings must remain distinct")
	}
}

func TestDynamoBlockAccounting(t *testing.T) {
	for used, want := range map[int]uint64{0: 0, 1: 64, 43: 2752, 127: 8128, 128: 8192, 129: 8192} {
		var r runtimemetrics.Rank
		setBlockUsage(&r, used, 128, 64)
		if r.CapacityTokens == nil || r.EstimatedUsedTokens == nil || r.HeadroomTokens == nil || r.KVUsageRatio == nil ||
			*r.CapacityTokens != 8192 || *r.EstimatedUsedTokens != want ||
			*r.EstimatedUsedTokens+*r.HeadroomTokens != *r.CapacityTokens ||
			(1-*r.KVUsageRatio)*float64(*r.CapacityTokens) != float64(*r.HeadroomTokens) {
			t.Fatalf("inconsistent token estimates for %d blocks", used)
		}
	}
	var unknown, noSize runtimemetrics.Rank
	setBlockUsage(&unknown, 10, 0, 64)
	setBlockUsage(&noSize, 0, 100, 0)
	if unknown.KVUsageRatio != nil || unknown.HeadroomTokens != nil || noSize.KVUsageRatio == nil ||
		*noSize.KVUsageRatio != 0 || noSize.HeadroomTokens != nil {
		t.Fatal("unknown capacity or block size was treated as zero")
	}
}
