package dynamo

import (
	"fmt"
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
	if r.KVUsageRatio == nil || *r.KVUsageRatio != 0.4 {
		t.Fatal("expected 40 of 100 blocks in use")
	}
	if r.RouterQueuedRequests != nil {
		t.Fatal("pool queue was copied to a rank")
	}
	r = s.Ranks[1]
	if r.DPRank == nil || *r.DPRank != 1 || r.EstimatedUsedTokens == nil || *r.EstimatedUsedTokens != 0 || r.RouterInFlightRequests != nil {
		t.Fatal("measured zero blocks and missing bookings must remain distinct")
	}
}

func TestDynamoBlockAccounting(t *testing.T) {
	var full runtimemetrics.Rank
	setBlockUsage(&full, 129, 128, 64)
	if full.KVUsageRatio == nil || *full.KVUsageRatio != 1 || full.EstimatedUsedTokens == nil ||
		*full.EstimatedUsedTokens != 8192 || full.HeadroomTokens == nil || *full.HeadroomTokens != 0 {
		t.Fatal("block count above capacity was not capped consistently")
	}
	var unknown, noSize runtimemetrics.Rank
	setBlockUsage(&unknown, 10, 0, 64)
	setBlockUsage(&noSize, 0, 100, 0)
	if unknown.KVUsageRatio != nil || unknown.HeadroomTokens != nil || noSize.KVUsageRatio == nil ||
		*noSize.KVUsageRatio != 0 || noSize.HeadroomTokens != nil {
		t.Fatal("unknown capacity or block size was treated as zero")
	}
}

func TestDynamoMultiGroupCapacityIsUnknown(t *testing.T) {
	// The last group reports 200 blocks. A may have only 100, so reporting
	// 80/200 usage and 1,920 tokens of headroom for A would be misleading.
	got := snapshotFrom(t, &Dynamo{}, `dynamo_frontend_model_ready{model="m"} 1
dynamo_frontend_active_requests{model="m"} 6
dynamo_frontend_router_workers{model="m",state="available",worker_type="decode",target_namespace="blue"} 1
dynamo_frontend_router_workers{model="m",state="available",worker_type="decode",target_namespace="green"} 1
dynamo_frontend_router_worker_state{model="m",state="available",worker_type="decode",target_namespace="blue",router_worker_id="a"} 1
dynamo_frontend_router_worker_state{model="m",state="available",worker_type="decode",target_namespace="green",router_worker_id="b"} 1
dynamo_frontend_model_total_kv_blocks{model="m"} 200
dynamo_frontend_model_kv_cache_block_size{model="m"} 16
dynamo_frontend_worker_active_decode_blocks{worker_id="a",worker_type="decode",dp_rank="0"} 80
dynamo_frontend_worker_active_decode_blocks{worker_id="b",worker_type="decode",dp_rank="0"} 20
dynamo_frontend_worker_active_requests{worker_id="a",worker_type="decode",dp_rank="0",request_phase="prefill"} 1
dynamo_frontend_worker_active_requests{worker_id="a",worker_type="decode",dp_rank="0",request_phase="decode"} 2
dynamo_frontend_router_queue_pending_requests{model="m",worker_type="decode",policy_class="default"} 3
`)
	m := got.Models["m"]
	if m.Pressure.KVUsage != nil || m.Pressure.HeadroomTokens != nil {
		t.Fatal("multiple groups shared a model-level KV capacity")
	}
	if m.HealthyReplicas != 2 || m.Load != 3 || m.Pressure.QueuedRequests == nil || *m.Pressure.QueuedRequests != 2 {
		t.Fatalf("lost independent pool metrics: %+v", m)
	}
	ranks := got.Scheduling["m"].Ranks
	if len(ranks) != 2 || ranks[0].RouterInFlightRequests == nil || *ranks[0].RouterInFlightRequests != 3 {
		t.Fatalf("lost rank bookings: %+v", ranks)
	}
	for _, r := range ranks {
		if r.KVUsageRatio != nil || r.HeadroomTokens != nil || r.CapacityTokens != nil || r.EstimatedUsedTokens != nil || r.CapacitySource != "" {
			t.Fatalf("inferred capacity for %s", r.TargetID)
		}
	}
}

func TestDynamoCapacityAfterGroupWithdrawal(t *testing.T) {
	source := &Dynamo{}
	const single = readyPool + `dynamo_frontend_metrics_start_time_seconds %d
dynamo_frontend_model_total_kv_blocks{model="m"} %d
dynamo_frontend_model_kv_cache_block_size{model="m"} 16
dynamo_frontend_active_requests{model="m"} 2
dynamo_frontend_router_worker_state{model="m",state="available",worker_type="aggregated",router_worker_id="a"} 1
dynamo_frontend_worker_active_decode_blocks{worker_id="a",worker_type="aggregated",dp_rank="0"} 80
`
	const rolling = `dynamo_frontend_router_workers{model="m",state="pending",worker_type="aggregated",target_namespace="green"} 1
`
	const prefill = `dynamo_frontend_router_workers{model="m",state="available",worker_type="prefill"} 1
`
	for _, tc := range []struct {
		name         string
		start, total int
		extra        string
		known        bool
	}{
		{"initial", 1, 100, "", true},
		{"overlap", 1, 200, rolling, false},
		{"stale after withdrawal", 1, 200, "", false},
		{"new capacity", 1, 100, "", true},
		{"other role", 1, 100, prefill, false},
		{"frontend restarted", 2, 100, "", true},
	} {
		m := snapshotFrom(t, source, fmt.Sprintf(single, tc.start, tc.total)+tc.extra).Models["m"]
		if (m.Pressure.KVUsage != nil) != tc.known || (m.Pressure.HeadroomTokens != nil) != tc.known {
			t.Errorf("%s: expected known=%t, got %+v", tc.name, tc.known, m.Pressure)
		}
	}
}
