package dynamo

import (
	"fmt"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"
)

func TestDynamoPressureUsesBusiestLiveRank(t *testing.T) {
	got := snapshotFrom(t, &Dynamo{}, readyPool+`dynamo_frontend_active_requests{model="m"} 3
dynamo_frontend_router_worker_state{model="m",router_worker_id="a",state="available",worker_type="aggregated"} 1
dynamo_frontend_model_total_kv_blocks{model="m"} 100
dynamo_frontend_model_kv_cache_block_size{model="m"} 16
dynamo_frontend_worker_active_decode_blocks{worker_id="a",worker_type="aggregated",dp_rank="0"} 10
dynamo_frontend_worker_active_decode_blocks{worker_id="a",worker_type="aggregated",dp_rank="1"} 80
dynamo_frontend_worker_active_decode_blocks{worker_id="gone",worker_type="aggregated",dp_rank="0"} 99
dynamo_frontend_model_ready{model="other"} 1
dynamo_frontend_router_workers{model="other",state="available",worker_type="aggregated"} 1
dynamo_frontend_router_worker_state{model="other",router_worker_id="b",state="available",worker_type="aggregated"} 1
dynamo_frontend_active_requests{model="other"} 1
dynamo_frontend_worker_active_decode_blocks{worker_id="b",worker_type="aggregated",dp_rank="0"} 99
`)
	p := got.Models["m"].Pressure
	if p.KVUsage == nil || *p.KVUsage != 0.8 || p.HeadroomTokens == nil || *p.HeadroomTokens != 320 {
		t.Fatal("expected 80% usage and 20 free blocks of 16 tokens")
	}
	if other := got.Models["other"].Pressure; other.KVUsage != nil || other.HeadroomTokens != nil {
		t.Fatal("capacity leaked across models")
	}
}

func TestDynamoBlockAccounting(t *testing.T) {
	var full runtimemetrics.Rank
	setBlockUsage(&full, 129, 128, 64)
	if full.KVUsageRatio == nil || *full.KVUsageRatio != 1 || full.EstimatedUsedTokens == nil ||
		*full.EstimatedUsedTokens != 8192 || full.HeadroomTokens == nil || *full.HeadroomTokens != 0 {
		t.Fatal("block count above capacity was not capped consistently")
	}
}

func TestDynamoCapacityDuringRollout(t *testing.T) {
	// The model gauge follows the newest group and can outlive that group.
	const blue = readyPool + `dynamo_frontend_active_requests{model="m"} 6
dynamo_frontend_model_total_kv_blocks{model="m"} %d
dynamo_frontend_model_kv_cache_block_size{model="m"} 16
dynamo_frontend_router_worker_state{model="m",router_worker_id="a",state="available",worker_type="aggregated"} 1
dynamo_frontend_worker_active_decode_blocks{worker_id="a",worker_type="aggregated",dp_rank="0"} 80
`
	const green = `dynamo_frontend_router_workers{model="m",state="available",worker_type="aggregated",target_namespace="green"} 1
dynamo_frontend_router_worker_state{model="m",router_worker_id="b",state="available",worker_type="aggregated",target_namespace="green"} 1
dynamo_frontend_worker_active_decode_blocks{worker_id="b",worker_type="aggregated",dp_rank="0"} 20
`
	source := &Dynamo{}
	mixed := snapshotFrom(t, source, fmt.Sprintf(blue, 200)+green)
	m := mixed.Models["m"]
	if m.HealthyReplicas != 2 || m.Load != 3 || m.Pressure.KVUsage != nil || m.Pressure.HeadroomTokens != nil {
		t.Fatalf("expected both groups without a shared KV capacity: %+v", m)
	}
	if ranks := mixed.Scheduling["m"].Ranks; len(ranks) != 2 || ranks[0].CapacityTokens != nil || ranks[1].CapacityTokens != nil {
		t.Fatalf("expected both ranks without inferred capacity: %+v", ranks)
	}
	stale := snapshotFrom(t, source, fmt.Sprintf(blue, 200)).Models["m"]
	if stale.Pressure.KVUsage != nil || stale.Pressure.HeadroomTokens != nil {
		t.Fatal("used the withdrawn group's capacity")
	}
	fresh := snapshotFrom(t, source, fmt.Sprintf(blue, 100)).Models["m"]
	if fresh.Pressure.KVUsage == nil || *fresh.Pressure.KVUsage != 0.8 {
		t.Fatal("failed to use the remaining group's refreshed capacity")
	}
}
