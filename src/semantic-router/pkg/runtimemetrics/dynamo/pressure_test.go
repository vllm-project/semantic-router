package dynamo

import (
	"fmt"
	"testing"
)

const twoWorkers = `dynamo_frontend_model_ready{model="m"} 1
dynamo_frontend_router_workers{model="m",state="available",worker_type="aggregated"} 2
dynamo_frontend_router_worker_state{model="m",router_worker_id="a",state="available",worker_type="aggregated"} 1
dynamo_frontend_router_worker_state{model="m",router_worker_id="b",state="available",worker_type="aggregated"} 1
dynamo_frontend_active_requests{model="m"} 12
dynamo_frontend_awaiting_first_token_requests{model="m"} 6
dynamo_frontend_worker_active_requests{worker_id="a",worker_type="aggregated",dp_rank="0",request_phase="prefill"} 1
dynamo_frontend_worker_active_requests{worker_id="a",worker_type="aggregated",dp_rank="0",request_phase="decode"} 2
dynamo_frontend_worker_active_requests{worker_id="b",worker_type="aggregated",dp_rank="0",request_phase="prefill"} 0
`

func TestDynamoLoadUsesCompleteBookings(t *testing.T) {
	partial := snapshotFrom(t, &Dynamo{}, twoWorkers).Models["m"]
	if partial.Load != 6 {
		t.Fatalf("partial bookings replaced frontend load: %+v", partial)
	}
	const complete = twoWorkers + `dynamo_frontend_worker_active_requests{worker_id="b",worker_type="aggregated",dp_rank="0",request_phase="decode"} 2
`
	// Five bookings overlap the twelve active requests.
	got := snapshotFrom(t, &Dynamo{}, complete).Models["m"]
	if got.Inflight != 12 || got.Load != 2.5 {
		t.Fatalf("wrong booking load: %+v", got)
	}
	if got.Pressure.QueuedRequests != nil {
		t.Fatal("missing scheduler queue was treated as observed")
	}
	got = snapshotFrom(t, &Dynamo{}, complete+`dynamo_frontend_router_queue_pending_requests{model="m",worker_type="aggregated",policy_class="default"} 4
dynamo_frontend_router_queue_pending_requests{model="m",worker_type="aggregated",policy_class="priority"} 3
`).Models["m"]
	if q := got.Pressure.QueuedRequests; q == nil || *q != 4 {
		t.Fatal("expected ceil((4+3)/2) pending requests per replica")
	}
}

func TestDynamoPreprocessingIsNotSchedulerBacklog(t *testing.T) {
	got := snapshotFrom(t, &Dynamo{}, readyPool+`dynamo_frontend_active_requests{model="m"} 8
dynamo_frontend_awaiting_first_token_requests{model="m"} 8
dynamo_frontend_queued_requests{model="m"} 8
dynamo_frontend_router_worker_state{model="m",router_worker_id="a",state="available",worker_type="aggregated"} 1
dynamo_frontend_worker_active_requests{worker_id="a",worker_type="aggregated",dp_rank="0",request_phase="prefill"} 0
dynamo_frontend_worker_active_requests{worker_id="a",worker_type="aggregated",dp_rank="0",request_phase="decode"} 0
dynamo_frontend_router_queue_pending_requests{model="m",worker_type="aggregated",policy_class="default"} 0
`)
	if q := got.Models["m"].Pressure.QueuedRequests; q == nil || *q != 0 {
		t.Fatal("expected an observed empty queue despite eight HTTP waiters")
	}
}

func TestDynamoPressureUsesBusiestLiveRank(t *testing.T) {
	got := snapshotFrom(t, &Dynamo{}, twoWorkers+`dynamo_frontend_model_total_kv_blocks{model="m"} 100
dynamo_frontend_model_kv_cache_block_size{model="m"} 64
dynamo_frontend_worker_active_decode_blocks{worker_id="a",worker_type="aggregated",dp_rank="0"} 10
dynamo_frontend_worker_active_decode_blocks{worker_id="b",worker_type="aggregated",dp_rank="0"} 80
dynamo_frontend_worker_active_decode_blocks{worker_id="gone",worker_type="aggregated",dp_rank="0"} 99
`)
	p := got.Models["m"].Pressure
	if p.KVUsage == nil || *p.KVUsage != 0.8 || p.HeadroomTokens == nil || *p.HeadroomTokens != 1280 {
		t.Fatal("expected 80% usage and 20 free blocks of 64 tokens")
	}
}

func TestDynamoDecodeLabel(t *testing.T) {
	got := snapshotFrom(t, &Dynamo{}, `dynamo_frontend_model_ready{model="m"} 1
dynamo_frontend_router_workers{model="m",worker_type="decode",state="available"} 1
dynamo_frontend_active_requests{model="m"} 2
dynamo_frontend_router_worker_state{model="m",router_worker_id="a",worker_type="decode",state="available"} 1
dynamo_frontend_worker_active_requests{worker_id="a",worker_type="decode",dp_rank="0",request_phase="prefill"} 0
dynamo_frontend_worker_active_requests{worker_id="a",worker_type="decode",dp_rank="0",request_phase="decode"} 1
dynamo_frontend_router_queue_pending_requests{model="m",worker_type="prefill",policy_class="default"} 99
dynamo_frontend_router_queue_pending_requests{model="m",worker_type="decode",policy_class="default"} 1
`).Models["m"]
	if got.Load != 1 || got.Pressure.QueuedRequests == nil || *got.Pressure.QueuedRequests != 1 {
		t.Fatalf("wrong decode pool: %+v", got)
	}
}

func TestDynamoCachedRatioUsesAlignedInterval(t *testing.T) {
	source := &Dynamo{}
	sample := func(start, hits, inputs, hitCount, inputCount int) *float64 {
		body := fmt.Sprintf(readyPool+`dynamo_frontend_active_requests{model="m"} 0
dynamo_frontend_metrics_start_time_seconds %d
dynamo_frontend_cached_tokens_sum{model="m"} %d
dynamo_frontend_input_sequence_tokens_sum{model="m"} %d
dynamo_frontend_cached_tokens_count{model="m"} %d
dynamo_frontend_input_sequence_tokens_count{model="m"} %d
`, start, hits, inputs, hitCount, inputCount)
		return snapshotFrom(t, source, body).Models["m"].Pressure.CachedPromptRatio
	}
	if sample(1, 10, 100, 4, 4) != nil || sample(1, 30, 200, 6, 6) != nil {
		t.Fatal("ratio requires a baseline and at least three new samples")
	}
	if ratio := sample(1, 90, 280, 9, 9); ratio == nil || *ratio != 0.75 {
		t.Fatal("expected (90-30)/(280-200) cached prompt tokens")
	}
	if sample(2, 120, 350, 12, 12) != nil || sample(2, 150, 420, 15, 16) != nil {
		t.Fatal("restart or mismatched histogram counts produced a ratio")
	}
	if sample(2, 200, 500, 20, 20) != nil {
		t.Fatal("misaligned scrape retained an old baseline")
	}
}
