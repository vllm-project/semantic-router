package routerreplay

import "github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"

// StageTimings are the stages a request went through, StageTiming one of
// them and UpstreamTiming its upstream call.
type (
	StageTimings   = store.StageTimings
	StageTiming    = store.StageTiming
	UpstreamTiming = store.UpstreamTiming
)

// How the session's routing memory was read or written.
const (
	MemoryLoadHit      = store.MemoryLoadHit
	MemoryLoadMiss     = store.MemoryLoadMiss
	MemoryUpdateStored = store.MemoryUpdateStored
	MemoryUpdateNewer  = store.MemoryUpdateNewer
	MemoryOutcomeError = store.MemoryOutcomeError
)

// UpdateStageTimings adds the stages timed after a record was written: the
// upstream call and the memory update.
func (r *Recorder) UpdateStageTimings(id string, timings StageTimings) error {
	ctx, cancel := r.replayOperationContext()
	defer cancel()
	return r.storage.UpdateStageTimings(ctx, id, timings)
}
