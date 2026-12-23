package extproc

import (
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
)

// routeStage is a stage of a request that Replay times.
type routeStage uint8

const (
	stageMemoryLoad routeStage = iota
	stageSignals
	stageDecision
	stageSessionPolicy
	stageSelection
	stageMemoryUpdate
	routeStageCount
)

// stageSpan is when a stage started and ended, from the request's arrival,
// and how it ended.
type stageSpan struct {
	start, end time.Duration
	outcome    string
	timed      bool
	written    bool
}

// stageClock times a request's stages on the monotonic clock, from its
// arrival (ProcessingStartTime). Its fields are fixed, so timing a request
// allocates nothing.
type stageClock struct {
	stages [routeStageCount]stageSpan
	// recorded is when the request's Replay record was written, which
	// Replay's offsets count from; dispatched is when the request went
	// upstream, and firstByte when the first response's headers came back.
	recorded, dispatched, firstByte                        time.Duration
	recordedSet, dispatchedSet, firstByteSet               bool
	firstEvent, firstReasoning, firstAnswer, firstToolItem time.Duration
	firstLiveRelease                                       time.Duration
	holdKeepalives                                         int
	// settled is whether the stages timed after the record was written were
	// added to it.
	settled bool
}

// timeStage records a stage that started at started and ends now.
func (ctx *RequestContext) timeStage(stage routeStage, started time.Time, outcome string) {
	if ctx == nil || ctx.ProcessingStartTime.IsZero() {
		return
	}
	ctx.stages.stages[stage] = stageSpan{
		start: started.Sub(ctx.ProcessingStartTime), end: time.Since(ctx.ProcessingStartTime), outcome: outcome, timed: true,
	}
}

// markDispatched records when the request went upstream.
func (ctx *RequestContext) markDispatched() {
	if ctx == nil || ctx.ProcessingStartTime.IsZero() || ctx.stages.dispatchedSet {
		return
	}
	ctx.stages.dispatched, ctx.stages.dispatchedSet = time.Since(ctx.ProcessingStartTime), true
}

// markFirstByte records when the first response's headers came back.
func (ctx *RequestContext) markFirstByte() {
	if ctx == nil || ctx.ProcessingStartTime.IsZero() || ctx.stages.firstByteSet {
		return
	}
	ctx.stages.firstByte, ctx.stages.firstByteSet = time.Since(ctx.ProcessingStartTime), true
}

// Observe the same neutral events as the stream reducer. A tool item ending
// is a protocol milestone, not proof that its arguments pass validation.
func (ctx *RequestContext) observeStreamTimings(events []llmprotocol.Event) {
	c := &ctx.stages
	if !c.dispatchedSet || len(events) == 0 || c.settled {
		return
	}
	var now time.Duration
	mark := func(dst *time.Duration) {
		if *dst == 0 {
			if now == 0 {
				now = time.Since(ctx.ProcessingStartTime)
			}
			*dst = now
		}
	}
	mark(&c.firstEvent)
	for _, event := range events {
		if event.Type == llmprotocol.EventOutputItemCompleted && ctx.SemanticStreamState != nil {
			if item := ctx.SemanticStreamState.items[event.ItemIndex]; item != nil && item.toolCall != nil {
				mark(&c.firstToolItem)
			}
		}
		if c.firstAnswer == 0 && streamEventCarriesAnswer(event) {
			mark(&c.firstAnswer)
		}
		if c.firstReasoning == 0 && (event.Type == llmprotocol.EventReasoningDelta ||
			event.Content != nil && event.Content.Kind == llmprotocol.ContentReasoning) && streamEventCarriesContent(event) {
			mark(&c.firstReasoning)
		}
	}
}

func (clock *stageClock) streamOffset(d time.Duration) *float64 {
	if d == 0 {
		return nil
	}
	offset := clock.offsetMS(d)
	return &offset
}

// stampReplayStages dates the record now and adds the stages timed so far,
// from that time.
func stampReplayStages(ctx *RequestContext, record *routerreplay.RoutingRecord) {
	now := time.Now()
	record.Timestamp = now.UTC()
	if ctx.ProcessingStartTime.IsZero() {
		return
	}
	clock := &ctx.stages
	clock.recorded, clock.recordedSet = now.Sub(ctx.ProcessingStartTime), true
	timings := clock.unwritten()
	if timings == (routerreplay.StageTimings{}) {
		return
	}
	if record.RouteDiagnostics == nil {
		record.RouteDiagnostics = &routerreplay.RouteDiagnostics{}
	}
	record.RouteDiagnostics.StageTimings = &timings
}

// settleReplayStages adds to the request's record the stages timed after it
// was written: the upstream call, from the dispatch until now, and the
// memory update.
func settleReplayStages(ctx *RequestContext, recorder *routerreplay.Recorder) {
	clock := &ctx.stages
	if clock.settled || !clock.recordedSet {
		return
	}
	clock.settled = true
	timings := clock.unwritten()
	if clock.dispatchedSet {
		end := time.Since(ctx.ProcessingStartTime)
		upstream := &routerreplay.UpstreamTiming{StageTiming: routerreplay.StageTiming{
			StartMS: clock.offsetMS(clock.dispatched), DurationMS: durationMS(end - clock.dispatched),
		}}
		if clock.firstByteSet {
			firstByte := clock.offsetMS(clock.firstByte)
			upstream.FirstByteMS = &firstByte
		}
		if ctx.IsStreamingResponse && ctx.TTFTRecorded {
			firstToken := clock.offsetMS(time.Duration(ctx.TTFTSeconds * float64(time.Second)))
			upstream.FirstTokenMS = &firstToken
		}
		upstream.FirstEventMS = clock.streamOffset(clock.firstEvent)
		upstream.FirstReasoningMS = clock.streamOffset(clock.firstReasoning)
		upstream.FirstAnswerMS = clock.streamOffset(clock.firstAnswer)
		upstream.FirstToolItemMS = clock.streamOffset(clock.firstToolItem)
		upstream.FirstLiveReleaseMS = clock.streamOffset(clock.firstLiveRelease)
		upstream.HoldKeepalives = clock.holdKeepalives
		timings.Upstream = upstream
	}
	if timings == (routerreplay.StageTimings{}) {
		return
	}
	if err := recorder.UpdateStageTimings(ctx.RouterReplayID, timings); err != nil {
		logging.ComponentErrorEvent("extproc", "router_replay_stage_timings_update_failed", map[string]interface{}{
			"request_id": ctx.RequestID,
			"replay_id":  ctx.RouterReplayID,
			"error":      err.Error(),
		})
	}
}

// unwritten are the stages timed and not yet added to the record, which it
// marks added.
func (clock *stageClock) unwritten() routerreplay.StageTimings {
	timing := func(stage routeStage) *routerreplay.StageTiming {
		span := &clock.stages[stage]
		if !span.timed || span.written {
			return nil
		}
		span.written = true
		return &routerreplay.StageTiming{StartMS: clock.offsetMS(span.start), DurationMS: durationMS(span.end - span.start), Outcome: span.outcome}
	}
	return routerreplay.StageTimings{
		MemoryLoad: timing(stageMemoryLoad), Signals: timing(stageSignals), Decision: timing(stageDecision),
		SessionPolicy: timing(stageSessionPolicy), Selection: timing(stageSelection), MemoryUpdate: timing(stageMemoryUpdate),
	}
}

// offsetMS is a time from the request's arrival as an offset from its
// record's timestamp.
func (clock *stageClock) offsetMS(at time.Duration) float64 {
	return durationMS(at - clock.recorded)
}

// durationMS is d in milliseconds, to the microsecond.
func durationMS(d time.Duration) float64 {
	return float64(d.Microseconds()) / 1000
}

// replaySkippedQuestions are the recipe's decision-model questions the
// request did not ask, with why, once it read its signals or a tool turn
// that held its decision skipped them; nil otherwise.
func (r *OpenAIRouter) replaySkippedQuestions(ctx *RequestContext) map[string]string {
	toolTurn := ctx.toolTurnHold != nil && !ctx.routingSignalsRead
	if !ctx.routingSignalsRead && !toolTurn {
		return nil
	}
	classifier := r.classifierForRequest(ctx)
	if classifier == nil {
		return nil
	}
	return classifier.SkippedQuestions(ctx.VSRSkippedQuestions, toolTurn)
}
