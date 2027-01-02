package extproc

import (
	"context"
	"testing"

	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

// askedStore counts how often a record is read back.
type askedStore struct {
	store.Storage
	reads int
}

func (s *askedStore) Get(ctx context.Context, id string) (store.Record, bool, error) {
	s.reads++
	return s.Storage.Get(ctx, id)
}

// A request waits for its record to be written before its model is asked. It
// does not wait for the same record to be read back for a log line.
func TestTheStartOfARecordIsLoggedWithoutReadingItBack(t *testing.T) {
	core, logs := observer.New(zapcore.InfoLevel)
	defer zap.ReplaceGlobals(zap.New(core))()
	records := &askedStore{Storage: store.NewMemoryStore(10, 0)}
	ctx := &RequestContext{RequestID: "req-1"}
	if !persistReplayRecord(ctx, routerreplay.NewRecorder(records), routerreplay.RoutingRecord{RequestID: "req-1", Decision: "keep", SelectedModel: "model-b"}) {
		t.Fatal("not recorded")
	}
	if records.reads != 0 {
		t.Errorf("the record was read back %d times before the model is asked", records.reads)
	}
	lines := logs.FilterMessage("router_replay_start").All()
	if len(lines) != 1 {
		t.Fatalf("%d lines for the start", len(lines))
	}
	fields := lines[0].ContextMap()
	if ctx.RouterReplayID == "" || fields["replay_id"] != ctx.RouterReplayID || fields["selected_model"] != "model-b" || fields["lifecycle_state"] != store.LifecycleInProgress {
		t.Errorf("the line says %v, and the record is %q", fields, ctx.RouterReplayID)
	}
}
