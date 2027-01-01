package store

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"reflect"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/testutil/storagetest"
)

// routedStages are the stages a record is written with, and laterStages the
// ones timed after it was written.
func routedStages() *StageTimings {
	return &StageTimings{
		MemoryLoad: &StageTiming{StartMS: -14.25, DurationMS: 0.31, Outcome: MemoryLoadHit},
		Signals:    &StageTiming{StartMS: -13.9, DurationMS: 12.5},
	}
}

func laterStages() StageTimings {
	firstByte := 410.5
	return StageTimings{
		Upstream:     &UpstreamTiming{StageTiming: StageTiming{StartMS: 0.2, DurationMS: 820.75}, FirstByteMS: &firstByte},
		MemoryUpdate: &StageTiming{StartMS: 815.1, DurationMS: 0.42, Outcome: MemoryUpdateStored},
	}
}

// checkStages fails unless the record holds the routed stages, when it was
// written with them, and the later ones.
func checkStages(t *testing.T, got Record, routed bool) {
	t.Helper()
	if got.RouteDiagnostics == nil || got.RouteDiagnostics.StageTimings == nil {
		t.Fatalf("record %s has no stage timings", got.ID)
	}
	want := laterStages()
	if routed {
		want.MemoryLoad, want.Signals = routedStages().MemoryLoad, routedStages().Signals
	}
	if timings := *got.RouteDiagnostics.StageTimings; !reflect.DeepEqual(timings, want) {
		gotJSON, _ := json.Marshal(timings)
		wantJSON, _ := json.Marshal(want)
		t.Fatalf("stage timings = %s, want %s", gotJSON, wantJSON)
	}
}

// The stages timed after a record was written join the ones written with it,
// in the memory and Redis stores alike, and a record written without route
// diagnostics gets them.
func TestStageTimingsJoinTheStagesARecordWasWrittenWith(t *testing.T) {
	ctx := context.Background()
	for name, storage := range map[string]Storage{"memory": NewMemoryStore(10, 0), "redis": newMiniRedisStore(t)} {
		t.Run(name, func(t *testing.T) {
			at := time.Unix(1700000000, 0).UTC()
			timed, err := storage.Add(ctx, Record{
				ID: "timed-" + name, Timestamp: at, RouteDiagnostics: &RouteDiagnostics{Decision: "work", StageTimings: routedStages()},
			})
			if err != nil {
				t.Fatal(err)
			}
			bare, err := storage.Add(ctx, Record{ID: "bare-" + name, Timestamp: at})
			if err != nil {
				t.Fatal(err)
			}
			for _, id := range []string{timed, bare} {
				if err = storage.UpdateStageTimings(ctx, id, laterStages()); err != nil {
					t.Fatal(err)
				}
			}
			got, _, _ := storage.Get(ctx, timed)
			checkStages(t, got, true)
			if got.RouteDiagnostics.Decision != "work" {
				t.Fatalf("the update dropped the route diagnostics: %+v", got.RouteDiagnostics)
			}
			got, _, _ = storage.Get(ctx, bare)
			checkStages(t, got, false)
			if err = storage.UpdateStageTimings(ctx, "missing", laterStages()); err == nil {
				t.Fatal("stage timings for an unknown record are an error")
			}
		})
	}
}

// PostgreSQL adds the stages timed later to the stage timings in the record's
// route diagnostics, keeping the ones written with it, and gives route
// diagnostics to a record written without them.
// StorageIntegration: postgres
func TestPostgresStageTimingsIntegration(t *testing.T) {
	storagetest.Require(t, "postgres")
	raw := os.Getenv("ROUTER_REPLAY_TEST_POSTGRES_CONFIG")
	if raw == "" {
		storagetest.Unavailable(t, "postgres", "set ROUTER_REPLAY_TEST_POSTGRES_CONFIG to run against PostgreSQL")
	}
	var cfg PostgresConfig
	if err := json.Unmarshal([]byte(raw), &cfg); err != nil {
		t.Fatal("ROUTER_REPLAY_TEST_POSTGRES_CONFIG must be a JSON PostgresConfig")
	}
	cfg.TableName = fmt.Sprintf("replay_stages_%d", time.Now().UnixNano())
	storage, err := NewPostgresStore(&cfg, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	t.Cleanup(func() {
		//nolint:gosec // the generated table name was validated by NewPostgresStore
		if _, dropErr := storage.db.ExecContext(ctx, "DROP TABLE IF EXISTS "+cfg.TableName); dropErr != nil {
			t.Errorf("drop owned test table: %v", dropErr)
		}
		_ = storage.Close()
	})
	at := time.Unix(1700000000, 0).UTC()
	timed, err := storage.Add(ctx, Record{
		ID: "timed", Timestamp: at, RouteDiagnostics: &RouteDiagnostics{Decision: "work", StageTimings: routedStages()},
	})
	if err != nil {
		t.Fatal(err)
	}
	bare, err := storage.Add(ctx, Record{ID: "bare", Timestamp: at})
	if err != nil {
		t.Fatal(err)
	}
	for _, id := range []string{timed, bare} {
		if err = storage.UpdateStageTimings(ctx, id, laterStages()); err != nil {
			t.Fatal(err)
		}
	}
	got, _, err := storage.Get(ctx, timed)
	if err != nil {
		t.Fatal(err)
	}
	checkStages(t, got, true)
	if got.RouteDiagnostics.Decision != "work" {
		t.Fatalf("the update dropped the route diagnostics: %+v", got.RouteDiagnostics)
	}
	if got, _, err = storage.Get(ctx, bare); err != nil {
		t.Fatal(err)
	}
	checkStages(t, got, false)
	if err = storage.UpdateStageTimings(ctx, "missing", laterStages()); err == nil {
		t.Fatal("stage timings for an unknown record are an error")
	}
}
