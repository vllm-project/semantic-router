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

func gatewayRefusal() UpstreamError {
	return UpstreamError{
		Status: 400, ContentType: "application/json", Bytes: 220, WireFormat: "anthropic.messages.v1",
		Message: `Rejected "…" by policy`, Keys: []string{"message", "statusCode"}, Model: "claude-haiku",
	}
}

// checkUpstreamError fails unless the record holds the refusal beside the
// route diagnostics it was written with.
func checkUpstreamError(t *testing.T, got Record, decision string) {
	t.Helper()
	if got.RouteDiagnostics == nil || got.RouteDiagnostics.UpstreamError == nil {
		t.Fatalf("record %s has no upstream error", got.ID)
	}
	if want := gatewayRefusal(); !reflect.DeepEqual(*got.RouteDiagnostics.UpstreamError, want) {
		gotJSON, _ := json.Marshal(got.RouteDiagnostics.UpstreamError)
		wantJSON, _ := json.Marshal(want)
		t.Fatalf("upstream error = %s, want %s", gotJSON, wantJSON)
	}
	if got.RouteDiagnostics.Decision != decision {
		t.Fatalf("the update changed the route diagnostics: %+v", got.RouteDiagnostics)
	}
}

// The upstream error joins the route diagnostics a record was written with,
// in the memory and Redis stores alike, and a record written without them
// gets them. A copy read before the update keeps what it had.
func TestUpstreamErrorJoinsTheRouteDiagnostics(t *testing.T) {
	ctx := context.Background()
	for name, storage := range map[string]Storage{"memory": NewMemoryStore(10, 0), "redis": newMiniRedisStore(t)} {
		t.Run(name, func(t *testing.T) {
			at := time.Unix(1700000000, 0).UTC()
			routed, err := storage.Add(ctx, Record{ID: "routed-" + name, Timestamp: at, RouteDiagnostics: &RouteDiagnostics{Decision: "work"}})
			if err != nil {
				t.Fatal(err)
			}
			bare, err := storage.Add(ctx, Record{ID: "bare-" + name, Timestamp: at})
			if err != nil {
				t.Fatal(err)
			}
			before, _, _ := storage.Get(ctx, routed)
			for _, id := range []string{routed, bare} {
				if err = storage.UpdateUpstreamError(ctx, id, gatewayRefusal()); err != nil {
					t.Fatal(err)
				}
			}
			if before.RouteDiagnostics.UpstreamError != nil {
				t.Fatal("the update changed a copy read before it")
			}
			got, _, _ := storage.Get(ctx, routed)
			checkUpstreamError(t, got, "work")
			got.RouteDiagnostics.UpstreamError.Keys[0] = "changed"
			if again, _, _ := storage.Get(ctx, routed); again.RouteDiagnostics.UpstreamError.Keys[0] != "message" {
				t.Fatal("a read record shares its upstream error's keys with the store")
			}
			got, _, _ = storage.Get(ctx, bare)
			checkUpstreamError(t, got, "")
			if err = storage.UpdateUpstreamError(ctx, "missing", gatewayRefusal()); err == nil {
				t.Fatal("an upstream error for an unknown record is an error")
			}
		})
	}
}

// PostgreSQL sets the upstream error in the record's route diagnostics,
// keeping the rest of them, and gives route diagnostics to a record written
// without them.
// StorageIntegration: postgres
func TestPostgresUpstreamErrorIntegration(t *testing.T) {
	storagetest.Require(t, "postgres")
	raw := os.Getenv("ROUTER_REPLAY_TEST_POSTGRES_CONFIG")
	if raw == "" {
		storagetest.Unavailable(t, "postgres", "set ROUTER_REPLAY_TEST_POSTGRES_CONFIG to run against PostgreSQL")
	}
	var cfg PostgresConfig
	if err := json.Unmarshal([]byte(raw), &cfg); err != nil {
		t.Fatal("ROUTER_REPLAY_TEST_POSTGRES_CONFIG must be a JSON PostgresConfig")
	}
	cfg.TableName = fmt.Sprintf("replay_upstream_error_%d", time.Now().UnixNano())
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
	routed, err := storage.Add(ctx, Record{ID: "routed", Timestamp: at, RouteDiagnostics: &RouteDiagnostics{Decision: "work"}})
	if err != nil {
		t.Fatal(err)
	}
	bare, err := storage.Add(ctx, Record{ID: "bare", Timestamp: at})
	if err != nil {
		t.Fatal(err)
	}
	for _, id := range []string{routed, bare} {
		if err = storage.UpdateUpstreamError(ctx, id, gatewayRefusal()); err != nil {
			t.Fatal(err)
		}
	}
	got, _, err := storage.Get(ctx, routed)
	if err != nil {
		t.Fatal(err)
	}
	checkUpstreamError(t, got, "work")
	if got, _, err = storage.Get(ctx, bare); err != nil {
		t.Fatal(err)
	}
	checkUpstreamError(t, got, "")
	if err = storage.UpdateUpstreamError(ctx, "missing", gatewayRefusal()); err == nil {
		t.Fatal("an upstream error for an unknown record is an error")
	}
}
