package store

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/testutil/storagetest"
)

// openRouterAnswer is a call OpenRouter answered, with the model and provider
// its reply names.
func openRouterAnswer() UpstreamAttribution {
	return UpstreamAttribution{
		Backend: "routed-nano_openrouter", Provider: "openrouter", Model: "openrouter/auto",
		Reported: ReportedIdentity{Model: "openai/gpt-4.1-nano", Provider: "OpenAI"},
	}
}

// checkUpstreamAttribution fails unless the record holds the answer beside
// the route diagnostics it was written with.
func checkUpstreamAttribution(t *testing.T, got Record, decision string) {
	t.Helper()
	if got.RouteDiagnostics == nil || got.RouteDiagnostics.Upstream == nil {
		t.Fatalf("record %s names no upstream", got.ID)
	}
	if *got.RouteDiagnostics.Upstream != openRouterAnswer() {
		gotJSON, _ := json.Marshal(got.RouteDiagnostics.Upstream)
		t.Fatalf("upstream = %s, want %+v", gotJSON, openRouterAnswer())
	}
	if got.RouteDiagnostics.Decision != decision {
		t.Fatalf("the update changed the route diagnostics: %+v", got.RouteDiagnostics)
	}
}

// The upstream joins the route diagnostics a record was written with, in the
// memory and Redis stores alike, and a record written without them gets them.
// A copy read before the update keeps what it had.
func TestUpstreamAttributionJoinsTheRouteDiagnostics(t *testing.T) {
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
				if err = storage.UpdateUpstreamAttribution(ctx, id, openRouterAnswer()); err != nil {
					t.Fatal(err)
				}
			}
			if before.RouteDiagnostics.Upstream != nil {
				t.Fatal("the update changed a copy read before it")
			}
			got, _, _ := storage.Get(ctx, routed)
			checkUpstreamAttribution(t, got, "work")
			got.RouteDiagnostics.Upstream.Reported.Provider = "changed"
			if again, _, _ := storage.Get(ctx, routed); again.RouteDiagnostics.Upstream.Reported.Provider != "OpenAI" {
				t.Fatal("a read record shares its upstream with the store")
			}
			got, _, _ = storage.Get(ctx, bare)
			checkUpstreamAttribution(t, got, "")
			if err = storage.UpdateUpstreamAttribution(ctx, "missing", openRouterAnswer()); err == nil {
				t.Fatal("an upstream for an unknown record is an error")
			}
		})
	}
}

// PostgreSQL sets the upstream in the record's route diagnostics beside an
// upstream error it already holds, and gives route diagnostics to a record
// written without them.
// StorageIntegration: postgres
func TestPostgresUpstreamAttributionIntegration(t *testing.T) {
	storagetest.Require(t, "postgres")
	raw := os.Getenv("ROUTER_REPLAY_TEST_POSTGRES_CONFIG")
	if raw == "" {
		storagetest.Unavailable(t, "postgres", "set ROUTER_REPLAY_TEST_POSTGRES_CONFIG to run against PostgreSQL")
	}
	var cfg PostgresConfig
	if err := json.Unmarshal([]byte(raw), &cfg); err != nil {
		t.Fatal("ROUTER_REPLAY_TEST_POSTGRES_CONFIG must be a JSON PostgresConfig")
	}
	cfg.TableName = fmt.Sprintf("replay_upstream_%d", time.Now().UnixNano())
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
	if err = storage.UpdateUpstreamError(ctx, routed, gatewayRefusal()); err != nil {
		t.Fatal(err)
	}
	for _, id := range []string{routed, bare} {
		if err = storage.UpdateUpstreamAttribution(ctx, id, openRouterAnswer()); err != nil {
			t.Fatal(err)
		}
	}
	got, _, err := storage.Get(ctx, routed)
	if err != nil {
		t.Fatal(err)
	}
	checkUpstreamAttribution(t, got, "work")
	checkUpstreamError(t, got, "work")
	if got, _, err = storage.Get(ctx, bare); err != nil {
		t.Fatal(err)
	}
	checkUpstreamAttribution(t, got, "")
	if err = storage.UpdateUpstreamAttribution(ctx, "missing", openRouterAnswer()); err == nil {
		t.Fatal("an upstream for an unknown record is an error")
	}
}
