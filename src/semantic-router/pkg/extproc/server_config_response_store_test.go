package extproc

import (
	"context"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelruntime/binding"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
)

func responseStoreRouter(cfg *config.RouterConfig, maxResponses int) *OpenAIRouter {
	cfg.ResponseAPI = config.ResponseAPIConfig{Enabled: true, StoreBackend: "memory", TTLSeconds: 3600, MaxResponses: maxResponses}
	return &OpenAIRouter{Config: cfg, resources: newResourceScope(), ResponseAPIFilter: createResponseAPIFilter(cfg)}
}

// A file reload that keeps the Responses settings keeps every stored response, so a
// previous_response_id chain goes on across it; changed settings start a new store.
func TestFileReloadKeepsStoredResponses(t *testing.T) {
	for _, tc := range []struct {
		name         string
		maxResponses int
		kept         bool
	}{
		{name: "same settings", maxResponses: 100, kept: true},
		{name: "changed settings", maxResponses: 50, kept: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server, _, path := newLifecycleTestServer(t)
			stubPassingReload(t)
			ctx := context.Background()
			if err := server.service.swapSnapshot(responseStoreRouter(&config.RouterConfig{}, 100), server.service.Snapshot(), nil); err != nil {
				t.Fatalf("swapSnapshot() error = %v", err)
			}
			stored := &responseapi.StoredResponse{ID: "resp_chain_root", Model: "worker", Status: "completed"}
			if err := server.service.GetRouter().ResponseAPIFilter.store.StoreResponse(ctx, stored); err != nil {
				t.Fatalf("StoreResponse() error = %v", err)
			}

			candidate := &config.RouterConfig{}
			writeReloadTestDocument(t, path, "candidate", candidate)
			parseReloadConfig = func(string) (*config.RouterConfig, error) { return candidate, nil }
			buildReloadRouter = func(cfg *config.RouterConfig, _ ...*binding.Pool) (*OpenAIRouter, error) {
				return responseStoreRouter(cfg, tc.maxResponses), nil
			}
			if err := server.reloadRouterFromFile(path); err != nil {
				t.Fatalf("reloadRouterFromFile() error = %v", err)
			}

			next := server.service.GetRouter()
			if next.Config != candidate {
				t.Fatal("the reload did not publish the candidate")
			}
			got, err := next.ResponseAPIFilter.store.GetResponse(ctx, stored.ID)
			if tc.kept && (err != nil || got == nil || got.ID != stored.ID) {
				t.Fatalf("GetResponse() after the reload = %v, %v; want the stored response", got, err)
			}
			if !tc.kept && err == nil {
				t.Fatalf("GetResponse() after a settings change = %v; want a new, empty store", got)
			}
		})
	}
}
