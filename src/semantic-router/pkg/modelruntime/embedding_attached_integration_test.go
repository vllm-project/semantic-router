package modelruntime

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelruntime/serving"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice/api"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice/runtimetest"
)

func TestGlobalServiceEmbeddingCacheSeparatesUnhashedAttachedModels(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	manager := modelservice.NewManager()
	t.Cleanup(func() { _ = manager.Shutdown(context.Background()) })
	text := t.Name() + " identical text"
	for _, model := range []struct {
		id        string
		dimension int
	}{
		{id: "model-a", dimension: 8},
		{id: "model-b", dimension: 4},
	} {
		fake := runtimetest.New(runtimetest.Model{
			ID: model.id, Embedding: &runtimetest.Embedder{Dimensions: []int{model.dimension}},
		})
		handler := fake.Handler()
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/v1/models" {
				handler.ServeHTTP(w, r)
				return
			}
			recorder := httptest.NewRecorder()
			handler.ServeHTTP(recorder, r)
			var list api.ModelList
			if err := json.Unmarshal(recorder.Body.Bytes(), &list); err != nil {
				t.Errorf("decode model list: %v", err)
				http.Error(w, "invalid model list", http.StatusInternalServerError)
				return
			}
			// The fixture supplies a digest by default; omit it on the wire.
			for i := range list.Data {
				list.Data[i].ModelSha256, list.Data[i].Revision = nil, nil
			}
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(recorder.Code)
			if err := json.NewEncoder(w).Encode(list); err != nil {
				t.Errorf("encode model list: %v", err)
			}
		}))
		t.Cleanup(server.Close)

		cfg := &config.RouterConfig{}
		cfg.EmbeddingDeployment = model.id
		cfg.VectorStore = &config.VectorStoreConfig{Enabled: true, BackendType: "memory"}
		cfg.ModelDeployments = map[string]config.ModelDeployment{
			model.id: {Provider: config.ModelRuntimeProvider, Endpoint: server.URL, Model: model.id},
		}
		lease, err := manager.Acquire(cfg)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = lease.Close() })
		prepared, err := PrepareOwnedGlobalServiceEmbeddings(ctx, cfg, serving.New(lease, nil))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = prepared.Close() })
		card, err := lease.Card(ctx, model.id)
		if err != nil {
			t.Fatal(err)
		}
		if card.ID != model.id || !card.Ready || card.ModelSHA256 != "" || card.Revision != "" {
			t.Fatalf("expected a ready unhashed %s card, got %+v", model.id, card)
		}
		provider, err := prepared.Default()
		if err != nil {
			t.Fatal(err)
		}
		// Exclude preparation warmup from the backend-call assertion.
		before := fake.Calls("embeddings")
		vector, err := provider.Embed(ctx, text)
		if err != nil {
			t.Fatal(err)
		}
		if provider.Dimension() != model.dimension || len(vector) != model.dimension {
			t.Errorf("%s: advertised width=%d, returned width=%d, want %d",
				model.id, provider.Dimension(), len(vector), model.dimension)
		}
		if calls := fake.Calls("embeddings") - before; calls != 1 {
			t.Errorf("%s: backend calls=%d, want 1", model.id, calls)
		}
		repeated, err := provider.Embed(ctx, text)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(vector, repeated) || fake.Calls("embeddings") != before+1 {
			t.Errorf("%s: repeated embedding did not reuse its own cached vector", model.id)
		}
	}
}
