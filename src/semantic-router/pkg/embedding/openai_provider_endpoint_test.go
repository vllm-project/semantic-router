package embedding

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
)

func TestOpenAICompatibleProviderEndpointPath(t *testing.T) {
	tests := []struct {
		name string
		base string
		want string
	}{
		{"encoded slash inside the prefix", "/gateway/tenant%2Fblue/v1", "/gateway/tenant%2Fblue/v1/embeddings"},
		{"encoded slash before a trailing slash", "/gateway/tenant%2F/", "/gateway/tenant%2F/embeddings"},
		{"complete URL after an encoded slash", "/a%2Fb/embeddings", "/a%2Fb/embeddings"},
		{"ordinary prefix", "/v1", "/v1/embeddings"},
		{"trailing slash", "/v1/", "/v1/embeddings"},
		{"encoded space", "/team%20blue/v1", "/team%20blue/v1/embeddings"},
		{"query string dropped", "/v1?api-version=2024-01-01", "/v1/embeddings"},
		{"complete URL", "/v1/embeddings", "/v1/embeddings"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var target atomic.Value
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				target.Store(r.RequestURI)
				writeEmbeddingResponse(t, w, [][]float64{{1, 0}})
			}))
			defer server.Close()

			provider := newTestOpenAIProvider(t, OpenAICompatibleConfig{BaseURL: server.URL + tt.base, Model: "embedding-model"})
			defer provider.Close()
			if _, err := provider.Embed(context.Background(), "hello"); err != nil {
				t.Fatalf("Embed() error = %v", err)
			}
			if got := target.Load(); got != tt.want {
				t.Errorf("request target = %q, want %q", got, tt.want)
			}
		})
	}
}
