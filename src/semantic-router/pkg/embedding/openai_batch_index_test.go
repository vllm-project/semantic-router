package embedding

import (
	"context"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
)

func TestOpenAICompatibleProviderBatchIndexes(t *testing.T) {
	tests := []struct {
		name        string
		body        string
		inputs      []string
		want        [][]float32
		wantErrPart string
	}{
		{
			name: "ordered",
			body: `{"data":[{"index":0,"embedding":[1,0]},{"index":1,"embedding":[0,1]}]}`,
			want: [][]float32{{1, 0}, {0, 1}},
		},
		{
			name: "reordered",
			body: `{"data":[{"index":1,"embedding":[0,1]},{"index":0,"embedding":[1,0]}]}`,
			want: [][]float32{{1, 0}, {0, 1}},
		},
		{
			name:        "duplicate zero",
			body:        `{"data":[{"index":0,"embedding":[1,0]},{"index":0,"embedding":[0,1]}]}`,
			wantErrPart: "duplicate embedding index 0",
		},
		{
			name:        "duplicate nonzero",
			body:        `{"data":[{"index":1,"embedding":[0,1]},{"index":1,"embedding":[1,0]}]}`,
			wantErrPart: "duplicate embedding index 1",
		},
		{
			name: "omitted indexes",
			body: `{"data":[{"embedding":[1,0]},{"embedding":[0,1]}]}`,
			want: [][]float32{{1, 0}, {0, 1}},
		},
		{
			name: "null indexes",
			body: `{"data":[{"index":null,"embedding":[1,0]},{"index":null,"embedding":[0,1]}]}`,
			want: [][]float32{{1, 0}, {0, 1}},
		},
		{
			name:        "omitted index collides with explicit index",
			body:        `{"data":[{"index":1,"embedding":[0,1]},{"embedding":[1,0]}]}`,
			wantErrPart: "duplicate embedding index 1",
		},
		{
			name:        "negative index",
			body:        `{"data":[{"index":0,"embedding":[1,0]},{"index":-1,"embedding":[0,1]}]}`,
			wantErrPart: "invalid embedding index -1",
		},
		{
			name:        "index equal to batch size",
			body:        `{"data":[{"index":0,"embedding":[1,0]},{"index":2,"embedding":[0,1]}]}`,
			wantErrPart: "invalid embedding index 2",
		},
		{
			name:   "single explicit index",
			body:   `{"data":[{"index":0,"embedding":[1,0]}]}`,
			inputs: []string{"single input"},
			want:   [][]float32{{1, 0}},
		},
		{
			name:   "single omitted index",
			body:   `{"data":[{"embedding":[1,0]}]}`,
			inputs: []string{"single input"},
			want:   [][]float32{{1, 0}},
		},
		{
			name:   "single null index",
			body:   `{"data":[{"index":null,"embedding":[1,0]}]}`,
			inputs: []string{"single input"},
			want:   [][]float32{{1, 0}},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(tt.body))
			}))
			defer server.Close()

			provider := newTestOpenAIProvider(t, OpenAICompatibleConfig{
				BaseURL:           server.URL,
				Model:             "embedding-model",
				ExpectedDimension: 2,
			})
			defer provider.Close()

			inputs := tt.inputs
			if inputs == nil {
				inputs = []string{"first input", "second input"}
			}
			vectors, err := provider.EmbedBatch(context.Background(), inputs)
			if tt.wantErrPart != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErrPart) || vectors != nil {
					t.Fatalf("EmbedBatch() = %v, %v; want nil vectors and an error containing %q", vectors, err, tt.wantErrPart)
				}
				return
			}
			if err != nil || !slices.EqualFunc(vectors, tt.want, slices.Equal[[]float32]) {
				t.Fatalf("EmbedBatch() = %v, %v; want vectors in input-index order %v", vectors, err, tt.want)
			}
		})
	}
}
