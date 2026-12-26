package gateway

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// Both namespaces see the same Bearer header when serving the combined listing.
func TestListenerListsSystemOneModels(t *testing.T) {
	p := &fakeProcessor{effects: map[routing.Phase][]*routing.Effect{
		routing.PhaseRequestHeaders: {{Immediate: &routing.ImmediateResponse{
			Status: http.StatusOK,
			Header: &routing.HeaderMutation{Set: []routing.HeaderOption{set("content-type", "application/json")}},
			Body:   []byte(`{"object":"list","data":[{"id":"llm-a"}]}`),
		}}},
	}}
	handler, err := NewHandler(Options{Serving: Static(Serving{
		Engine:         routing.NewEngine(p, routing.DefaultOptions),
		Upstream:       &fakeUpstream{resp: okUpstream("unused", http.Header{})},
		Models:         []string{"llm-a"},
		ListsLLM:       true,
		ListsSystemOne: true,
		SystemOne: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Header.Get("Authorization") != "Bearer key" {
				t.Error("System One lost the caller credential")
			}
			_, _ = w.Write([]byte(`{"models":[{"name":"systemone/auto"}]}`))
		}),
	})})
	if err != nil {
		t.Fatal(err)
	}
	request := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	request.Header.Set("Authorization", "Bearer key")
	response := httptest.NewRecorder()
	handler.ServeHTTP(response, request)
	body := response.Body.String()
	if response.Code != http.StatusOK || !strings.Contains(body, "llm-a") || !strings.Contains(body, "systemone/auto") {
		t.Fatalf("listing = %d %s", response.Code, body)
	}
	if got := response.Header().Get("Cache-Control"); got != "no-store" {
		t.Fatalf("merged listing has Cache-Control %q, want no-store", got)
	}
}
