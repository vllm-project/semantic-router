package gateway

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// A keyed listener that serves Chat and systemone answers GET /v1/models with
// both listings: the systemone handler checks the listener's key itself, so
// the credential must reach it.
func TestKeyedListenerListsSystemOneModels(t *testing.T) {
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
		APIKeys:        []string{"key"},
		Models:         []string{"llm-a"},
		ListsLLM:       true,
		ListsSystemOne: true,
		SystemOne: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if !newAPIKeys([]string{"key"}).check(r) {
				writeUnauthorized(w)
				return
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

	denied := httptest.NewRecorder()
	handler.ServeHTTP(denied, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	if denied.Code != http.StatusUnauthorized {
		t.Fatalf("no key = %d", denied.Code)
	}
}

// A trailing slash names the same model list, so the listing is not sent to
// the listener's API gate as a path it does not serve.
func TestModelsListingIgnoresATrailingSlash(t *testing.T) {
	p := &fakeProcessor{}
	u := &fakeUpstream{resp: okUpstream(`{"object":"list","data":[]}`, http.Header{"Content-Type": {"application/json"}})}
	var gated []string
	h, err := NewHandler(Options{Serving: Static(Serving{
		Engine:   routing.NewEngine(p, routing.DefaultOptions),
		Upstream: u,
		Gate: func(path string) ([]string, string, bool) {
			gated = append(gated, path)
			return nil, `listener "http-8899" does not serve ` + path, false
		},
	})})
	if err != nil {
		t.Fatal(err)
	}
	recorder := httptest.NewRecorder()
	h.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, "/v1/models/", nil))
	if recorder.Code != http.StatusOK {
		t.Fatalf("GET /v1/models/ status = %d, want %d", recorder.Code, http.StatusOK)
	}
	if len(gated) != 0 {
		t.Fatalf("the listing reached the API gate: %v", gated)
	}
}
