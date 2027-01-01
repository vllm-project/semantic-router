package gateway

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/systemone"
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

// Use the real System One handler, whose model-list path match is exact.
func TestModelsListingCatalogWithTrailingSlash(t *testing.T) {
	cfg := &config.RouterConfig{}
	cfg.ModelDeployments = map[string]config.ModelDeployment{"private": {Provider: config.ModelRuntimeProvider, Artifact: "vllm-sr/test"}}
	listener := &config.Listener{APIKeys: []string{"key"}, APIs: config.ListenerAPIs{"systemone": {Schema: "vllm-sr/4.0", Models: []string{"vllm-sr/test"}}}}
	for _, tc := range []struct {
		name                string
		llm, native, engine bool
	}{
		{"llm", true, false, false},
		{"native", false, true, false},
		{"engine", false, true, true},
		{"mixed", true, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := &fakeProcessor{}
			u := &fakeUpstream{resp: okUpstream(`{"object":"list","data":[{"id":"llm-a"}]}`, http.Header{"Content-Type": {"application/json"}})}
			var native http.Handler
			if tc.native {
				real := systemone.Handler(cfg, listener, nil, systemone.ClientAuth{})
				native = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if r.URL.RawQuery != "probe=1" || r.RequestURI != r.URL.RequestURI() {
						t.Errorf("native request lost query/path: %s", r.RequestURI)
					}
					real.ServeHTTP(w, r)
				})
			}
			h, err := NewHandler(Options{Serving: Static(Serving{
				Engine: routing.NewEngine(p, routing.DefaultOptions), Upstream: u,
				APIKeys: []string{"key"}, ListsLLM: tc.llm, ListsSystemOne: tc.native,
				RoutingDisabled: tc.engine, SystemOne: native,
				APIPath: func(path string) string { return strings.TrimPrefix(path, "/mount") },
				Gate:    func(path string) ([]string, string, bool) { return nil, "not served", false },
			})})
			if err != nil {
				t.Fatal(err)
			}
			request := func(method, path, key string) *httptest.ResponseRecorder {
				r := httptest.NewRequest(method, path, nil)
				if key != "" {
					r.Header.Set("Authorization", "Bearer "+key)
				}
				w := httptest.NewRecorder()
				h.ServeHTTP(w, r)
				if r.URL.Path != strings.SplitN(path, "?", 2)[0] {
					t.Fatalf("client URL rewritten: %s", r.URL.Path)
				}
				return w
			}
			var canonical map[string]any
			for _, path := range []string{"/mount/v1/models?probe=1", "/mount/v1/models/?probe=1"} {
				w := request(http.MethodGet, path, "key")
				var catalog map[string]any
				if w.Code != http.StatusOK || json.Unmarshal(w.Body.Bytes(), &catalog) != nil {
					t.Fatalf("%s: %d %s", path, w.Code, w.Body.String())
				}
				if canonical == nil {
					canonical = catalog
					if tc.llm && !strings.Contains(w.Body.String(), "llm-a") {
						t.Fatal("LLM missing")
					}
					if tc.native && !strings.Contains(w.Body.String(), `"name":"vllm-sr/test"`) {
						t.Fatalf("native missing: %s", w.Body.String())
					}
				} else if !reflect.DeepEqual(canonical, catalog) {
					t.Fatalf("%s catalog differs: %v, want %v", path, catalog, canonical)
				}
				if w := request(http.MethodGet, path, "wrong"); w.Code != http.StatusUnauthorized {
					t.Fatalf("%s invalid key = %d", path, w.Code)
				}
				if w := request(http.MethodPost, path, "key"); w.Code != http.StatusNotFound {
					t.Fatalf("%s POST bypassed gate: %d", path, w.Code)
				}
			}
			if tc.llm {
				if len(u.got) != 2 {
					t.Fatalf("upstream calls = %d, want 2", len(u.got))
				}
				for _, got := range u.got {
					if got.Path != "/v1/models?probe=1" || got.Header.Get("Authorization") != "" {
						t.Fatalf("upstream path or credential changed: %s, %v", got.Path, got.Header)
					}
				}
			} else if len(u.got) != 0 {
				t.Fatalf("native listing reached LLM upstream: %d", len(u.got))
			}
		})
	}
}
