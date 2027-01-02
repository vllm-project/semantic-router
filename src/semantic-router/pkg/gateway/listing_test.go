package gateway

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/clientauth"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/systemone"
)

func llmListing() *routing.Effect {
	return &routing.Effect{Immediate: &routing.ImmediateResponse{
		Status: http.StatusOK,
		Header: &routing.HeaderMutation{Set: []routing.HeaderOption{set("content-type", "application/json")}},
		Body:   []byte(`{"object":"list","data":[{"id":"llm-a"}]}`),
	}}
}

// Both namespaces see the same Bearer header when serving the combined listing.
func TestListenerListsSystemOneModels(t *testing.T) {
	p := &fakeProcessor{effects: map[routing.Phase][]*routing.Effect{
		routing.PhaseRequestHeaders: {llmListing()},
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
	cfg := &config.RouterConfig{Entrypoints: []config.EntrypointMapping{{
		API: config.SystemOneAPI, ModelNames: []string{"vllm-sr/test"}, Recipe: "native",
		ClientAuth: &config.EntrypointClientAuth{Type: config.ClientAuthBearerAPIKey, APIKeyEnvs: []string{"NATIVE_KEY"}},
	}}}
	policy, problems := clientauth.Compile(cfg.Entrypoints, false, func(name string) (string, bool) {
		return "key", name == "NATIVE_KEY"
	})
	if len(problems) != 0 {
		t.Fatal(problems)
	}
	listener := &config.Listener{APIs: config.ListenerAPIs{"systemone": {Schema: "vllm-sr/4.0", Models: []string{"vllm-sr/test"}}}}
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
			u := &fakeUpstream{resp: okUpstream("unused", http.Header{})}
			var native http.Handler
			if tc.native {
				real := systemone.Handler(cfg, listener, nil, systemone.ClientAuth{Served: policy})
				native = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if r.URL.RawQuery != "probe=1" || r.RequestURI != r.URL.RequestURI() {
						t.Errorf("native request lost query/path: %s", r.RequestURI)
					}
					real.ServeHTTP(w, r)
				})
			}
			h, err := NewHandler(Options{Serving: Static(Serving{
				Engine: routing.NewEngine(p, routing.DefaultOptions), Upstream: u,
				ListsLLM: tc.llm, ListsSystemOne: tc.native,
				RoutingDisabled: tc.engine, SystemOne: native,
				APIPath: func(path string) string { return strings.TrimPrefix(path, "/mount") },
				Gate:    func(path string) ([]string, string, bool) { return nil, "not served", false },
			})})
			if err != nil {
				t.Fatal(err)
			}
			request := func(method, path, key string) *httptest.ResponseRecorder {
				t.Helper()
				// The routing core answers discovery locally. Only the native alias is protected.
				p.effects = map[routing.Phase][]*routing.Effect{routing.PhaseRequestHeaders: {llmListing()}}
				p.headers = nil
				r := httptest.NewRequest(method, path, nil)
				r.Header.Set("Authorization", "Bearer "+key)
				w := httptest.NewRecorder()
				h.ServeHTTP(w, r)
				if tc.llm && method == http.MethodGet {
					if len(p.headers) != 1 || p.headers[0].Get(":path") != "/v1/models?probe=1" ||
						p.headers[0].Get("authorization") != "Bearer "+key {
						t.Fatalf("%s: routing must receive the canonical path and caller credential", path)
					}
				} else if len(p.headers) != 0 {
					t.Fatalf("%s %s unexpectedly reached LLM routing", method, path)
				}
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
				filtered := request(http.MethodGet, path, "wrong")
				if filtered.Code != http.StatusOK || strings.Contains(filtered.Body.String(), "vllm-sr/test") ||
					strings.Contains(filtered.Body.String(), "llm-a") != tc.llm {
					t.Fatalf("%s invalid key = %d %s", path, filtered.Code, filtered.Body.String())
				}
				if w := request(http.MethodPost, path, "key"); w.Code != http.StatusNotFound {
					t.Fatalf("%s POST bypassed gate: %d", path, w.Code)
				}
			}
			if len(u.got) != 0 {
				t.Fatalf("listing reached upstream: %d", len(u.got))
			}
		})
	}
}
