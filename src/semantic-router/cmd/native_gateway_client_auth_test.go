//go:build !windows

package main

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/configsnapshot"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/extproc"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/gateway"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerruntime"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/systemone"
)

func TestStandaloneEntrypointsOnlyWithoutClientKeys(t *testing.T) {
	arrived, release := make(chan struct{}, 8), make(chan struct{})
	close(release)
	backend := heldBackend(arrived, release)
	t.Cleanup(backend.Close)
	url, _, _ := startDrainTestGateway(t, backend.URL, `    decisions:
      - name: answer
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: m}]
entrypoints:
  - model_names: [company/public]
    recipe: default
global:
  router:
    entrypoints_only: true
    skip_processing: {enabled: true}
`)
	for _, tc := range []struct {
		model  string
		skip   bool
		status int
	}{
		{"m", false, http.StatusForbidden},
		{"m", true, http.StatusForbidden},
		{"vllm-sr/auto", false, http.StatusForbidden},
		{"company/public", false, http.StatusOK},
	} {
		body := `{"model":"` + tc.model + `","messages":[{"role":"user","content":"hi"}]}`
		req, err := http.NewRequest(http.MethodPost, url+"/v1/chat/completions", strings.NewReader(body))
		require.NoError(t, err)
		req.Header.Set("Content-Type", "application/json")
		if tc.skip {
			req.Header.Set("x-vsr-skip-processing", "true")
		}
		resp, err := http.DefaultClient.Do(req)
		require.NoError(t, err)
		out, err := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		require.NoError(t, err)
		require.Equal(t, tc.status, resp.StatusCode, "%s: %s", tc.model, out)
		if tc.status == http.StatusForbidden {
			require.Empty(t, arrived, "a refused request reached the backend")
		}
	}
	require.Len(t, arrived, 1, "only the public entrypoint should reach the backend")
}

func TestStandaloneModelDiscoveryFiltersTheMergedSystemOneCatalog(t *testing.T) {
	t.Setenv("CATALOG_CHAT_KEY", "chat-key")
	t.Setenv("CATALOG_SYSTEM_ONE_KEY", "native-key")
	const chatModel, nativeModel = "company/chat", "company/decision"
	listener := config.Listener{Name: "public", Port: 8899, APIs: config.ListenerAPIs{
		"chat_completions": {Models: []string{chatModel}},
		"systemone":        {Models: []string{nativeModel}}, // The default vllm-sr/5.0 codec.
	}}
	cfg := &config.RouterConfig{
		Recipes: []config.RoutingRecipe{{Name: config.DefaultRecipeName}, {Name: "native"}},
		Entrypoints: []config.EntrypointMapping{
			{ModelNames: []string{chatModel}, Recipe: config.DefaultRecipeName, ClientAuth: &config.EntrypointClientAuth{
				Type: config.ClientAuthBearerAPIKey, APIKeyEnvs: []string{"CATALOG_CHAT_KEY"},
			}},
			{API: config.SystemOneAPI, ModelNames: []string{nativeModel}, Recipe: "native", ClientAuth: &config.EntrypointClientAuth{
				Type: config.ClientAuthBearerAPIKey, APIKeyEnvs: []string{"CATALOG_SYSTEM_ONE_KEY"},
			}},
		},
	}
	cfg.Listeners = []config.Listener{listener}
	snapshot, err := configsnapshot.NewManager(configsnapshot.Options{}).Install(context.Background(), configsnapshot.Update{Config: cfg})
	require.NoError(t, err)
	router := &extproc.OpenAIRouter{Config: snapshot.Config()}
	service := extproc.NewRouterServiceForSnapshot(router, snapshot)
	t.Cleanup(func() { require.NoError(t, service.Close()) })
	serving := gateway.Serving{
		Engine:    routing.NewEngine(router, routing.DefaultOptions),
		SystemOne: systemone.Handler(cfg, &listener, nil, systemone.ClientAuth{Served: snapshot.ClientAuth()}),
	}
	applyListenerAPIs(&serving, cfg, listener.Name)
	handler, err := gateway.NewHandler(gateway.Options{Serving: gateway.Static(serving), Listener: listener.Name})
	require.NoError(t, err)
	for _, tc := range []struct {
		name, key    string
		chat, native []string
	}{
		{name: "anonymous"},
		{name: "chat key", key: "chat-key", chat: []string{chatModel}},
		{name: "System One key", key: "native-key", native: []string{nativeModel}},
		{name: "unknown key", key: "unknown"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, path := range []string{"/v1/models", "/v1/systemone/models"} {
				req := httptest.NewRequest(http.MethodGet, path, nil)
				if tc.key != "" {
					req.Header.Set("Authorization", "Bearer "+tc.key)
				}
				response := httptest.NewRecorder()
				handler.ServeHTTP(response, req)
				require.Equal(t, http.StatusOK, response.Code, response.Body.String())
				require.Equal(t, "no-store", response.Header().Get("Cache-Control"))
				var list struct {
					Data   []struct{ ID string }
					Models []struct {
						Name string
						Card struct{ ID string }
					}
				}
				require.NoError(t, json.Unmarshal(response.Body.Bytes(), &list))
				if path == "/v1/models" {
					require.NotNil(t, list.Data)
					var chat []string
					for _, model := range list.Data {
						chat = append(chat, model.ID)
					}
					require.Equal(t, tc.chat, chat)
				}
				require.NotNil(t, list.Models)
				var native []string
				for _, model := range list.Models {
					native = append(native, model.Name)
					require.Equal(t, model.Name, model.Card.ID, "vllm-sr/5.0 model card")
				}
				require.Equal(t, tc.native, native)
			}
		})
	}
}

// A standalone listener serves an entrypoint with client keys only to a
// request that presents one of them, and no refused request reaches a
// backend: not without a key, not with another, and not through the
// skip-processing opt-out. An admitted request reaches the backend without
// the client's key, and a public entrypoint beside it needs none.
func TestStandaloneEntrypointAdmitsOnlyItsClientKey(t *testing.T) {
	var mu sync.Mutex
	var received []string
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		received = append(received, r.Header.Get("Authorization"))
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"c","object":"chat.completion","model":"m","choices":[{"index":0,`+
			`"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],`+
			`"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`)
	}))
	defer backend.Close()
	calls := func() []string {
		mu.Lock()
		defer mu.Unlock()
		return append([]string(nil), received...)
	}

	t.Setenv(configsnapshot.HistoryDirEnv, t.TempDir())
	t.Setenv("FAST_CLIENT_KEY", "fast-1")
	previous := modelservice.DefaultManager()
	modelservice.SetDefault(nil)
	t.Cleanup(func() { modelservice.SetDefault(previous) })
	document := backendDocument(backend.URL, `    decisions:
      - name: answer
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: m}]
entrypoints:
  - model_names: [company/fast]
    recipe: default
  - model_names: [company/public]
    recipe: default
global:
  services:
    response_api: {enabled: true, store_backend: memory}
  router:
    skip_processing: {enabled: true}
`)
	path := filepath.Join(t.TempDir(), "config.yaml")
	if err := os.WriteFile(path, []byte(document), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg, err := config.ParseYAMLBytes([]byte(document))
	if err != nil {
		t.Fatal(err)
	}
	// The parser does not accept client_auth until every path enforces it.
	cfg.Entrypoints[0].ClientAuth = &config.EntrypointClientAuth{Type: config.ClientAuthBearerAPIKey, APIKeyEnvs: []string{"FAST_CLIENT_KEY"}}
	server, err := extproc.NewServer(path, 0, false, "", routerruntime.NewRegistry(cfg), extproc.WithConfigParts(upstreamPart(config.GatewayStandalone)))
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	served := make(chan error, 1)
	go func() { served <- server.StartContextWithoutExtProc(ctx, nil) }()
	defer func() {
		cancel()
		<-served
	}()
	if err = server.WaitForServing(ctx); err != nil {
		t.Fatal(err)
	}
	handler, err := gateway.NewHandler(gateway.Options{Serving: nativeServing{pin: server.Pin, engine: routing.DefaultOptions}, Listener: "http-8899"})
	if err != nil {
		t.Fatal(err)
	}
	front := httptest.NewServer(handler)
	defer front.Close()

	request := func(method, path, body string, header map[string]string) (int, string, http.Header) {
		t.Helper()
		req, err := http.NewRequest(method, front.URL+path, strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		req.Header.Set("Content-Type", "application/json")
		for name, value := range header {
			req.Header.Set(name, value)
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		out, _ := io.ReadAll(resp.Body)
		return resp.StatusCode, string(out), resp.Header
	}

	send := func(model string, header map[string]string) (int, string, http.Header) {
		return request(http.MethodPost, "/v1/chat/completions", `{"model":"`+model+`","messages":[{"role":"user","content":"hi"}]}`, header)
	}

	t.Run("model discovery", func(t *testing.T) {
		for _, tc := range []struct {
			header map[string]string
			want   []string
		}{
			{nil, []string{"company/public"}},
			{map[string]string{"Authorization": "Bearer fast-1"}, []string{"company/public", "company/fast"}},
			{map[string]string{"Authorization": "Bearer fast-2"}, []string{"company/public"}},
		} {
			status, body, header := request(http.MethodGet, "/v1/models", "", tc.header)
			require.Equal(t, http.StatusOK, status, body)
			require.Equal(t, "no-store", header.Get("Cache-Control"))
			var list extproc.OpenAIModelList
			require.NoError(t, json.Unmarshal([]byte(body), &list))
			names := make([]string, 0, len(list.Data))
			for _, model := range list.Data {
				names = append(names, model.ID)
			}
			require.ElementsMatch(t, tc.want, names)
		}
		require.Empty(t, calls(), "model discovery is served by the Router")
	})

	for _, attempt := range []struct {
		name   string
		header map[string]string
	}{
		{"no key", nil},
		{"another key", map[string]string{"Authorization": "Bearer fast-2"}},
		{"the key as api-key", map[string]string{"Api-Key": "fast-1"}},
		{"skip-processing opt-out", map[string]string{"x-vsr-skip-processing": "true"}},
	} {
		status, body, header := send("company/fast", attempt.header)
		var reply struct {
			Error struct {
				Code string `json:"code"`
			} `json:"error"`
		}
		_ = json.Unmarshal([]byte(body), &reply)
		if status != http.StatusUnauthorized || reply.Error.Code != "invalid_api_key" || header.Get("WWW-Authenticate") == "" {
			t.Fatalf("%s: status %d body %s, want 401 invalid_api_key with a challenge", attempt.name, status, body)
		}
	}
	if got := calls(); len(got) != 0 {
		t.Fatalf("refused requests reached the backend %d times", len(got))
	}

	if status, body, _ := send("company/fast", map[string]string{"Authorization": "Bearer fast-1"}); status != http.StatusOK {
		t.Fatalf("the key: status %d body %s, want 200", status, body)
	}
	if status, body, _ := send("company/public", map[string]string{"Authorization": "Bearer placeholder"}); status != http.StatusOK {
		t.Fatalf("a public entrypoint: status %d body %s, want 200", status, body)
	}
	if got := calls(); len(got) != 2 || got[0] != "" || got[1] != "" {
		t.Fatalf("the backend received Authorization %q, want two calls without the client's", got)
	}

	t.Run("stored response", func(t *testing.T) {
		key := map[string]string{"Authorization": "Bearer fast-1"}
		status, body, _ := request(http.MethodPost, "/v1/responses", `{"model":"company/fast","input":"hello"}`, key)
		require.Equal(t, http.StatusOK, status, body)
		var created struct{ ID string }
		require.NoError(t, json.Unmarshal([]byte(body), &created))
		require.NotEmpty(t, created.ID)
		path := "/v1/responses/" + created.ID
		status, _, _ = request(http.MethodDelete, path, "", nil)
		require.Equal(t, http.StatusUnauthorized, status)
		status, _, _ = request(http.MethodGet, path+"/input_items", "", key)
		require.Equal(t, http.StatusOK, status)
		status, body, _ = request(http.MethodPost, "/v1/responses",
			`{"model":"company/public","input":"again","store":false,"previous_response_id":"`+created.ID+`"}`, key)
		require.Equal(t, http.StatusUnauthorized, status, body)
		require.Len(t, calls(), 3, "only creation should call the backend")
	})
}
