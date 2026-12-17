package router

import (
	"database/sql"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/dashboard/backend/auth"
	"github.com/vllm-project/semantic-router/dashboard/backend/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/publicmodels"
)

func TestPlaygroundProtectsServerHeldClientKeys(t *testing.T) {
	const expectedKey = "playground-first-key-fixture"
	const otherKey = "playground-other-key-fixture"
	t.Setenv("VLLM_SR_GATEWAY", "extproc")
	t.Setenv("VLLM_SR_PORT_OFFSET", "0")
	t.Setenv(playgroundKeyEnvs, "PLAYGROUND_FAST_NEXT, PLAYGROUND_OTHER")
	t.Setenv("PLAYGROUND_FAST_CURRENT", "not-provisioned-for-playground")
	t.Setenv("PLAYGROUND_FAST_NEXT", expectedKey)
	t.Setenv("PLAYGROUND_OTHER", otherKey)

	type receivedRequest struct{ model, authorization, browserCookie, skip string }
	requests := make(chan receivedRequest, 1)
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			switch r.Header.Get("Authorization") {
			case "Bearer " + expectedKey:
				_, _ = fmt.Fprint(w, `{"data":[{"id":"public","routing":{"api":"chat","selectable":true}},{"id":"fast-alias","routing":{"api":"chat","selectable":true}},{"id":"other","routing":{"api":"chat","selectable":true}},{"id":"missing","routing":{"api":"chat","selectable":true}},{"id":"native","routing":{"api":"systemone","selectable":true}}]}`)
			case "Bearer " + otherKey:
				_, _ = fmt.Fprint(w, `{"data":[{"id":"other","routing":{"api":"chat","selectable":true}}]}`)
			default:
				t.Error("catalog reached the gateway without an expected client key")
				w.WriteHeader(http.StatusUnauthorized)
			}
			return
		}
		if r.URL.Path != "/v1/chat/completions" {
			t.Errorf("unexpected upstream path %q", r.URL.Path)
		}
		var body struct{ Model string }
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode chat body: %v", err)
		}
		credential := r.Header.Get("Authorization")
		requests <- receivedRequest{body.Model, credential, r.Header.Get("Cookie"), r.Header.Get("x-vsr-skip-processing")}
		if body.Model == "fast-alias" && credential != "Bearer "+expectedKey {
			w.Header().Set("Set-Cookie", "vsr_session=upstream; Path=/")
			w.Header().Set("WWW-Authenticate", credential)
			http.Error(w, credential, http.StatusUnauthorized)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	}))
	t.Cleanup(upstream.Close)

	dir := t.TempDir()
	configPath := filepath.Join(dir, "runtime.yaml")
	document := fmt.Sprintf(`version: v0.5
listeners: [{port: %d}]
entrypoints:
  - model_names: [fast, fast-alias]
    client_auth: {type: bearer_api_key, api_key_envs: [PLAYGROUND_FAST_CURRENT, PLAYGROUND_FAST_NEXT]}
  - model_names: [other]
    client_auth: {type: bearer_api_key, api_key_envs: [PLAYGROUND_OTHER]}
  - model_names: [missing]
    client_auth: {type: bearer_api_key, api_key_envs: [PLAYGROUND_FAST_CURRENT]}
  - api: systemone
    model_names: [native, public]
    client_auth: {type: bearer_api_key, api_key_envs: [PLAYGROUND_OTHER]}
  - model_names: [public]
`, upstream.Listener.Addr().(*net.TCPAddr).Port)
	if err := os.WriteFile(configPath, []byte(document), 0o600); err != nil {
		t.Fatal(err)
	}
	dbPath := filepath.Join(dir, "auth.db")
	store, err := auth.NewStore(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store.Close() })
	svc := auth.NewService(store, "playground-test-jwt-signing", 1)
	password := "playground-test-password"
	hash, err := svc.HashPassword(password)
	if err != nil {
		t.Fatal(err)
	}
	db, err := sql.Open("sqlite3", dbPath)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = db.Close() })
	newSession := func(name, role string, override *bool) string {
		t.Helper()
		email := name + "@example.invalid"
		user, err := store.CreateUser(t.Context(), email, name, hash, role, "active")
		if err != nil {
			t.Fatal(err)
		}
		if override != nil {
			if _, overrideErr := db.Exec(`INSERT INTO user_permissions(user_id, permission_key, allowed) VALUES (?, ?, ?)`, user.ID, auth.PermPlaygroundProtected, *override); overrideErr != nil {
				t.Fatal(overrideErr)
			}
		}
		token, _, err := svc.Login(t.Context(), email, password)
		if err != nil {
			t.Fatal(err)
		}
		return token
	}
	admin := newSession("admin", auth.RoleAdmin, nil)
	allowed, denied := true, false
	reader := newSession("reader", auth.RoleRead, &allowed)
	restrictedAdmin := newSession("restricted", auth.RoleAdmin, &denied)
	cfg := &config.Config{EnvoyURL: upstream.URL, RouterAPIURL: upstream.URL, AbsConfigPath: configPath}
	mux := auth.NewPolicyMux()
	registerProxyRoutes(mux, cfg, nil, nil, routerProxyCredentialProvider{token: "management-only-token"})
	mux.Seal()
	handler := auth.AuthenticateRequest(svc, mux)(mux)
	request := func(method, path, token, body string) *httptest.ResponseRecorder {
		t.Helper()
		req := httptest.NewRequest(method, path, strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Cookie", "vsr_session=browser-fixture")
		if token != "" {
			req.Header.Set("Authorization", "Bearer "+token)
		}
		if body == `{"model":"fast-alias"}` {
			req.Header.Set("x-vsr-skip-processing", "true")
		}
		response := httptest.NewRecorder()
		handler.ServeHTTP(response, req)
		return response
	}

	for _, tc := range []struct {
		name, token, body string
		status            int
		forwarded         *receivedRequest
	}{
		{"no Dashboard session", "", `{"model":"fast-alias"}`, http.StatusUnauthorized, nil},
		{"non-admin with permission", reader, `{"model":"fast-alias"}`, http.StatusForbidden, nil},
		{"admin without permission", restrictedAdmin, `{"model":"fast-alias"}`, http.StatusForbidden, nil},
		{"key outside Dashboard provisioning", admin, `{"model":"missing"}`, http.StatusServiceUnavailable, nil},
		{"ambiguous model", admin, `{"model":"fast-alias","Model":"public"}`, http.StatusBadRequest, nil},
		{"protected alias", admin, `{"model":"fast-alias"}`, http.StatusNoContent, &receivedRequest{model: "fast-alias", authorization: "Bearer " + expectedKey}},
		{"another protected entrypoint", admin, `{"model":"other"}`, http.StatusNoContent, &receivedRequest{model: "other", authorization: "Bearer " + otherKey}},
		{"public alias", reader, `{"model":"public"}`, http.StatusNoContent, &receivedRequest{model: "public"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			response := request(http.MethodPost, playgroundChatPath, tc.token, tc.body)
			if response.Code != tc.status || response.Header().Get(playgroundErrorHeader) != "" {
				t.Fatalf("status = %d, want %d. Response: %s", response.Code, tc.status, response.Body)
			}
			select {
			case got := <-requests:
				if tc.forwarded == nil || got != *tc.forwarded {
					t.Fatalf("unexpected upstream request: %+v", got)
				}
			default:
				if tc.forwarded != nil {
					t.Fatal("no upstream request")
				}
			}
		})
	}

	for _, token := range []string{admin, reader, restrictedAdmin} {
		response := request(http.MethodGet, playgroundModelsPath, token, "")
		var list publicmodels.OpenAIModelList
		if err := json.Unmarshal(response.Body.Bytes(), &list); err != nil || response.Code != http.StatusOK || response.Header().Get("Cache-Control") != "no-store" {
			t.Fatalf("protected model list failed: %d %s", response.Code, response.Body)
		}
		if token == admin {
			if len(list.Data) != 2 || !strings.Contains(response.Body.String(), `"id":"fast-alias"`) || !strings.Contains(response.Body.String(), `"id":"other"`) {
				t.Fatalf("admin received unexpected models: %s", response.Body)
			}
		} else if len(list.Data) != 0 {
			t.Fatalf("a caller without both grants saw protected models: %s", response.Body)
		}
	}

	const wrongKey = "playground-wrong-key-fixture"
	t.Setenv("PLAYGROUND_FAST_NEXT", wrongKey)
	response := request(http.MethodPost, playgroundChatPath, admin, `{"model":"fast-alias"}`)
	select {
	case got := <-requests:
		if got.authorization != "Bearer "+wrongKey {
			t.Fatal("Router did not receive the configured replacement key")
		}
	default:
		t.Fatal("no upstream request")
	}
	if response.Code != http.StatusUnauthorized || response.Header().Get(playgroundErrorHeader) != playgroundUpstreamUnauthorized ||
		response.Header().Get("Set-Cookie") != "" || response.Header().Get("WWW-Authenticate") != "" || strings.Contains(response.Body.String(), wrongKey) {
		t.Fatalf("Router 401 was not distinguished and sanitized: %d %s", response.Code, response.Body)
	}
	response = request(http.MethodPost, playgroundChatPath, admin, `{"model":"public"}`)
	if response.Code != http.StatusNoContent {
		t.Fatal("Router denial invalidated the Dashboard session")
	}
}
