package router

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/dashboard/backend/auth"
	"github.com/vllm-project/semantic-router/dashboard/backend/config"
)

// The audit log records the path the caller requested. The Playground handler
// rewrites the request URL to the Router's inference path before proxying; the
// audit entry written after it runs must still name /api/router/v1/chat/completions.
func TestFindPlaygroundAuditKeepsRequestedPath(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"probe","object":"chat.completion","choices":[]}`))
	}))
	defer upstream.Close()
	upstreamURL, err := url.Parse(upstream.URL)
	if err != nil {
		t.Fatal(err)
	}

	server, cfg := setupRouteInventoryServerWithConfig(t, func(c *config.Config) {
		c.EnvoyURL = upstream.URL
	})
	// The Playground resolves its proxy target from the listener the saved
	// config declares; point that listener at the fake Router.
	configYAML := fmt.Sprintf("version: v0.5\nlisteners:\n  - name: public\n    address: 127.0.0.1\n    port: %s\n", upstreamURL.Port())
	if err = os.WriteFile(cfg.AbsConfigPath, []byte(configYAML), 0o644); err != nil {
		t.Fatal(err)
	}

	store, err := auth.NewStore(cfg.AuthDBPath)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store.Close() })
	service := auth.NewService(store, cfg.JWTSecret, cfg.JWTExpiryHours)
	const password = "playground-audit-password"
	hash, err := service.HashPassword(password)
	if err != nil {
		t.Fatal(err)
	}
	user, err := store.CreateUser(t.Context(), "playground-audit@example.test", "Playground Audit", hash, auth.RoleAdmin, "active")
	if err != nil {
		t.Fatal(err)
	}
	token, _, err := service.Login(t.Context(), user.Email, password)
	if err != nil {
		t.Fatal(err)
	}

	request, err := http.NewRequestWithContext(t.Context(), http.MethodPost, playgroundChatPath,
		strings.NewReader(`{"model":"probe-model","messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	request.Header.Set("Authorization", "Bearer "+token)
	request.Header.Set("Content-Type", "application/json")
	recorder := httptest.NewRecorder()
	server.Handler.ServeHTTP(recorder, request)
	if recorder.Code != http.StatusOK {
		t.Fatalf("chat status = %d, want %d; body = %s", recorder.Code, http.StatusOK, recorder.Body.String())
	}

	logs, total, err := store.QueryAuditLogs(context.Background(), auth.AuditLogListOptions{Action: "inference.chat", Limit: 10})
	if err != nil {
		t.Fatal(err)
	}
	if total == 0 {
		t.Fatalf("no inference.chat audit entry was written (status %d)", recorder.Code)
	}
	if path := logs[0].Path; path != playgroundChatPath {
		t.Fatalf("audit path = %q, want %q (the path the caller requested)", path, playgroundChatPath)
	}
}
