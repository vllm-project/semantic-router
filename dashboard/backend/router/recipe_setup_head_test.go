
package router

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/vllm-project/semantic-router/dashboard/backend/auth"
)

// A read route registered for GET answers HEAD the same way, as
// TestDashboardHeadReachesReadHandlers requires of the other read handlers.
func TestFindRecipeSetupReadRoutesAnswerHead(t *testing.T) {
	server, cfg := setupRouteInventoryServerWithConfig(t)
	store, err := auth.NewStore(cfg.AuthDBPath)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store.Close() })
	service := auth.NewService(store, cfg.JWTSecret, cfg.JWTExpiryHours)
	const password = "recipe-setup-head-password"
	hash, err := service.HashPassword(password)
	if err != nil {
		t.Fatal(err)
	}
	user, err := store.CreateUser(t.Context(), "recipe-setup-head@example.test", "Recipe Setup HEAD", hash, auth.RoleAdmin, "active")
	if err != nil {
		t.Fatal(err)
	}
	token, _, err := service.Login(t.Context(), user.Email, password)
	if err != nil {
		t.Fatal(err)
	}

	for _, path := range []string{
		"/api/setup/recipe",
		"/api/setup/recipe/connect",
		"/api/setup/harnesses",
	} {
		t.Run(path, func(t *testing.T) {
			status := map[string]int{}
			for _, method := range []string{http.MethodGet, http.MethodHead} {
				request := httptest.NewRequest(method, path, nil)
				request.Header.Set("Authorization", "Bearer "+token)
				recorder := httptest.NewRecorder()
				server.Handler.ServeHTTP(recorder, request)
				status[method] = recorder.Code
			}
			if status[http.MethodGet] == http.StatusMethodNotAllowed {
				t.Fatalf("GET fixture rejected: %d", status[http.MethodGet])
			}
			if status[http.MethodHead] != status[http.MethodGet] {
				t.Fatalf("HEAD status = %d, GET status = %d: %s", status[http.MethodHead], status[http.MethodGet], fmt.Sprintf("%v", status))
			}
		})
	}
}
