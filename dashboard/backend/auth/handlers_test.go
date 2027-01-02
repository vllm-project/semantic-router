package auth

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func newTestAuthService(t *testing.T) *Service {
	t.Helper()

	store, err := NewStore(filepath.Join(t.TempDir(), "auth.db"))
	if err != nil {
		t.Fatalf("NewStore() error = %v", err)
	}
	t.Cleanup(func() {
		_ = store.Close()
	})

	return NewService(store, "test-secret", 1)
}

func newTestUser(t *testing.T, svc *Service, email, role, status string) *User {
	t.Helper()

	hash, err := svc.HashPassword("secret-password")
	if err != nil {
		t.Fatalf("HashPassword() error = %v", err)
	}

	user, err := svc.store.CreateUser(context.Background(), email, "Test User", hash, role, status)
	if err != nil {
		t.Fatalf("CreateUser() error = %v", err)
	}
	return user
}

func newAuthenticatedRequest(t *testing.T, svc *Service, user *User, method, path, body string) *http.Request {
	t.Helper()

	token, err := svc.issueToken(user)
	if err != nil {
		t.Fatalf("issueToken() error = %v", err)
	}

	req := httptest.NewRequest(method, path, strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer "+token)
	if body != "" {
		req.Header.Set("Content-Type", "application/json")
	}
	return req
}

func TestAuthenticateRequestUsesCurrentDatabaseState(t *testing.T) {
	t.Parallel()

	t.Run("rejects downgraded role even with old admin token", func(t *testing.T) {
		t.Parallel()

		svc := newTestAuthService(t)
		user := newTestUser(t, svc, "admin@example.com", "admin", "active")
		if _, err := svc.store.UpdateUserRoleOrStatus(context.Background(), user.ID, RoleRead, ""); err != nil {
			t.Fatalf("UpdateUserRoleOrStatus() error = %v", err)
		}

		handler := AuthenticateRequest(svc)(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(http.StatusNoContent)
		}))

		recorder := httptest.NewRecorder()
		handler.ServeHTTP(recorder, newAuthenticatedRequest(t, svc, user, http.MethodGet, "/api/admin/users", ""))

		if recorder.Code != http.StatusForbidden {
			t.Fatalf("status = %d, want %d", recorder.Code, http.StatusForbidden)
		}
	})

	t.Run("rejects inactive user even with old active token", func(t *testing.T) {
		t.Parallel()

		svc := newTestAuthService(t)
		user := newTestUser(t, svc, "inactive@example.com", "admin", "active")
		req := newAuthenticatedRequest(t, svc, user, http.MethodGet, "/api/router/config", "")
		if _, err := svc.store.UpdateUserRoleOrStatus(context.Background(), user.ID, "", "inactive"); err != nil {
			t.Fatalf("UpdateUserRoleOrStatus() error = %v", err)
		}

		handler := AuthenticateRequest(svc)(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(http.StatusNoContent)
		}))

		recorder := httptest.NewRecorder()
		handler.ServeHTTP(recorder, req)

		if recorder.Code != http.StatusUnauthorized {
			t.Fatalf("status = %d, want %d", recorder.Code, http.StatusUnauthorized)
		}
	})
}

func TestAuthenticateRequestRequiresTopologyReadForRecipeValidateTrailingSlash(t *testing.T) {
	t.Parallel()

	svc := newTestAuthService(t)
	user := newTestUser(t, svc, "config-reader@example.com", RoleRead, "active")
	if _, err := svc.store.db.ExecContext(
		context.Background(),
		`DELETE FROM role_permissions WHERE role = ? AND permission_key = ?`,
		RoleRead,
		PermTopologyRead,
	); err != nil {
		t.Fatalf("remove topology.read permission: %v", err)
	}

	nextCalled := false
	handler := AuthenticateRequest(svc)(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		nextCalled = true
		w.WriteHeader(http.StatusNoContent)
	}))
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(
		recorder,
		newAuthenticatedRequest(
			t,
			svc,
			user,
			http.MethodPost,
			"/api/recipe/probes/lane/variant/validate/",
			"",
		),
	)

	if recorder.Code != http.StatusForbidden {
		t.Fatalf("status = %d, want %d", recorder.Code, http.StatusForbidden)
	}
	if nextCalled {
		t.Fatal("validate request reached the protected handler")
	}
}

func TestAuthenticateRequestDeniesRecipePackageMutationSubtreesToConfigReader(t *testing.T) {
	t.Parallel()

	svc := newTestAuthService(t)
	user := newTestUser(t, svc, "package-reader@example.com", RoleRead, "active")
	for _, path := range []string{
		"/api/recipe/import",
		"/api/recipe/import/anything",
		"/api/recipe/activate",
		"/api/recipe/activate/anything",
		"/api/recipe/deactivate",
		"/api/recipe/deactivate/anything",
	} {
		t.Run(path, func(t *testing.T) {
			nextCalled := false
			handler := AuthenticateRequest(svc)(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				nextCalled = true
				w.WriteHeader(http.StatusNoContent)
			}))
			recorder := httptest.NewRecorder()
			handler.ServeHTTP(recorder, newAuthenticatedRequest(t, svc, user, http.MethodPost, path, ""))
			if recorder.Code != http.StatusForbidden {
				t.Fatalf("status = %d, want %d", recorder.Code, http.StatusForbidden)
			}
			if nextCalled {
				t.Fatal("package mutation reached the protected handler")
			}
		})
	}
}

func TestRegisterAdminRoutesHonorsUsersViewAndSelfLockoutGuards(t *testing.T) {
	t.Parallel()

	t.Run("allows users.view on GET /api/admin/users", func(t *testing.T) {
		t.Parallel()

		svc := newTestAuthService(t)
		user := newTestUser(t, svc, "viewer@example.com", RoleRead, "active")
		if _, err := svc.store.db.ExecContext(
			context.Background(),
			`INSERT INTO user_permissions(user_id, permission_key, allowed) VALUES(?,?,1)`,
			user.ID,
			PermUsersView,
		); err != nil {
			t.Fatalf("grant users.view error = %v", err)
		}

		mux := http.NewServeMux()
		RegisterAdminRoutes(mux, svc)
		handler := AuthenticateRequest(svc)(mux)

		recorder := httptest.NewRecorder()
		handler.ServeHTTP(recorder, newAuthenticatedRequest(t, svc, user, http.MethodGet, "/api/admin/users", ""))

		if recorder.Code != http.StatusOK {
			t.Fatalf("status = %d, want %d", recorder.Code, http.StatusOK)
		}
	})

	t.Run("blocks self role and status changes", func(t *testing.T) {
		t.Parallel()

		svc := newTestAuthService(t)
		user := newTestUser(t, svc, "self-update@example.com", "admin", "active")

		mux := http.NewServeMux()
		RegisterAdminRoutes(mux, svc)
		handler := AuthenticateRequest(svc)(mux)

		recorder := httptest.NewRecorder()
		handler.ServeHTTP(
			recorder,
			newAuthenticatedRequest(
				t,
				svc,
				user,
				http.MethodPatch,
				"/api/admin/users/"+user.ID,
				`{"status":"inactive"}`,
			),
		)

		if recorder.Code != http.StatusConflict {
			t.Fatalf("status = %d, want %d", recorder.Code, http.StatusConflict)
		}
	})

	t.Run("blocks self deletion", func(t *testing.T) {
		t.Parallel()

		svc := newTestAuthService(t)
		user := newTestUser(t, svc, "self-delete@example.com", "admin", "active")

		mux := http.NewServeMux()
		RegisterAdminRoutes(mux, svc)
		handler := AuthenticateRequest(svc)(mux)

		recorder := httptest.NewRecorder()
		handler.ServeHTTP(
			recorder,
			newAuthenticatedRequest(t, svc, user, http.MethodDelete, "/api/admin/users/"+user.ID, ""),
		)

		if recorder.Code != http.StatusConflict {
			t.Fatalf("status = %d, want %d", recorder.Code, http.StatusConflict)
		}
	})
}

func TestLoginHandlerReturnsEffectivePermissions(t *testing.T) {
	t.Parallel()

	svc := newTestAuthService(t)
	user := newTestUser(t, svc, "login@example.com", RoleWrite, "active")

	mux := http.NewServeMux()
	mux.HandleFunc("/api/auth/login", loginHandler(svc))

	recorder := httptest.NewRecorder()
	req := httptest.NewRequest(
		http.MethodPost,
		"/api/auth/login",
		strings.NewReader(`{"email":"login@example.com","password":"secret-password"}`),
	)
	req.Header.Set("Content-Type", "application/json")
	mux.ServeHTTP(recorder, req)

	if recorder.Code != http.StatusOK {
		t.Fatalf("status = %d, want %d", recorder.Code, http.StatusOK)
	}

	var payload struct {
		Token string `json:"token"`
		User  struct {
			ID          string   `json:"id"`
			Role        string   `json:"role"`
			Permissions []string `json:"permissions"`
		} `json:"user"`
	}
	if err := json.NewDecoder(recorder.Body).Decode(&payload); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if payload.Token == "" {
		t.Fatalf("expected token in login response")
	}
	if payload.User.ID != user.ID {
		t.Fatalf("user.id = %q, want %q", payload.User.ID, user.ID)
	}
	if payload.User.Role != RoleWrite {
		t.Fatalf("user.role = %q, want %q", payload.User.Role, RoleWrite)
	}
	if !slices.Contains(payload.User.Permissions, PermConfigDeploy) {
		t.Fatalf("login response permissions missing %q: %v", PermConfigDeploy, payload.User.Permissions)
	}
	if !slices.Contains(payload.User.Permissions, PermToolsUse) {
		t.Fatalf("login response permissions missing %q: %v", PermToolsUse, payload.User.Permissions)
	}
}

func TestMeHandlerReturnsEffectivePermissions(t *testing.T) {
	t.Parallel()

	svc := newTestAuthService(t)
	user := newTestUser(t, svc, "viewer@example.com", RoleRead, "active")
	if _, err := svc.store.db.ExecContext(
		context.Background(),
		`INSERT INTO user_permissions(user_id, permission_key, allowed) VALUES(?,?,1)`,
		user.ID,
		PermUsersView,
	); err != nil {
		t.Fatalf("grant users.view error = %v", err)
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/api/auth/me", meHandler(svc))
	handler := AuthenticateRequest(svc)(mux)

	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, newAuthenticatedRequest(t, svc, user, http.MethodGet, "/api/auth/me", ""))

	if recorder.Code != http.StatusOK {
		t.Fatalf("status = %d, want %d", recorder.Code, http.StatusOK)
	}

	var payload struct {
		User struct {
			ID          string   `json:"id"`
			Permissions []string `json:"permissions"`
		} `json:"user"`
	}
	if err := json.NewDecoder(recorder.Body).Decode(&payload); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if payload.User.ID != user.ID {
		t.Fatalf("user.id = %q, want %q", payload.User.ID, user.ID)
	}
	if !slices.Contains(payload.User.Permissions, PermConfigRead) {
		t.Fatalf("me response permissions missing %q: %v", PermConfigRead, payload.User.Permissions)
	}
	if !slices.Contains(payload.User.Permissions, PermUsersView) {
		t.Fatalf("me response permissions missing %q: %v", PermUsersView, payload.User.Permissions)
	}
}

func TestDisableUserRevokesSessionsAcrossReenable(t *testing.T) {
	t.Parallel()

	svc := newTestAuthService(t)
	admin := newTestUser(t, svc, "admin-disable@example.com", RoleAdmin, "active")
	target := newTestUser(t, svc, "target-disable@example.com", RoleRead, "active")
	bystander := newTestUser(t, svc, "bystander-disable@example.com", RoleRead, "active")

	mux := http.NewServeMux()
	RegisterAdminRoutes(mux, svc)
	mux.HandleFunc("/api/auth/me", meHandler(svc))
	handler := AuthenticateRequest(svc)(mux)

	adminToken, err := svc.issueToken(admin)
	if err != nil {
		t.Fatalf("issueToken(admin) error = %v", err)
	}
	targetToken1, err := svc.issueToken(target)
	if err != nil {
		t.Fatalf("issueToken(target 1) error = %v", err)
	}
	targetToken2, err := svc.issueToken(target)
	if err != nil {
		t.Fatalf("issueToken(target 2) error = %v", err)
	}
	bystanderToken, err := svc.issueToken(bystander)
	if err != nil {
		t.Fatalf("issueToken(bystander) error = %v", err)
	}

	callWithToken := func(token, method, path, body string) int {
		t.Helper()
		req := httptest.NewRequest(method, path, strings.NewReader(body))
		req.Header.Set("Authorization", "Bearer "+token)
		if body != "" {
			req.Header.Set("Content-Type", "application/json")
		}
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)
		return rec.Code
	}

	// Both target sessions and the bystander session work before disable.
	for i, token := range []string{targetToken1, targetToken2, bystanderToken} {
		if code := callWithToken(token, http.MethodGet, "/api/auth/me", ""); code != http.StatusOK {
			t.Fatalf("pre-disable /api/auth/me token %d status = %d, want %d", i, code, http.StatusOK)
		}
	}

	// Disable the target user through PATCH /api/admin/users/{id}.
	if code := callWithToken(adminToken, http.MethodPatch, "/api/admin/users/"+target.ID, `{"status":"inactive"}`); code != http.StatusOK {
		t.Fatalf("disable PATCH status = %d, want %d", code, http.StatusOK)
	}

	for i, token := range []string{targetToken1, targetToken2} {
		if code := callWithToken(token, http.MethodGet, "/api/auth/me", ""); code != http.StatusUnauthorized {
			t.Fatalf("disabled /api/auth/me token %d status = %d, want %d", i, code, http.StatusUnauthorized)
		}
	}
	if code := callWithToken(bystanderToken, http.MethodGet, "/api/auth/me", ""); code != http.StatusOK {
		t.Fatalf("bystander /api/auth/me status = %d, want %d", code, http.StatusOK)
	}

	// Re-enable the target user; pre-disable tokens must stay rejected.
	if code := callWithToken(adminToken, http.MethodPatch, "/api/admin/users/"+target.ID, `{"status":"active"}`); code != http.StatusOK {
		t.Fatalf("re-enable PATCH status = %d, want %d", code, http.StatusOK)
	}

	for i, token := range []string{targetToken1, targetToken2} {
		if code := callWithToken(token, http.MethodGet, "/api/auth/me", ""); code != http.StatusUnauthorized {
			t.Fatalf("post-reenable /api/auth/me old token %d status = %d, want %d", i, code, http.StatusUnauthorized)
		}
	}

	// A fresh login after re-enable succeeds with a new session token.
	freshToken, _, err := svc.Login(context.Background(), target.Email, "secret-password")
	if err != nil {
		t.Fatalf("post-reenable Login() error = %v", err)
	}
	if code := callWithToken(freshToken, http.MethodGet, "/api/auth/me", ""); code != http.StatusOK {
		t.Fatalf("post-reenable /api/auth/me fresh token status = %d, want %d", code, http.StatusOK)
	}
}
