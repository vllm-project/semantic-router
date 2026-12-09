package router

import (
	"net/http"
	"net/http/httptest"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/dashboard/backend/auth"
	"github.com/vllm-project/semantic-router/dashboard/backend/config"
)

func serveDashboard(server *Server, method, path, body string) *httptest.ResponseRecorder {
	request := httptest.NewRequest(method, path, strings.NewReader(body))
	if body != "" {
		request.Header.Set("Content-Type", "application/json")
	}
	recorder := httptest.NewRecorder()
	server.Handler.ServeHTTP(recorder, request)
	return recorder
}

// Behind a reverse proxy that passes /vllm-sr through, the dashboard answers
// only under the prefix: the SPA shell names the prefix as its <base href>,
// the API and health answer there, the bare prefix redirects to prefix/,
// nothing is answered at the origin's root, and a login's cookies stay on the
// prefix.
func TestTheDashboardAnswersOnlyUnderItsBasePath(t *testing.T) {
	server, _ := setupRouteInventoryServerWithConfig(t, func(cfg *config.Config) {
		cfg.BasePath = "/vllm-sr"
		cfg.BootstrapAdminEmail, cfg.BootstrapAdminPassword = "admin@example.com", "Base-path-test-Password-1!"
	})
	shell := serveDashboard(server, http.MethodGet, "/vllm-sr/config/decisions", "")
	if shell.Code != http.StatusOK || !strings.Contains(shell.Body.String(), `<base href="/vllm-sr/">`) {
		t.Fatalf("SPA shell: %d %q", shell.Code, shell.Body.String())
	}
	if body := shell.Body.String(); !strings.Contains(body, `src="/vllm-sr/assets/index.js"`) || strings.Contains(body, `"./`) {
		t.Fatalf("a deep link's shell keeps relative asset URLs, which base-uri 'none' breaks: %q", body)
	}
	if health := serveDashboard(server, http.MethodGet, "/vllm-sr/healthz", ""); health.Code != http.StatusOK {
		t.Fatalf("health under the prefix answered %d", health.Code)
	}
	for _, outside := range []string{"/", "/healthz", "/api/settings", "/assets/index.js", "/vllm-srx/healthz"} {
		if got := serveDashboard(server, http.MethodGet, outside, ""); got.Code != http.StatusNotFound {
			t.Errorf("%s outside the prefix answered %d, want 404", outside, got.Code)
		}
	}
	if bare := serveDashboard(server, http.MethodGet, "/vllm-sr", ""); bare.Code != http.StatusPermanentRedirect ||
		bare.Header().Get("Location") != "/vllm-sr/" {
		t.Errorf("the bare prefix: %d to %q", bare.Code, bare.Header().Get("Location"))
	}

	login := serveDashboard(server, http.MethodPost, "/vllm-sr/api/auth/login", `{"email":"admin@example.com","password":"Base-path-test-Password-1!"}`)
	if login.Code != http.StatusOK {
		t.Fatalf("login answered %d: %s", login.Code, login.Body.String())
	}
	cookies := login.Result().Cookies()
	if len(cookies) == 0 {
		t.Fatal("login set no cookie")
	}
	for _, cookie := range cookies {
		if cookie.Path != "/vllm-sr" {
			t.Errorf("cookie %s has path %q, want /vllm-sr", cookie.Name, cookie.Path)
		}
	}
}

// Without a base path the dashboard answers at the root as before, its SPA
// shell naming / as its base.
func TestTheDashboardAnswersAtTheRootWithoutABasePath(t *testing.T) {
	server := setupRouteInventoryServer(t)
	shell := serveDashboard(server, http.MethodGet, "/config/decisions", "")
	if shell.Code != http.StatusOK || !strings.Contains(shell.Body.String(), `<base href="/">`) ||
		!strings.Contains(shell.Body.String(), `href="/assets/index.css"`) {
		t.Fatalf("SPA shell: %d %q", shell.Code, shell.Body.String())
	}
	if health := serveDashboard(server, http.MethodGet, "/healthz", ""); health.Code != http.StatusOK {
		t.Fatalf("health answered %d", health.Code)
	}
}

var routeParameter = regexp.MustCompile(`\{[^}]*\}`)

// In read-only mode every state-changing request to a route that needs
// config.write is refused, before authentication; a writable dashboard sends
// the same requests on to authentication, and account management is left to
// its own checks.
func TestReadOnlyRefusesEveryConfigurationChange(t *testing.T) {
	readonly, _ := setupRouteInventoryServerWithConfig(t, func(cfg *config.Config) { cfg.ReadonlyMode = true })
	writable := setupRouteInventoryServer(t)
	checked := 0
	for _, contract := range readonly.routePolicies.Contracts() {
		for _, policy := range contract.Policies {
			if policy.Method == http.MethodGet || policy.Method == http.MethodHead ||
				(policy.Permission != auth.PermConfigWrite && !slices.Contains(policy.AdditionalPermissions, auth.PermConfigWrite)) {
				continue
			}
			path := routeParameter.ReplaceAllString(contract.Pattern, "x")
			if strings.HasSuffix(path, "/") {
				path += "x"
			}
			got := serveDashboard(readonly, policy.Method, path, "{}")
			if got.Code != http.StatusForbidden || !strings.Contains(got.Body.String(), "read_only") {
				t.Errorf("read-only %s %s answered %d %q", policy.Method, path, got.Code, got.Body.String())
			}
			if passed := serveDashboard(writable, policy.Method, path, "{}"); passed.Code == http.StatusForbidden &&
				strings.Contains(passed.Body.String(), "read_only") {
				t.Errorf("a writable dashboard refused %s %s as read-only", policy.Method, path)
			}
			checked++
		}
	}
	if checked < 8 {
		t.Fatalf("checked %d config.write routes; the inventory lost them", checked)
	}
	for _, path := range []string{"/api/router/config/update", "/api/recipe/import"} {
		if got := serveDashboard(readonly, http.MethodPost, path, "{}"); got.Code != http.StatusForbidden {
			t.Errorf("read-only POST %s answered %d", path, got.Code)
		}
	}
	if users := serveDashboard(readonly, http.MethodPost, "/api/admin/users", "{}"); users.Code == http.StatusForbidden &&
		strings.Contains(users.Body.String(), "read_only") {
		t.Error("read-only mode refused account management")
	}
}
