package router

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/dashboard/backend/auth"
	"github.com/vllm-project/semantic-router/dashboard/backend/config"
)

// requestText stands for anything a request carried: a prompt, an answer, a
// tool's arguments or result.
const requestText = "the-user-asked-about-their-tax-return"

// requestTextRecord is a Router Replay answer that carries requestText in
// every place a record, a list, a run or a trajectory can hold it.
func requestTextRecord() map[string]any {
	record := map[string]any{
		"id": "replay-1", "decision": "standard", "selected_model": "model-a",
		"request_body": requestText, "response_body": requestText, "prompt": requestText,
		"session_name": requestText, "tool_definitions": requestText,
		"tool_trace": map[string]any{"flow": "User Query -> LLM Answer", "steps": []any{
			map[string]any{"type": "client_tool_result", "text": requestText, "arguments": requestText},
		}},
		"outcomes": []any{map[string]any{"kind": "feedback", "reason": requestText}},
	}
	payload := map[string]any{}
	for key, value := range record {
		payload[key] = value
	}
	payload["data"] = []any{record}
	payload["messages"] = []any{map[string]any{"role": "user", "content": requestText}}
	payload["calls"] = []any{map[string]any{"reason": requestText, "tool_calls": []any{
		map[string]any{"name": "lookup", "arguments": requestText, "summary": requestText},
	}}}
	return payload
}

func requestTextUpstream(t *testing.T) *httptest.Server {
	t.Helper()
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(requestTextRecord())
	}))
	t.Cleanup(upstream.Close)
	return upstream
}

type contentRoute struct {
	method, path, body string
	// redacted routes answer a principal without the content permission with
	// the text removed; the others refuse it.
	redacted bool
}

// The routes that can answer with what requests carried. A route added to
// the replay, observability or inference surface must be listed here or in
// contentFreeRoutes below.
var requestContentRoutes = []contentRoute{
	{method: http.MethodGet, path: "/api/router/api/v1/observability/replays", redacted: true},
	{method: http.MethodGet, path: "/api/router/api/v1/observability/replays/replay-1", redacted: true},
	{method: http.MethodGet, path: "/api/router/api/v1/observability/replays/runs", redacted: true},
	{method: http.MethodGet, path: "/api/router/api/v1/observability/replays/run?session_id=s", redacted: true},
	{method: http.MethodGet, path: "/api/router/api/v1/observability/replays/trajectory?session_id=s", redacted: true},
	{method: http.MethodGet, path: "/api/router/api/v1/observability/replays/aggregate", redacted: true},
	{method: http.MethodGet, path: "/api/router/api/v1/observability/replays/models", redacted: true},
	{method: http.MethodGet, path: "/api/logs"},
	{method: http.MethodGet, path: "/api/observability/traces/summaries?service=vllm-sr"},
	{method: http.MethodGet, path: "/api/traces?service=vllm-sr"},
	{method: http.MethodGet, path: "/api/services"},
	{method: http.MethodGet, path: "/embedded/jaeger/search"},
	{method: http.MethodGet, path: "/api/sr-bench/v1/replay-options"},
	{method: http.MethodGet, path: "/api/sr-bench/v1/datasets/d1/cases"},
	{method: http.MethodGet, path: "/api/sr-bench/v1/runs/r1/results"},
	{method: http.MethodGet, path: "/api/sr-bench/v1/runs/r1/events"},
	{method: http.MethodGet, path: "/api/sr-bench/v1/runs/r1/calls"},
	{method: http.MethodGet, path: "/api/sr-bench/v1/runs/r1/calls/c1"},
	{method: http.MethodPost, path: "/api/sr-bench/v1/comparisons", body: "{}"},
}

// Routes of those owners that answer only with aggregates, names from the
// configuration or the caller's own input.
var contentFreeRoutes = map[string]string{
	playgroundModelsPath:                                             "protected model catalog entries contain configuration metadata only",
	"/api/router/api/v1/observability/audit":                         "the Router's management audit: config changes, no request text",
	"/api/router/api/v1/observability/outcomes":                      "a feedback submission; answers with the Router's acknowledgement",
	"/api/decision-model/observations":                               "counts per model, question and answer label",
	"/api/router/v1/chat/completions":                                "the caller's own Playground request and its answer",
	"/api/topology/test-query":                                       "the caller's own test query",
	"/embedded/grafana/":                                             "metrics dashboards",
	"/embedded/grafana/api/ds/query":                                 "metrics queries",
	"/api/ds/query":                                                  "metrics queries",
	"/embedded/prometheus":                                           "metrics",
	"/embedded/prometheus/":                                          "metrics",
	"/metrics/router":                                                "metrics",
	"/api/models/verify":                                             "the caller's own probe of a model",
	"/api/router/api/v1/observability/routing-memory/sessions":       "session routing-memory summaries: labels and numbers, no request text",
	"/api/router/api/v1/observability/routing-memory/sessions/{ref}": "one session's routing decisions: labels and numbers, no request text",
	"/api/router/api/v1/observability/routing-memory/fleet":          "aggregates over sessions' routing decisions",
	"/api/router/api/v1/observability/routing-memory/mock":           "a synthetic session",
}

type contentPrincipal struct {
	role       string
	seesText   bool
	bearer     string
	permission map[string]bool
}

func setupRequestContentServer(t *testing.T) (*Server, []*contentPrincipal) {
	t.Helper()
	return setupPrincipalServer(t, requestTextUpstream(t))
}

// setupPrincipalServer serves the Dashboard in front of upstream, with one
// signed-in account of every role.
func setupPrincipalServer(t *testing.T, upstream *httptest.Server) (*Server, []*contentPrincipal) {
	t.Helper()
	t.Setenv("SR_BENCH_TOKEN", "sr-bench-test-token")
	server, cfg := setupRouteInventoryServerWithConfig(t, func(cfg *config.Config) {
		cfg.RouterAPIURL = upstream.URL
		cfg.JaegerURL = upstream.URL
		cfg.SRBenchURL = upstream.URL
		cfg.SRBenchTokenEnv = "SR_BENCH_TOKEN"
	})
	store, err := auth.NewStore(cfg.AuthDBPath)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store.Close() })
	svc := auth.NewService(store, cfg.JWTSecret, cfg.JWTExpiryHours)
	principals := []*contentPrincipal{
		{role: auth.RoleAdmin, seesText: true},
		{role: auth.RoleWrite, seesText: true},
		{role: auth.RoleRead},
		{role: auth.RoleViewer},
	}
	for _, principal := range principals {
		email := principal.role + "@example.test"
		password := "Request-content-" + principal.role + "-1!"
		hash, hashErr := svc.HashPassword(password)
		if hashErr != nil {
			t.Fatal(hashErr)
		}
		if _, createErr := store.CreateUser(context.Background(), email, principal.role, hash, principal.role, "active"); createErr != nil {
			t.Fatal(createErr)
		}
		login := serveContentRoute(server, http.MethodPost, "/api/auth/login", `{"email":"`+email+`","password":"`+password+`"}`)
		if login.Code != http.StatusOK {
			t.Fatalf("login as %s: %d %s", principal.role, login.Code, login.Body.String())
		}
		var session auth.LoginResponse
		if err := json.Unmarshal(login.Body.Bytes(), &session); err != nil {
			t.Fatal(err)
		}
		principal.bearer = session.Token
		principal.permission = map[string]bool{}
		for _, permission := range session.User.Permissions {
			principal.permission[permission] = true
		}
	}
	return server, principals
}

var contentRouteParameter = regexp.MustCompile(`\{[^}]*\}`)

func serveContentRoute(server *Server, method, path, body string) *httptest.ResponseRecorder {
	request := httptest.NewRequest(method, path, strings.NewReader(body))
	if body != "" {
		request.Header.Set("Content-Type", "application/json")
	}
	recorder := httptest.NewRecorder()
	server.Handler.ServeHTTP(recorder, request)
	return recorder
}

func serveAs(server *Server, principal *contentPrincipal, method, path, body string) *httptest.ResponseRecorder {
	request := httptest.NewRequest(method, path, strings.NewReader(body))
	request.Header.Set("Authorization", "Bearer "+principal.bearer)
	if body != "" {
		request.Header.Set("Content-Type", "application/json")
	}
	recorder := httptest.NewRecorder()
	server.Handler.ServeHTTP(recorder, request)
	return recorder
}

// Admins and builders hold requests.content.read; read and viewer accounts do
// not, and no route answers them with what a request carried: Replay answers
// with the text removed, every other route refuses.
func TestOnlyContentReadersReceiveRequestText(t *testing.T) {
	server, principals := setupRequestContentServer(t)
	for _, principal := range principals {
		if got := principal.permission[auth.PermRequestContentRead]; got != principal.seesText {
			t.Fatalf("%s holds %s = %v, want %v", principal.role, auth.PermRequestContentRead, got, principal.seesText)
		}
	}
	for _, route := range requestContentRoutes {
		for _, principal := range principals {
			got := serveAs(server, principal, route.method, route.path, route.body)
			carries := strings.Contains(got.Body.String(), requestText)
			switch {
			case !principal.seesText && carries:
				t.Errorf("%s %s answered %s with request text (%d)", route.method, route.path, principal.role, got.Code)
			case !principal.seesText && route.redacted && got.Code != http.StatusOK:
				t.Errorf("%s %s answered %s %d; Replay should answer it redacted", route.method, route.path, principal.role, got.Code)
			case !principal.seesText && !route.redacted && got.Code != http.StatusForbidden:
				t.Errorf("%s %s answered %s %d, want 403", route.method, route.path, principal.role, got.Code)
			case principal.seesText && route.redacted && (got.Code != http.StatusOK || !carries):
				t.Errorf("%s %s answered %s %d without the record's text", route.method, route.path, principal.role, got.Code)
			case principal.seesText && got.Code == http.StatusForbidden:
				t.Errorf("%s %s refused %s", route.method, route.path, principal.role)
			}
		}
	}
}

// A viewer, the role every sign-up gets, cannot run inference, tools, tests
// or feedback, so it cannot produce request text either. It may preview a
// route (routing_preview_test.go), but not ask test-query to simulate one.
func TestViewerCannotRunInferenceToolsOrFeedback(t *testing.T) {
	server, principals := setupRequestContentServer(t)
	viewer := principals[3]
	for _, route := range []contentRoute{
		{method: http.MethodPost, path: "/api/router/v1/chat/completions", body: `{"model":"auto","messages":[]}`},
		{method: http.MethodPost, path: "/api/topology/test-query", body: `{"query":"x","mode":"simulate"}`},
		{method: http.MethodPost, path: "/api/tools/fetch-raw", body: `{"url":"http://example.test"}`},
		{method: http.MethodPost, path: "/api/tools/web-search", body: `{"query":"x"}`},
		{method: http.MethodPost, path: "/api/router/api/v1/observability/outcomes", body: `{}`},
		{method: http.MethodPost, path: "/api/router/api/v1/routing/preview", body: `{}`},
		{method: http.MethodGet, path: "/api/sr-bench/v1/runs"},
		{method: http.MethodGet, path: "/api/mcp/tools"},
	} {
		if got := serveAs(server, viewer, route.method, route.path, route.body); got.Code != http.StatusForbidden {
			t.Errorf("viewer %s %s answered %d, want 403", route.method, route.path, got.Code)
		}
	}
}

// Every route of the replay, observability and inference owners is either a
// route that can carry request text, listed with its rule above, or one listed
// as free of it, so a new route cannot slip past this test.
func TestEveryContentOwnerRouteDeclaresItsRule(t *testing.T) {
	server, _ := setupRequestContentServer(t)
	listed := map[string]bool{}
	for _, route := range requestContentRoutes {
		listed[strings.SplitN(route.path, "?", 2)[0]] = true
	}
	owners := []auth.ResourceOwner{auth.ResourceOwnerReplay, auth.ResourceOwnerObservability, auth.ResourceOwnerInference}
	for _, contract := range server.routePolicies.Contracts() {
		for _, policy := range contract.Policies {
			if policy.Public || !slices.Contains(owners, policy.ResourceOwner) {
				continue
			}
			pattern := contentRouteParameter.ReplaceAllString(contract.Pattern, "replay-1")
			gated := policy.Permission == auth.PermRequestContentRead || slices.Contains(policy.AdditionalPermissions, auth.PermRequestContentRead)
			if listed[pattern] || contentFreeRoutes[contract.Pattern] != "" || gated {
				continue
			}
			if strings.HasPrefix(contract.Pattern, "/api/router/api/v1/observability/replays") {
				continue
			}
			t.Errorf("%s %s (%s) declares no request-content rule", policy.Method, contract.Pattern, policy.ResourceOwner)
		}
	}
}
