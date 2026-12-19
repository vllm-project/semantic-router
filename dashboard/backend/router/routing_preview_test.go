package router

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	"github.com/vllm-project/semantic-router/dashboard/backend/auth"
	"github.com/vllm-project/semantic-router/dashboard/backend/handlers"
)

// previewUpstream is a Router that answers routing previews and counts them.
func previewUpstream(t *testing.T, previews *atomic.Int32) *httptest.Server {
	t.Helper()
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/v1/routing/preview" {
			http.NotFound(w, r)
			return
		}
		previews.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(handlers.RouterEvalResponse{
			RecommendedModels: []string{"model-a"},
			RoutingDecision:   "standard",
			DecisionResult:    &handlers.RouterEvalDecisionResult{DecisionName: "standard"},
		})
	}))
	t.Cleanup(upstream.Close)
	return upstream
}

// Every role may preview a route: a dry run calls no model. Asking test-query
// for anything else, or sending a chat, still needs inference.run, which a
// viewer, the role of every sign-up, does not hold.
func TestViewerPreviewsARouteButRunsNoInference(t *testing.T) {
	var previews atomic.Int32
	server, principals := setupPrincipalServer(t, previewUpstream(t, &previews))
	for _, principal := range principals {
		if !principal.permission[auth.PermRoutingPreview] {
			t.Errorf("%s lacks %s", principal.role, auth.PermRoutingPreview)
		}
	}
	viewer := principals[3]
	if viewer.role != auth.RoleViewer || viewer.permission[auth.PermInferenceRun] {
		t.Fatalf("principal 3 is %s with inference.run = %v", viewer.role, viewer.permission[auth.PermInferenceRun])
	}

	for _, body := range []string{`{"query":"Which model answers this?","mode":"dry-run"}`, `{"query":"Which model answers this?"}`} {
		got := serveAs(server, viewer, http.MethodPost, "/api/topology/test-query", body)
		if got.Code != http.StatusOK {
			t.Fatalf("viewer preview %s answered %d: %s", body, got.Code, got.Body.String())
		}
		var result handlers.TestQueryResult
		if err := json.Unmarshal(got.Body.Bytes(), &result); err != nil {
			t.Fatal(err)
		}
		if !result.IsAccurate || result.MatchedDecision != "standard" {
			t.Fatalf("viewer preview %s: accurate %v, decision %q", body, result.IsAccurate, result.MatchedDecision)
		}
	}
	if previews.Load() != 2 {
		t.Fatalf("the Router received %d previews, want 2", previews.Load())
	}

	for _, route := range []contentRoute{
		{method: http.MethodPost, path: "/api/topology/test-query", body: `{"query":"x","mode":"simulate"}`},
		{method: http.MethodPost, path: "/api/router/v1/chat/completions", body: `{"model":"auto","messages":[{"role":"user","content":"x"}]}`},
	} {
		if got := serveAs(server, viewer, route.method, route.path, route.body); got.Code != http.StatusForbidden {
			t.Errorf("viewer %s %s %s answered %d, want 403", route.method, route.path, route.body, got.Code)
		}
	}
	if previews.Load() != 2 {
		t.Fatalf("a refused request reached the Router (%d previews)", previews.Load())
	}

	// The admin, who holds inference.run, gets past the permission check to the
	// handler's own answer for a mode the Router does not offer.
	if got := serveAs(server, principals[0], http.MethodPost, "/api/topology/test-query", `{"query":"x","mode":"simulate"}`); got.Code != http.StatusBadRequest {
		t.Errorf("admin simulate answered %d, want 400 (dry run only)", got.Code)
	}
}

// Previews are limited per account, so an open sign-up cannot be used to make
// the Router evaluate signals without end.
func TestRoutingPreviewsAreLimitedPerAccount(t *testing.T) {
	var previews atomic.Int32
	server, principals := setupPrincipalServer(t, previewUpstream(t, &previews))
	viewer, admin := principals[3], principals[0]
	limited := 0
	for attempt := 0; attempt < 40; attempt++ {
		got := serveAs(server, viewer, http.MethodPost, "/api/topology/test-query", `{"query":"x"}`)
		switch got.Code {
		case http.StatusOK:
		case http.StatusTooManyRequests:
			limited++
			if got.Header().Get("Retry-After") == "" {
				t.Fatal("a limited preview carries no Retry-After")
			}
		default:
			t.Fatalf("preview %d answered %d", attempt, got.Code)
		}
	}
	if allowed := 40 - limited; allowed != 30 {
		t.Fatalf("a viewer got %d previews in a minute, want 30", allowed)
	}
	if got := serveAs(server, admin, http.MethodPost, "/api/topology/test-query", `{"query":"x"}`); got.Code != http.StatusOK {
		t.Fatalf("another account's preview answered %d; the limit is per account", got.Code)
	}
}
