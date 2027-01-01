package router

import (
	"net/http"
	"slices"

	"github.com/vllm-project/semantic-router/dashboard/backend/auth"
)

// readonlyGuard refuses, in read-only mode, every state-changing request to a
// route that needs config.write: the Router configuration, Recipes and their
// packages, setup imports and model discovery. Dashboard accounts and the
// dashboard's own state stay writable.
func readonlyGuard(next http.Handler, routes auth.RoutePolicyResolver) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Method {
		case http.MethodGet, http.MethodHead, http.MethodOptions:
		default:
			policy, lookup := routes.LookupRoutePolicy(r.Method, r.URL.Path)
			if lookup == auth.RouteFound &&
				(policy.Permission == auth.PermConfigWrite || slices.Contains(policy.AdditionalPermissions, auth.PermConfigWrite)) {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusForbidden)
				_, _ = w.Write([]byte(`{"error":"read_only","message":"The dashboard is read-only: the Router configuration is managed elsewhere."}`))
				return
			}
		}
		next.ServeHTTP(w, r)
	})
}
