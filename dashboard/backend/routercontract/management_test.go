package routercontract

import (
	"net/http"
	"reflect"
	"strings"
	"testing"
)

func TestManagementPolicyMatchesOnlyCompleteDeclaredMethodPaths(t *testing.T) {
	seen := map[string]bool{}
	for _, policy := range ManagementPolicies() {
		key := policy.Method + " " + policy.Path
		if seen[key] || len(policy.Permissions) == 0 {
			t.Fatalf("invalid policy: %+v", policy)
		}
		seen[key] = true
		if policy.Mutation && (policy.Method == http.MethodGet || policy.Method == http.MethodHead) {
			t.Fatalf("read mutation: %+v", policy)
		}
		path := strings.NewReplacer("{type}", "context", "{id}", "record-1", "{name}", "example", "{ref}", "a1b2c3").Replace(policy.Path)
		got, ok := LookupManagement(policy.Method, path)
		if !ok || !reflect.DeepEqual(got.Permissions, policy.Permissions) || got.Mutation != policy.Mutation {
			t.Fatalf("policy not addressable: %+v", policy)
		}
		if _, ok := LookupManagement(policy.Method, path+"/unexpected/extra/depth"); ok {
			t.Fatalf("prefix route leaked: %s", path)
		}
	}
	for _, test := range []struct{ method, path string }{
		{http.MethodPut, "/api/router/api/v1/config"},
		{http.MethodPatch, "/api/router/api/v1/config"},
		{http.MethodPost, "/api/router/api/v1/config/rollback"},
		{http.MethodGet, "/api/router/api/v1/response-cache/stats"},
		{http.MethodPost, "/api/router/api/v1/context-compression/preview"},
		{http.MethodDelete, "/api/router/api/v1/plugins/context/bindings"},
		{http.MethodGet, "/api/router/api/v1/plugins/../bindings"},
		{http.MethodGet, "/api/router/api/v1/plugins/%2e%2e/bindings"},
		{http.MethodGet, "/api/router/api/v1/plugins//bindings"},
		{http.MethodGet, "/api/router/api/v1/observability/replays/record/extra"},
		{http.MethodGet, "/api/router/api/v1/plugins/context/bindings/"},
		{http.MethodPost, "/api/router/api/v1/diagnostics/models/unknown"},
		{http.MethodPost, "/api/router/api/v1/inventory/model-runtime"},
		{http.MethodDelete, "/api/router/api/v1/inventory/model-runtime"},
		{http.MethodGet, "/api/router/API/v1/plugins"},
	} {
		if _, ok := LookupManagement(test.method, test.path); ok {
			t.Fatalf("undeclared route allowed: %+v", test)
		}
	}
}

func TestClassifierInventoryRequiresConfigWrite(t *testing.T) {
	policy, ok := LookupManagement(http.MethodGet, GatewayPrefix+"/api/v1/inventory/classifier")
	if !ok || !reflect.DeepEqual(policy.Permissions, []string{configWrite}) || policy.Mutation {
		t.Fatalf("classifier inventory policy = %+v, found = %v", policy, ok)
	}
}

// The routing-memory views carry labels and numbers derived from Replay, so
// reading them needs replay.read; the Dashboard never changes them.
func TestRoutingMemoryReadsNeedReplayRead(t *testing.T) {
	base := GatewayPrefix + "/api/v1/observability/routing-memory"
	for _, path := range []string{base + "/sessions", base + "/sessions/a1b2c3", base + "/fleet", base + "/mock"} {
		policy, ok := LookupManagement(http.MethodGet, path)
		if !ok || policy.Mutation || !reflect.DeepEqual(policy.Permissions, []string{replayRead}) {
			t.Fatalf("GET %s: %+v %v", path, policy, ok)
		}
	}
	for _, method := range []string{http.MethodPost, http.MethodPut, http.MethodDelete} {
		if _, ok := LookupManagement(method, base+"/sessions/a1b2c3"); ok {
			t.Fatalf("%s is exposed", method)
		}
	}
	if _, ok := LookupManagement(http.MethodGet, base+"/sessions/a1b2c3/raw"); ok {
		t.Fatal("a deeper routing-memory path is exposed")
	}
}
