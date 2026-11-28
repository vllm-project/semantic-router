//go:build !windows

package apiserver

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/pooldiagnostics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerruntime"
)

func TestPoolDiagnosticsScopeSnapshotAndReadOnly(t *testing.T) {
	s, _, _ := newSnapshotAPIServer(t, nil)
	snapshot := s.runtimeRegistry.ConfigSnapshot()
	recipe := snapshot.Config().DefaultRecipe()
	require.NotEmpty(t, recipe.Profile.Decisions)
	var leases atomic.Int32
	s.runtimeRegistry.PublishRouterRuntimeSnapshot(routerruntime.RouterRuntimeSnapshot{Config: snapshot.Config(), ConfigSnapshot: snapshot, AcquireClassification: func() (func(), bool) { leases.Add(1); return func() { leases.Add(-1) }, true }})
	before, _ := json.Marshal(snapshot.Config())
	request := PoolDiagnosticRequest{Recipe: string(recipe.Name), Decision: recipe.Profile.Decisions[0].Name, Profile: pooldiagnostics.Profile{ID: "text-v1", InputTokens: 1000, OutputTokens: 1000, Currency: "USD", QualityIndex: "vllm-sr/intelligence@1.0.0", RequiredCapabilities: []string{"chat"}}}
	send := func(req PoolDiagnosticRequest) *httptest.ResponseRecorder {
		body, err := json.Marshal(req)
		require.NoError(t, err)
		w := httptest.NewRecorder()
		s.setupRoutes().ServeHTTP(w, httptest.NewRequest(http.MethodPost, apiDiagnosticsPath+"/model-pools", bytes.NewReader(body)))
		return w
	}
	w := send(request)
	require.Equal(t, 200, w.Code, w.Body.String())
	var report PoolDiagnosticResponse
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &report))
	require.Equal(t, snapshot.Version(), report.ConfigVersion)
	require.Equal(t, snapshot.Hash(), report.ConfigHash)
	require.Len(t, report.Report.Candidates, len(recipe.Profile.Decisions[0].ModelRefs))
	require.Equal(t, int32(0), leases.Load())
	after, _ := json.Marshal(snapshot.Config())
	require.Equal(t, string(before), string(after))
	request.Recipe = "foreign"
	require.Equal(t, 404, send(request).Code)
	request.Recipe = string(recipe.Name)
	request.Decision = "foreign"
	require.Equal(t, 404, send(request).Code)
	request.Decision = ""
	require.Equal(t, 400, send(request).Code)
}

func TestPoolDiagnosticsRequiresConfigReadAndRejectsInvalidInput(t *testing.T) {
	for _, route := range apiPoolDiagnosticRoutes() {
		require.Equal(t, PermConfigRead, route.Permission)
		require.Equal(t, SensitivityConfig, route.Sensitivity)
	}
	t.Setenv("POOL_DIAGNOSTIC_TOKEN", "pool-token")
	s := testManagementAPIServer(t, config.ManagementAPIConfig{Auth: config.ManagementAPIAuthConfig{Mode: config.ManagementAuthModeBearer, Tokens: []config.ManagementAPITokenRef{{Env: "POOL_DIAGNOSTIC_TOKEN", Role: "viewer"}}, Roles: config.DefaultManagementAPIRoles()}})
	for _, auth := range []bool{false, true} {
		w := httptest.NewRecorder()
		r := httptest.NewRequest(http.MethodPost, apiDiagnosticsPath+"/model-pools", bytes.NewBufferString(`{"unexpected":true}`))
		if auth {
			r.Header.Set("Authorization", "Bearer pool-token")
		}
		s.setupRoutes().ServeHTTP(w, r)
		if auth {
			require.Equal(t, 400, w.Code, w.Body.String())
		} else {
			require.Equal(t, 401, w.Code, w.Body.String())
		}
	}
}

func TestPoolDiagnosticsUnavailableSnapshot(t *testing.T) {
	s := &ClassificationAPIServer{}
	body := `{"recipe":"default","decision":"pool","profile":{"id":"text-v1","input_tokens":1000,"output_tokens":1000,"currency":"USD","quality_index":"test/overall@1","required_capabilities":["chat"]}}`
	w := httptest.NewRecorder()
	s.handlePoolDiagnostics(w, httptest.NewRequest(http.MethodPost, apiDiagnosticsPath+"/model-pools", bytes.NewBufferString(body)))
	require.Equal(t, 503, w.Code, w.Body.String())
}
