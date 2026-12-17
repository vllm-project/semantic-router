package extproc

import (
	"encoding/json"
	"strings"
	"testing"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	typev3 "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/clientauth"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

func TestModelsInterceptorServesOnlyTheListPath(t *testing.T) {
	router := &OpenAIRouter{Config: &config.RouterConfig{}}
	tests := []struct {
		path   string
		status typev3.StatusCode
	}{
		{path: "/v1/models", status: typev3.StatusCode_OK},
		{path: "/v1/models?trace=1", status: typev3.StatusCode_OK},
		{path: "/v1/models/", status: typev3.StatusCode_OK},
		{path: "/v1/models/gpt-4o-mini", status: typev3.StatusCode_NotFound},
		{path: "/v1/models-extra", status: typev3.StatusCode_NotFound},
		{path: "/v1/modelsfoo", status: typev3.StatusCode_NotFound},
	}
	for _, test := range tests {
		t.Run(test.path, func(t *testing.T) {
			response, err := router.handleRequestHeaders(
				newRequestHeaders("GET", test.path),
				&RequestContext{Headers: map[string]string{}},
			)
			if err != nil {
				t.Fatalf("handleRequestHeaders: %v", err)
			}
			immediate := response.GetImmediateResponse()
			if immediate == nil {
				t.Fatalf("expected an immediate response, got %+v", response)
			}
			if got := immediate.GetStatus().GetCode(); got != test.status {
				t.Fatalf("status = %s, want %s; body: %s", got, test.status, immediate.GetBody())
			}
			if test.status != typev3.StatusCode_OK {
				return
			}
			var list OpenAIModelList
			if json.Unmarshal(immediate.GetBody(), &list) != nil || list.Object != "list" {
				t.Fatalf("body = %s, want a model list", immediate.GetBody())
			}
		})
	}
}

func TestExtProcModelDiscoveryFiltersByClientAndListener(t *testing.T) {
	router := newRouterWithSkipProcessingGate(true)
	router.Config.Entrypoints = []config.EntrypointMapping{
		{ModelNames: []string{"public"}, Recipe: config.DefaultRecipeName},
		{ModelNames: []string{"fast", "fast-alias"}, Recipe: config.DefaultRecipeName, ClientAuth: &config.EntrypointClientAuth{
			Type: config.ClientAuthBearerAPIKey, APIKeyEnvs: []string{"FAST_KEY"},
		}},
		{ModelNames: []string{"slow"}, Recipe: config.DefaultRecipeName, ClientAuth: &config.EntrypointClientAuth{
			Type: config.ClientAuthBearerAPIKey, APIKeyEnvs: []string{"SLOW_KEY"},
		}},
	}
	policy, problems := clientauth.Compile(router.Config.Entrypoints, false, func(name string) (string, bool) {
		key, ok := map[string]string{"FAST_KEY": "fast-key", "SLOW_KEY": "slow-key"}[name]
		return key, ok
	})
	require.Empty(t, problems)
	router.fileClientAuth = policy
	for _, tc := range []struct {
		name, header, key string
		want              []string
	}{
		{"missing", headers.Authorization, "", []string{"public"}},
		{"correct", headers.Authorization, "Bearer fast-key", []string{"public", "fast-alias"}},
		{"different entrypoint", headers.Authorization, "Bearer slow-key", []string{"public", "slow"}},
		{"wrong", headers.Authorization, "Bearer other-key", []string{"public"}},
		{"alternate header", "api-key", "fast-key", []string{"public"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			request := newSkipProcessingRequestHeaders("GET", "/v1/models?client_version=1", "true")
			request.RequestHeaders.Headers.Headers = append(request.RequestHeaders.Headers.Headers, &core.HeaderValue{Key: tc.header, RawValue: []byte(tc.key)})
			ctx := &RequestContext{
				Headers:        map[string]string{},
				ListenerModels: routing.ListenerModels{"public", "fast-alias", "slow"},
			}
			response, err := router.handleRequestHeaders(request, ctx)
			require.NoError(t, err)
			immediate := response.GetImmediateResponse()
			require.Equal(t, typev3.StatusCode_OK, immediate.GetStatus().GetCode())
			var list codexModelCatalog
			require.NoError(t, json.Unmarshal(immediate.GetBody(), &list))
			require.NotNil(t, list.Models, "Codex catalog must remain an empty array")
			names := make([]string, 0, len(list.Data))
			for _, model := range list.Data {
				names = append(names, model.ID)
			}
			require.ElementsMatch(t, tc.want, names)
			require.Equal(t, "no-store", immediateHeaderValue(response, "cache-control"))
		})
	}
}

func TestExtProcModelDiscoveryUsesStrictModeDuringKeyRotation(t *testing.T) {
	t.Setenv("FAST_KEY", "old-key")
	t.Setenv("FAST_KEY_NEXT", "new-key")
	document := strings.Replace(clientAuthTestConfig, "  - model_names: [company/public]\n    recipe: default\n", "", 1)
	document = strings.Replace(document, "  router:\n", "  router:\n    entrypoints_only: true\n    list_backend_models: true\n", 1)
	initial, initialSnapshot := clientAuthGenerationFrom(t, document, NewMockResponseStore(), "FAST_KEY")
	service := NewRouterServiceForSnapshot(initial, initialSnapshot)
	t.Cleanup(func() { require.NoError(t, service.Close()) })

	list := func(process func(ext_proc.ExternalProcessor_ProcessServer) error, key string, want ...string) {
		t.Helper()
		request := newRequestHeaders("GET", "/v1/models")
		request.RequestHeaders.EndOfStream = true
		if key != "" {
			request.RequestHeaders.Headers.Headers = append(request.RequestHeaders.Headers.Headers, &core.HeaderValue{
				Key: headers.Authorization, Value: "Bearer " + key,
			})
		}
		stream := NewMockStream([]*ext_proc.ProcessingRequest{{Request: request}})
		require.NoError(t, process(stream))
		require.Len(t, stream.Responses, 1)
		response := stream.Responses[0].GetImmediateResponse()
		require.Equal(t, typev3.StatusCode_OK, response.GetStatus().GetCode())
		var payload OpenAIModelList
		require.NoError(t, json.Unmarshal(response.GetBody(), &payload))
		require.NotNil(t, payload.Data, "the listing must be a JSON array")
		names := make([]string, 0, len(payload.Data))
		for _, model := range payload.Data {
			names = append(names, model.ID)
		}
		require.ElementsMatch(t, want, names)
	}
	list(service.Process, "")
	list(service.Process, "wrong-key")
	list(service.Process, "old-key", "company/fast")

	retained, err := service.Pin()
	require.NoError(t, err)
	defer retained.Release()
	rotated, rotatedSnapshot := clientAuthGenerationFrom(t, document, NewMockResponseStore(), "FAST_KEY_NEXT")
	require.NoError(t, service.swapSnapshot(rotated, rotatedSnapshot, nil))
	list(retained.Router.Process, "old-key")
	list(service.Process, "old-key")
	list(service.Process, "new-key", "company/fast")
}

func TestModelDiscoveryCannotSkipProcessing(t *testing.T) {
	router := newRouterWithSkipProcessingGate(true)
	ctx := &RequestContext{Headers: map[string]string{}}
	response, err := router.handleRequestHeaders(newSkipProcessingRequestHeaders("GET", "/v1/models", "true"), ctx)
	require.NoError(t, err)
	require.False(t, ctx.SkipProcessing)
	require.Equal(t, typev3.StatusCode_OK, response.GetImmediateResponse().GetStatus().GetCode())
}
