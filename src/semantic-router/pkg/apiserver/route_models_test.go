//go:build !windows

package apiserver

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/clientauth"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/configsnapshot"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerruntime"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/services"
)

func TestOpenAIModelsEndpoint(t *testing.T) {
	tests := []struct {
		name                      string
		includeConfiguredModels   bool
		config                    *config.RouterConfig
		expectedModels            []string
		expectedModelResultLength int
	}{
		{
			name:                      "default excludes config models",
			includeConfiguredModels:   false,
			expectedModels:            []string{"vllm-sr/auto"},
			expectedModelResultLength: 1,
		},
		{
			name:                      "router option includes config models",
			includeConfiguredModels:   true,
			expectedModels:            []string{"vllm-sr/auto", "gpt-4o-mini", "llama-3.1-8b-instruct"},
			expectedModelResultLength: 3,
		},
		{
			name:   "entrypoint model names are exposed",
			config: openAIModelsEntrypointTestConfig(),
			expectedModels: []string{
				"vllm-sr/privacy",
				"vllm-sr/default-alias",
			},
			expectedModelResultLength: 2,
		},
		{
			name:   "algorithms do not publish implicit model names",
			config: openAIModelsLooperTestConfig(),
			expectedModels: []string{
				"vllm-sr/auto",
			},
			expectedModelResultLength: 1,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			apiServer := &ClassificationAPIServer{
				classificationSvc: services.NewPlaceholderClassificationService(),
				config:            openAIModelsTestConfigForCase(tt.config, tt.includeConfiguredModels),
			}

			req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
			rr := httptest.NewRecorder()
			apiServer.handleOpenAIModels(rr, req)

			if rr.Code != http.StatusOK {
				t.Fatalf("expected 200 OK, got %d", rr.Code)
			}

			var resp OpenAIModelList
			if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
				t.Fatalf("failed to parse response: %v", err)
			}

			assertOpenAIModelList(t, resp, tt.expectedModels, tt.expectedModelResultLength)
		})
	}
}

func TestRouterAPIModelDiscoveryUsesTheServingClientPolicy(t *testing.T) {
	t.Setenv("MODELS_CLIENT_KEY", "old-key")
	t.Setenv("MODELS_CLIENT_KEY_NEXT", "new-key")
	snapshot := func(env string, protectedOnly bool) *configsnapshot.Snapshot {
		t.Helper()
		cfg := openAIModelsEntrypointTestConfig()
		cfg.Entrypoints[0].ClientAuth = &config.EntrypointClientAuth{
			Type: config.ClientAuthBearerAPIKey, APIKeyEnvs: []string{env},
		}
		if protectedOnly {
			cfg.EntrypointsOnly = true
			cfg.Entrypoints = cfg.Entrypoints[:1]
		}
		installed, err := configsnapshot.NewManager(configsnapshot.Options{}).Install(context.Background(), configsnapshot.Update{Config: cfg})
		require.NoError(t, err)
		t.Cleanup(func() { _ = installed.Release(context.Background()) })
		return installed
	}
	initial := snapshot("MODELS_CLIENT_KEY", false)
	rotated := snapshot("MODELS_CLIENT_KEY_NEXT", false)
	registry := routerruntime.NewRegistry(nil)
	server := &ClassificationAPIServer{config: initial.Config(), runtimeRegistry: registry}
	list := func(key string, want ...string) {
		t.Helper()
		response := httptest.NewRecorder()
		request := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
		if key != "" {
			request.Header.Set("Authorization", "Bearer "+key)
		}
		server.handleOpenAIModels(response, request)
		require.Equal(t, http.StatusOK, response.Code, response.Body.String())
		require.Equal(t, "no-store", response.Header().Get("Cache-Control"))
		var payload OpenAIModelList
		require.NoError(t, json.Unmarshal(response.Body.Bytes(), &payload))
		require.NotNil(t, payload.Data, "the listing must be a JSON array")
		assertOpenAIModelList(t, payload, want, len(want))
	}
	const public, protected = "vllm-sr/default-alias", "vllm-sr/privacy"
	list("old-key", public) // No activated policy yet.
	active := initial.ClientAuth()
	publish := func(current *configsnapshot.Snapshot) {
		registry.PublishRouterRuntimeSnapshot(routerruntime.RouterRuntimeSnapshot{
			Config: current.Config(), ConfigSnapshot: current,
			ActiveClientAuth: func() *clientauth.Policy { return active },
		})
	}
	publish(initial)
	list("", public)
	list("old-key", public, protected)
	list("wrong-key", public)
	active = rotated.ClientAuth()
	list("old-key", public) // The serving owner has rotated the key before publication.
	publish(rotated)
	list("old-key", public)
	list("new-key", public, protected)

	protectedOnly := snapshot("MODELS_CLIENT_KEY_NEXT", true)
	active = protectedOnly.ClientAuth()
	publish(protectedOnly)
	list("")
	list("wrong-key")
	list("new-key", protected)
}

func TestRouterAPIModelDiscoveryRequiresManagementPermission(t *testing.T) {
	t.Setenv("MODELS_MANAGEMENT_TOKEN", "operator-token")
	t.Setenv("MODELS_DOCS_TOKEN", "docs-token")
	roles := config.DefaultManagementAPIRoles()
	roles["docs-reader"] = []string{string(PermDocsRead)}
	server := testManagementAPIServer(t, config.ManagementAPIConfig{Auth: config.ManagementAPIAuthConfig{
		Mode:  config.ManagementAuthModeBearer,
		Roles: roles,
		Tokens: []config.ManagementAPITokenRef{
			{Env: "MODELS_MANAGEMENT_TOKEN", Role: "viewer"},
			{Env: "MODELS_DOCS_TOKEN", Role: "docs-reader"},
		},
	}})
	mux := server.setupRoutes()

	for _, tc := range []struct {
		name      string
		token     string
		status    int
		errorCode string
	}{
		{name: "anonymous", status: http.StatusUnauthorized, errorCode: "UNAUTHORIZED"},
		{name: "missing config.read", token: "docs-token", status: http.StatusForbidden, errorCode: "FORBIDDEN"},
		{name: "viewer", token: "operator-token", status: http.StatusOK},
	} {
		t.Run(tc.name, func(t *testing.T) {
			request := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
			if tc.token != "" {
				request.Header.Set("Authorization", "Bearer "+tc.token)
			}
			response := httptest.NewRecorder()
			mux.ServeHTTP(response, request)
			require.Equal(t, tc.status, response.Code, response.Body.String())
			if tc.errorCode != "" {
				assertManagementErrorCode(t, response, tc.errorCode)
				return
			}
			require.Equal(t, "no-store", response.Header().Get("Cache-Control"))
		})
	}
}

func openAIModelsTestConfigForCase(cfg *config.RouterConfig, includeConfiguredModels bool) *config.RouterConfig {
	if cfg != nil {
		return cfg
	}
	return openAIModelsTestConfig(includeConfiguredModels)
}

func openAIModelsTestConfig(includeConfiguredModels bool) *config.RouterConfig {
	return &config.RouterConfig{
		BackendModels: config.BackendModels{
			VLLMEndpoints: []config.VLLMEndpoint{
				{
					Name:    "primary",
					Address: "127.0.0.1",
					Port:    8000,
					Weight:  1,
				},
			},
			ModelConfig: map[string]config.ModelParams{
				"gpt-4o-mini": {
					PreferredEndpoints: []string{"primary"},
				},
				"llama-3.1-8b-instruct": {
					PreferredEndpoints: []string{"primary"},
				},
			},
		},
		RouterOptions: config.RouterOptions{
			ListBackendModels: includeConfiguredModels,
		},
	}
}

func openAIModelsEntrypointTestConfig() *config.RouterConfig {
	return &config.RouterConfig{
		Recipes: []config.RoutingRecipe{
			{Name: config.DefaultRecipeName},
			{Name: "privacy", Description: "privacy profile"},
		},
		Entrypoints: []config.EntrypointMapping{
			{ModelNames: []string{"vllm-sr/privacy"}, Recipe: "privacy"},
			{ModelNames: []string{"vllm-sr/default-alias"}, Recipe: config.DefaultRecipeName},
		},
	}
}

func openAIModelsLooperTestConfig() *config.RouterConfig {
	return &config.RouterConfig{
		Looper: config.LooperConfig{Endpoint: "http://looper"},
		IntelligentRouting: config.IntelligentRouting{
			Decisions: []config.Decision{
				{
					Name:      "remom-route",
					ModelRefs: []config.ModelRef{{Model: "worker-a"}},
					Algorithm: &config.AlgorithmConfig{
						Type:  "remom",
						ReMoM: &config.ReMoMAlgorithmConfig{BreadthSchedule: []int{1}},
					},
				},
				{
					Name:      "fusion-route",
					ModelRefs: []config.ModelRef{{Model: "worker-a"}},
					Algorithm: &config.AlgorithmConfig{
						Type: "fusion",
					},
				},
				{
					Name:      "flow-route",
					ModelRefs: []config.ModelRef{{Model: "worker-a"}},
					Algorithm: &config.AlgorithmConfig{
						Type: "workflows",
					},
				},
			},
		},
	}
}

func assertOpenAIModelList(t *testing.T, resp OpenAIModelList, expectedModels []string, expectedLength int) {
	t.Helper()

	if resp.Object != "list" {
		t.Fatalf("expected object 'list', got %s", resp.Object)
	}

	got := map[string]bool{}
	for _, model := range resp.Data {
		got[model.ID] = true
		if model.Object != "model" {
			t.Fatalf("expected each item.object to be 'model', got %s", model.Object)
		}
		if model.Created == 0 {
			t.Fatalf("expected created timestamp to be non-zero")
		}
		if model.Routing.Resolution == "" {
			t.Fatalf("expected %s to declare routing metadata", model.ID)
		}
	}

	for _, model := range expectedModels {
		if !got[model] {
			t.Fatalf("expected list to contain %q, got: %v", model, got)
		}
	}
	if len(resp.Data) != expectedLength {
		t.Fatalf("expected %d models, got %d: %v", expectedLength, len(resp.Data), got)
	}
}
