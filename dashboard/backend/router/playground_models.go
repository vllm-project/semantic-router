package router

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httputil"
	"net/url"
	"slices"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/dashboard/backend/apicontract"
	"github.com/vllm-project/semantic-router/dashboard/backend/auth"
	"github.com/vllm-project/semantic-router/dashboard/backend/config"
	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/publicmodels"
)

const playgroundModelsPath = "/api/playground/protected-models"

func registerPlaygroundModels(mux routeRegistrar, cfg *config.Config, inferenceProxy *httputil.ReverseProxy) {
	client := &http.Client{
		Timeout:       5 * time.Second,
		CheckRedirect: func(_ *http.Request, _ []*http.Request) error { return http.ErrUseLastResponse },
	}
	if inferenceProxy != nil {
		client.Transport = inferenceProxy.Transport
	}
	operation := apicontract.Operation{
		ID:          "listProtectedPlaygroundModels",
		Summary:     "List protected models available in Playground",
		Description: "Returns protected chat entrypoints visible to the keys configured for Playground. Only Dashboard admins with playground.protected.run can see them.",
		Responses: map[int]apicontract.Response{
			http.StatusOK:         apicontract.JSONResponse[publicmodels.OpenAIModelList]("Protected Playground models"),
			http.StatusBadGateway: apicontract.TextResponse("The inference gateway configuration is unavailable"),
		},
	}
	contract := auth.ProtectedRoute(playgroundModelsPath, auth.PermInferenceRun, auth.SensitivitySensitive, auth.ResourceOwnerInference, http.MethodGet).
		Describe(http.MethodGet, operation)
	registerRouteFunc(mux, contract, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-store")
		list := publicmodels.OpenAIModelList{Object: "list", Data: []publicmodels.OpenAIModel{}}
		if inferenceProxy != nil && canUsePlaygroundKeys(r) && auth.RevalidateAdminPermission(r.Context(), auth.PermPlaygroundProtected) == nil {
			target, policies, err := readPlaygroundGateway(cfg)
			if err != nil {
				http.Error(w, "The Playground inference gateway is unavailable", http.StatusBadGateway)
				return
			}
			models := discoverProtectedPlaygroundModels(r.Context(), client, target, policies)
			if auth.RevalidateAdminPermission(r.Context(), auth.PermPlaygroundProtected) == nil {
				list.Data = append(list.Data, models...)
			}
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(list)
	})
}

// Ask the inference gateway what each configured key can see. Keep only the
// aliases that select that key for chat, even when a key opens other models.
func discoverProtectedPlaygroundModels(ctx context.Context, client *http.Client, target *url.URL, policies playgroundClientPolicies) []publicmodels.OpenAIModel {
	ctx, cancel := context.WithTimeout(ctx, client.Timeout)
	defer cancel()
	allowedEnvs := playgroundAllowedKeyEnvs()
	keys := make(map[string]map[string]bool)
	for model, policy := range policies {
		if key := readPlaygroundKey(policy, allowedEnvs); key != "" {
			if keys[key] == nil {
				keys[key] = make(map[string]bool)
			}
			keys[key][model] = true
		}
	}
	endpoint := target.JoinPath("v1", "models").String()
	var models []publicmodels.OpenAIModel
	for key, aliases := range keys {
		if ctx.Err() != nil {
			break
		}
		for _, model := range fetchPlaygroundModels(ctx, client, endpoint, key) {
			if aliases[model.ID] && model.Routing.API == routerconfig.ChatAPI && model.Routing.Selectable {
				models = append(models, model)
				delete(aliases, model.ID)
			}
		}
	}
	slices.SortStableFunc(models, func(a, b publicmodels.OpenAIModel) int { return strings.Compare(a.ID, b.ID) })
	return models
}

func fetchPlaygroundModels(ctx context.Context, client *http.Client, endpoint, key string) []publicmodels.OpenAIModel {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return nil
	}
	req.Header.Set("Authorization", "Bearer "+key)
	req.Header.Set("Accept", "application/json")
	response, err := client.Do(req)
	if err != nil {
		return nil
	}
	defer func() { _ = response.Body.Close() }()
	var catalog publicmodels.OpenAIModelList
	if response.StatusCode != http.StatusOK || json.NewDecoder(io.LimitReader(response.Body, playgroundBodyLimit)).Decode(&catalog) != nil {
		return nil
	}
	return catalog.Data
}
