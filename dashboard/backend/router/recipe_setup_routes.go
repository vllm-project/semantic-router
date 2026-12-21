package router

import (
	"net/http"

	"github.com/vllm-project/semantic-router/dashboard/backend/apicontract"
	"github.com/vllm-project/semantic-router/dashboard/backend/auth"
	"github.com/vllm-project/semantic-router/dashboard/backend/config"
	"github.com/vllm-project/semantic-router/dashboard/backend/handlers"
	"github.com/vllm-project/semantic-router/dashboard/backend/recipe"
	"github.com/vllm-project/semantic-router/dashboard/backend/setupmode"
)

// The setup of a recipe started by `vllm-sr serve --recipe`: what to bind,
// connections, bindings, test calls, the routing preview and activation.
// Every operation but connect answers 409 when no recipe is being set up.

func recipeSetupErrors(extra map[int]string) map[int]apicontract.Response {
	responses := map[int]apicontract.Response{
		http.StatusBadRequest:          apicontract.JSONResponse[handlers.RecipeSetupErrorResponse]("The body is invalid, or the recipe or catalog refused it"),
		http.StatusConflict:            apicontract.JSONResponse[handlers.RecipeSetupErrorResponse]("No recipe is being set up"),
		http.StatusServiceUnavailable:  apicontract.JSONResponse[handlers.RecipeSetupErrorResponse]("The installed vllm-sr package or the provider catalog is unavailable"),
		http.StatusInternalServerError: apicontract.JSONResponse[handlers.RecipeSetupErrorResponse]("The setup's draft or key store failed"),
	}
	for status, description := range extra {
		responses[status] = apicontract.JSONResponse[handlers.RecipeSetupErrorResponse](description)
	}
	return responses
}

// recipeSetupViewResponses describes a mutation that answers with the view
// getRecipeSetup returns, which the document describes once there.
func recipeSetupViewResponses(extra map[int]string) map[int]apicontract.Response {
	responses := recipeSetupErrors(extra)
	responses[http.StatusOK] = apicontract.Response{
		Description: "The setup's view after the change, as getRecipeSetup returns it",
		Content: map[string]apicontract.Media{"application/json": {Schema: &apicontract.Schema{
			Type: "object", Description: "The body getRecipeSetup returns.",
		}}},
	}
	return responses
}

var recipeSetupViewOperation = apicontract.Operation{
	ID:          "getRecipeSetup",
	Summary:     "The recipe being set up",
	Description: "The recipe's decisions and model slots with the style's recommendations, the connections (never their keys), the bindings, the test results, and the readiness of every decision.",
	Responses: func() map[int]apicontract.Response {
		responses := recipeSetupErrors(nil)
		responses[http.StatusOK] = apicontract.JSONResponse[handlers.RecipeSetupView]("The recipe's document, the user's connections and bindings, and the activation rule applied to them")
		return responses
	}(),
}

var recipeSetupStyleOperation = apicontract.Operation{
	ID:        "setRecipeSetupStyle",
	Summary:   "Switch the recommendation style",
	Request:   apicontract.JSONRequest[handlers.RecipeSetupStyleRequest]("A style the recipe supports"),
	Responses: recipeSetupViewResponses(nil),
}

var recipeSetupConnectionOperation = apicontract.Operation{
	ID:          "saveRecipeSetupConnection",
	Summary:     "Add or edit a connection",
	Description: "The key goes into the instance's key store at once and is never returned. Unbound slots whose recommended model the source serves are bound to it. The view adds connection, the saved connection's id, and auto_bound, the slots it bound.",
	Request:     apicontract.JSONRequest[handlers.RecipeSetupConnectionRequest]("A provider of the catalog, its base URL and its key"),
	Responses: recipeSetupViewResponses(map[int]string{
		http.StatusForbidden: "Read-only mode, or a stored key would be sent to a new address",
		http.StatusNotFound:  "The connection to edit does not exist",
	}),
}

var recipeSetupRemoveConnectionOperation = apicontract.Operation{
	ID:        "removeRecipeSetupConnection",
	Summary:   "Remove a connection and its bindings",
	Request:   apicontract.JSONRequest[handlers.RecipeSetupConnectionIDRequest]("The connection's id"),
	Responses: recipeSetupViewResponses(map[int]string{http.StatusNotFound: "The connection does not exist"}),
}

var recipeSetupRefreshModelsOperation = apicontract.Operation{
	ID:        "refreshRecipeSetupConnectionModels",
	Summary:   "List a connection's models again",
	Request:   apicontract.JSONRequest[handlers.RecipeSetupConnectionIDRequest]("The connection's id"),
	Responses: recipeSetupViewResponses(map[int]string{http.StatusNotFound: "The connection does not exist"}),
}

var recipeSetupBindOperation = apicontract.Operation{
	ID:        "bindRecipeSetupSlot",
	Summary:   "Put a connection's model in a slot",
	Request:   apicontract.JSONRequest[handlers.RecipeSetupBindRequest]("The slot, the connection, the model's id there, and facts for a model the catalog doesn't know"),
	Responses: recipeSetupViewResponses(map[int]string{http.StatusNotFound: "The connection does not exist"}),
}

var recipeSetupUnbindOperation = apicontract.Operation{
	ID:        "unbindRecipeSetupSlot",
	Summary:   "Return a slot to its recommendation, unbound",
	Request:   apicontract.JSONRequest[handlers.RecipeSetupSlotRequest]("The slot"),
	Responses: recipeSetupViewResponses(nil),
}

var recipeSetupTestOperation = apicontract.Operation{
	ID:          "testRecipeSetupModels",
	Summary:     "Make the test calls of bound models",
	Description: "A real inference at each source: a reply, then a tool call where the slot's decisions need tools and an image input where they need images.",
	Request:     apicontract.JSONRequest[handlers.RecipeSetupTestRequest]("The slots to test; none tests every bound slot"),
	Responses:   recipeSetupViewResponses(nil),
}

var recipeSetupPreviewOperation = apicontract.Operation{
	ID:          "previewRecipeSetupRouting",
	Summary:     "Route a prompt without calling a model",
	Description: "The Router's routing preview of the recipe as it runs during setup: the decision, its steps and the matched signals.",
	Request:     apicontract.JSONRequest[handlers.RecipeSetupPreviewRequest]("A prompt or a conversation"),
	Responses: func() map[int]apicontract.Response {
		responses := recipeSetupErrors(nil)
		responses[http.StatusOK] = apicontract.JSONResponse[handlers.RecipeSetupPreviewResponse]("Where the Router would send the prompt, and why")
		return responses
	}(),
}

var recipeSetupActivateOperation = apicontract.Operation{
	ID:          "activateRecipeSetup",
	Summary:     "Activate the recipe and end its setup",
	Description: "Retests every bound model, then refuses with 409 and the readiness unless every decision that calls a model has a live one. Otherwise composes the recipe with its live models, saves it as a config save does and hot-reloads the Router.",
	Responses: func() map[int]apicontract.Response {
		responses := recipeSetupErrors(map[int]string{
			http.StatusForbidden: "Read-only mode, or the caller may not save the keys' references",
		})
		plain := apicontract.SchemaFor[handlers.RecipeSetupErrorResponse]()
		plain.AdditionalProperties = false
		responses[http.StatusConflict] = apicontract.JSONOneOfResponse(
			"No recipe is being set up, or a decision has no live model (readiness says which)",
			plain,
			apicontract.SchemaFor[handlers.RecipeSetupActivationRefusal](),
		)
		responses[http.StatusOK] = apicontract.JSONResponse[handlers.RecipeSetupActivateResponse]("The recipe is active, or saved and waiting for the Router")
		return responses
	}(),
}

var recipeSetupConnectOperation = apicontract.Operation{
	ID:          "getRecipeSetupConnect",
	Summary:     "How clients connect to the recipe",
	Description: "The endpoint, the model names and each harness's connect command or manual settings; after activation, for the recipe it activated.",
	Responses: func() map[int]apicontract.Response {
		responses := recipeSetupErrors(nil)
		responses[http.StatusOK] = apicontract.JSONResponse[handlers.RecipeSetupConnectInfo]("Connection details")
		return responses
	}(),
}

var recipeSetupHarnessesOperation = apicontract.Operation{
	ID:          "listSetupHarnesses",
	Summary:     "The agent harnesses vllm-sr connect sets up",
	Description: "Every harness the installed vllm-sr package connects, as a recipe's setup lists them, with its support level, connect command and a note on what it writes; with or without a recipe being set up.",
	Responses: func() map[int]apicontract.Response {
		responses := recipeSetupErrors(nil)
		responses[http.StatusOK] = apicontract.JSONResponse[handlers.RecipeSetupHarnesses]("The harnesses")
		return responses
	}(),
}

func registerRecipeSetupRoutes(mux routeRegistrar, cfg *config.Config, setupResolver *setupmode.Resolver, store *recipe.Store) {
	readonly := cfg.ReadonlyMode || !cfg.RuntimeConfigWritable
	service := handlers.NewRecipeSetupService(
		cfg.AbsConfigPath, cfg.ConfigDir, readonly, setupResolver,
		handlers.NewPackagedRecipeSetupRunner(cfg.PythonPath), cfg.RouterAPIURL, store,
	)
	registerRouteFunc(mux, auth.ProtectedRoute("/api/setup/recipe", auth.PermConfigRead, auth.SensitivitySensitive, auth.ResourceOwnerConfig, http.MethodGet).
		Describe(http.MethodGet, recipeSetupViewOperation), service.View)
	registerRouteFunc(mux, auth.ProtectedRoute("/api/setup/recipe/connect", auth.PermConfigRead, auth.SensitivityOperational, auth.ResourceOwnerConfig, http.MethodGet).
		Describe(http.MethodGet, recipeSetupConnectOperation), service.Connect)
	registerRouteFunc(mux, auth.ProtectedRoute("/api/setup/harnesses", auth.PermConfigRead, auth.SensitivityOperational, auth.ResourceOwnerConfig, http.MethodGet).
		Describe(http.MethodGet, recipeSetupHarnessesOperation), service.Harnesses)
	for _, route := range []struct {
		path, action string
		permission   string
		sensitivity  auth.Sensitivity
		operation    apicontract.Operation
		handler      http.HandlerFunc
	}{
		{"/api/setup/recipe/style", "setup.recipe.style", auth.PermConfigWrite, auth.SensitivitySensitive, recipeSetupStyleOperation, service.SetStyle},
		{"/api/setup/recipe/connections", "setup.recipe.connection_save", auth.PermConfigWrite, auth.SensitivitySecret, recipeSetupConnectionOperation, service.SaveConnection},
		{"/api/setup/recipe/connections/remove", "setup.recipe.connection_remove", auth.PermConfigWrite, auth.SensitivitySensitive, recipeSetupRemoveConnectionOperation, service.RemoveConnection},
		{"/api/setup/recipe/connections/models", "setup.recipe.connection_models", auth.PermConfigWrite, auth.SensitivitySensitive, recipeSetupRefreshModelsOperation, service.RefreshConnectionModels},
		{"/api/setup/recipe/bind", "setup.recipe.bind", auth.PermConfigWrite, auth.SensitivitySensitive, recipeSetupBindOperation, service.Bind},
		{"/api/setup/recipe/unbind", "setup.recipe.unbind", auth.PermConfigWrite, auth.SensitivitySensitive, recipeSetupUnbindOperation, service.Unbind},
		{"/api/setup/recipe/test", "setup.recipe.test", auth.PermConfigWrite, auth.SensitivitySensitive, recipeSetupTestOperation, service.Test},
		{"/api/setup/recipe/preview", "setup.recipe.preview", auth.PermConfigWrite, auth.SensitivitySensitive, recipeSetupPreviewOperation, service.Preview},
		{"/api/setup/recipe/activate", "setup.recipe.activate", auth.PermConfigDeploy, auth.SensitivitySecret, recipeSetupActivateOperation, service.Activate},
	} {
		registerRouteFunc(mux, auth.ProtectedMutationRoute(route.path, route.permission, route.action, route.sensitivity, auth.ResourceOwnerConfig, 64<<10, http.MethodPost).
			Describe(http.MethodPost, route.operation), route.handler)
	}
}
