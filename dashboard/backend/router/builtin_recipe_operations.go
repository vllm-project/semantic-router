package router

import (
	"net/http"

	"github.com/vllm-project/semantic-router/dashboard/backend/apicontract"
	"github.com/vllm-project/semantic-router/dashboard/backend/handlers"
)

var listBuiltinRecipesOperation = apicontract.Operation{
	ID:      "listBuiltinRecipes",
	Summary: "List the routing recipes installed with vllm-sr",
	Description: "Reads the bundles packaged with the Dashboard. Each decision states the distinct models it needs; " +
		"a decision that responds without calling a backend has a null algorithm and needs none. " +
		"A recipe is set up with `vllm-sr serve --recipe <id>` and the Dashboard's recipe setup.",
	Responses: map[int]apicontract.Response{
		http.StatusOK:                 apicontract.JSONResponse[handlers.BuiltinRecipeCatalog]("Installed bundles, their recipes, and each decision's candidate pool"),
		http.StatusBadGateway:         apicontract.JSONResponse[handlers.BuiltinRecipeErrorResponse]("The installed vllm-sr package returned an invalid listing"),
		http.StatusServiceUnavailable: apicontract.JSONResponse[handlers.BuiltinRecipeErrorResponse]("The installed vllm-sr package could not be run"),
	},
}
