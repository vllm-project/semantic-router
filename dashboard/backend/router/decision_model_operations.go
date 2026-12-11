package router

import (
	"net/http"

	"github.com/vllm-project/semantic-router/dashboard/backend/apicontract"
	"github.com/vllm-project/semantic-router/dashboard/backend/handlers"
)

var decisionRoutesOperation = apicontract.Operation{
	ID:      "listDecisionRoutes",
	Summary: "List active System One routes",
	Description: "Reads the configured frontend without probing models. available describes routing availability, not backend health. " +
		"Each route includes model, recipe, algorithms, question_types, and execution_timeout_ms. " +
		"The timeout is the largest algorithm budget deadline in the recipe; it bounds signals and the selected algorithm together.",
	Responses: decisionRouteResponses("Frontend route inventory with available and routes"),
}

var decisionRouteRunOperation = apicontract.Operation{
	ID:      "runDecisionRoute",
	Summary: "Run an active System One route",
	Description: "Runs an operator diagnostic using configured management credentials. Browser credentials are not forwarded; " +
		"no public listener API key is needed. The frontend validates the native request and owns route selection. " +
		"Signals and the selected algorithm share one deadline and physical call ledger, with per-decision limits tightening the request ceiling.",
	Request:   decisionRouteRequestBody(),
	Responses: decisionRouteResponses("Selected native response with routing outcome: recipe, decision, algorithm, stage, selected_model, quality, and model_calls"),
}

func decisionRouteRequestBody() *apicontract.RequestBody {
	body := apicontract.JSONRequest[handlers.DecisionModelRouteRequest]("An active route model alias and the original native request")
	schema := body.Content["application/json"].Schema
	schema.AdditionalProperties = false
	// The Dashboard checks only this envelope. Keep the native object open so
	// it does not invent a second copy of the frontend's versioned protocol.
	schema.Properties["request"] = apicontract.Schema{
		Type:                 "object",
		AdditionalProperties: true,
		Description:          "System One request containing state and named questions; validated by the configured frontend",
	}
	return body
}

func decisionRouteResponses(success string) map[int]apicontract.Response {
	responses := map[int]apicontract.Response{
		http.StatusOK:                    apicontract.JSONResponse[map[string]any](success),
		http.StatusBadRequest:            apicontract.JSONResponse[map[string]any]("Invalid request wrapper or native request"),
		http.StatusNotFound:              apicontract.JSONResponse[map[string]any]("The frontend endpoint or selected route is not available"),
		http.StatusRequestEntityTooLarge: apicontract.JSONResponse[map[string]any]("The request exceeds 2 MiB"),
		http.StatusBadGateway:            apicontract.JSONResponse[map[string]any]("The frontend is unreachable or returned an invalid response"),
		http.StatusServiceUnavailable:    apicontract.JSONResponse[map[string]any]("The route is unavailable, the request was canceled, or no escalate stage could resolve the request"),
		http.StatusGatewayTimeout:        apicontract.JSONResponse[map[string]any]("The frontend or selected algorithm deadline elapsed"),
	}
	for _, status := range []int{http.StatusUnauthorized, http.StatusForbidden} {
		responses[status] = apicontract.EitherResponse(
			"Text for Dashboard authentication or permission failures; JSON for a frontend management authorization failure",
			apicontract.TextResponse(""), apicontract.JSONResponse[map[string]any](""),
		)
	}
	return responses
}

var decisionCapabilitiesOperation = apicontract.Operation{
	ID:      "getDecisionModelCapabilities",
	Summary: "List decision deployments and what they serve",
	Description: "The model runtime's decision deployments, and the external decision APIs the configuration's model catalog declares. " +
		"An external deployment carries external, its endpoint and its credential mode (auth); the runtime never lists it.",
	Responses: map[int]apicontract.Response{
		http.StatusOK:         apicontract.JSONResponse[handlers.DecisionModelCapabilities]("Serving mode, timeout and deployments"),
		http.StatusBadGateway: apicontract.JSONResponse[map[string]any]("The model runtime is unreachable or returned an invalid response"),
	},
}

var decisionTestOperation = apicontract.Operation{
	ID:      "testDecisionModel",
	Summary: "Test one decision deployment",
	Description: "Sends one native System One request to the selected deployment: through the Router for a runtime deployment, " +
		"directly or through the configured local forward for an external API. credential is a delegated credential for one test " +
		"of an external API that answers with the requesting user's credential; it is sent once and never stored or logged.",
	Request: decisionTestRequestBody(),
	Responses: map[int]apicontract.Response{
		http.StatusOK:                    apicontract.JSONResponse[map[string]any]("The deployment's native answer"),
		http.StatusBadRequest:            apicontract.JSONResponse[map[string]any]("Invalid request, a request that is not an object, or a missing delegated credential"),
		http.StatusNotFound:              apicontract.JSONResponse[map[string]any]("The selected deployment is no longer available"),
		http.StatusRequestEntityTooLarge: apicontract.JSONResponse[map[string]any]("The request exceeds 2 MiB"),
		http.StatusBadGateway:            apicontract.JSONResponse[map[string]any]("The deployment is unreachable, refused the call or returned an invalid response"),
		http.StatusServiceUnavailable:    apicontract.JSONResponse[map[string]any]("The deployment is not ready, or the Dashboard holds no key for it"),
		http.StatusGatewayTimeout:        apicontract.JSONResponse[map[string]any]("The deployment did not answer in time"),
	},
}

func decisionTestRequestBody() *apicontract.RequestBody {
	body := apicontract.JSONRequest[handlers.DecisionModelTestRequest]("A deployment, a native System One request and, for a delegated external API, a credential")
	schema := body.Content["application/json"].Schema
	schema.AdditionalProperties = false
	schema.Properties["request"] = apicontract.Schema{
		Type:                 "object",
		AdditionalProperties: true,
		Description:          "System One request containing state and named questions",
	}
	return body
}

var decisionObservationsOperation = apicontract.Operation{
	ID:      "getDecisionModelObservations",
	Summary: "Summarize recent decision calls",
	Description: "From the Router's recent replay records: the requests that asked a decision model, those with a question that failed " +
		"or timed out, per model and per question, and the answers given. Latency comes from the Router's metrics when the " +
		"Dashboard reaches them; latency_unavailable and replay_unavailable say why a part is missing.",
	Responses: map[int]apicontract.Response{
		http.StatusOK: apicontract.JSONResponse[handlers.DecisionObservations]("Recent decision calls"),
	},
}
