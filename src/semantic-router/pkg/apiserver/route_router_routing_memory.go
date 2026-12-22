//go:build !windows

package apiserver

import (
	"net/http"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
)

const apiObservabilityRoutingMemoryPath = apiObservabilityPath + "/routing-memory"

// apiRouterRoutingMemoryRoutes serve what the Router remembers of each agent
// session's routing, from Router Replay: labels and numbers only, under the
// replay read permission.
func apiRouterRoutingMemoryRoutes() []apiRoute {
	policy := routePolicy{Permission: PermReplayRead, Sensitivity: SensitivityReplay}
	window := []OpenAPIParameter{
		queryParameter("since", "Keep the records of a window back from now (24h, 90m, 7d) or at or after an RFC 3339 time; the list and the fleet default to 24h.", "string"),
		queryParameter("recipe", "Keep one recipe's sessions.", "string"),
		queryParameter("harness", "Keep the sessions of the harnesses listed, comma-separated.", "string"),
	}
	route := func(path, description string, parameters []OpenAPIParameter, response apiRouteOption, errors ...int) apiRoute {
		return managedRoute(
			EndpointMetadata{Path: path, Method: "GET", Description: description, Parameters: parameters},
			policy,
			(*ClassificationAPIServer).handleRouterReplay,
			pluginOperationFor(config.DecisionPluginRouterReplay, "read"),
			response,
			errorResponses(errors...),
		)
	}
	return []apiRoute{
		route(apiObservabilityRoutingMemoryPath+"/sessions", "List agent sessions with their routing memory summaries, latest activity first",
			append(append([]OpenAPIParameter(nil), window...),
				queryParameter("min_turns", "Keep the sessions of at least this many user turns.", "integer"),
				queryParameter("sort", "Order by last activity (last_at, the default), turns or cost.", "string", "last_at", "turns", "cost"),
				queryParameter("limit", "Sessions per page, at most 200.", "integer"),
				queryParameter("cursor", "The next_cursor of the previous page.", "string")),
			jsonResponse[routerreplay.RoutingMemorySessionList](http.StatusOK, "Routing memory sessions"),
			http.StatusBadRequest, http.StatusNotFound, http.StatusInternalServerError, http.StatusServiceUnavailable),
		route(apiObservabilityRoutingMemoryPath+"/sessions/{ref}", "Read one session's turns, tasks and moves as the session policy saw them",
			window, jsonResponse[routerreplay.RoutingMemorySessionView](http.StatusOK, "Routing memory session"),
			http.StatusBadRequest, http.StatusNotFound, http.StatusInternalServerError, http.StatusServiceUnavailable),
		route(apiObservabilityRoutingMemoryPath+"/fleet", "Aggregate the window's sessions: stickiness, switching and answer calibration",
			append(append([]OpenAPIParameter(nil), window...),
				queryParameter("group_by", "Group switching by harness (the default) or recipe.", "string", "harness", "recipe")),
			jsonResponse[routerreplay.RoutingMemoryFleetView](http.StatusOK, "Routing memory fleet view"),
			http.StatusBadRequest, http.StatusNotFound, http.StatusInternalServerError, http.StatusServiceUnavailable),
		route(apiObservabilityRoutingMemoryPath+"/mock", "A deterministic synthetic session list, session and fleet view, for building and testing clients",
			nil, jsonResponse[routerreplay.RoutingMemoryMock](http.StatusOK, "Routing memory sample"),
			http.StatusNotFound),
	}
}
