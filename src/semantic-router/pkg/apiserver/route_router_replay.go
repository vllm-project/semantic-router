//go:build !windows

package apiserver

import (
	"encoding/json"
	"fmt"
	"net/http"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/redaction"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerruntime"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/shadowdataset"
)

func apiRouterReplayRoutes() []apiRoute {
	policy := routePolicy{Permission: PermReplayRead, Sensitivity: SensitivityReplay}
	return []apiRoute{
		managedRoute(
			EndpointMetadata{
				Path:        apiObservabilityReplaysPath,
				Method:      "GET",
				Description: "List Router Replay records",
				Parameters:  routerReplayListParameters(),
			},
			policy,
			(*ClassificationAPIServer).handleRouterReplay,
			pluginOperationFor(config.DecisionPluginRouterReplay, "read"),
			jsonResponse[routerreplay.ListResponse](http.StatusOK, "Successful replay response"),
			errorResponses(http.StatusBadRequest, http.StatusNotFound, http.StatusInternalServerError, http.StatusServiceUnavailable),
		),
		managedRoute(
			EndpointMetadata{
				Path:        apiObservabilityReplaysPath + "/aggregate",
				Method:      "GET",
				Description: "Aggregate Router Replay routing and cost metadata",
				Parameters:  routerReplayAggregateParameters(),
			},
			policy,
			(*ClassificationAPIServer).handleRouterReplay,
			pluginOperationFor(config.DecisionPluginRouterReplay, "read"),
			jsonResponse[routerreplay.AggregateResponse](http.StatusOK, "Successful replay response"),
			errorResponses(http.StatusBadRequest, http.StatusNotFound, http.StatusInternalServerError, http.StatusServiceUnavailable),
		),
		managedRoute(
			EndpointMetadata{
				Path:        apiObservabilityReplaysPath + "/trajectory",
				Method:      "GET",
				Description: "Build a recipe-scoped session trajectory with each recorded routing result",
				Parameters: []OpenAPIParameter{
					requiredQueryParameter("session_id", "Logical session whose tool trajectory should be returned.", "string"),
					queryParameter("recipe", "Exact recipe scope; an empty value selects legacy unscoped records. Required when the session ID occurs in multiple recipes.", "string"),
				},
			},
			policy,
			(*ClassificationAPIServer).handleRouterReplay,
			pluginOperationFor(config.DecisionPluginRouterReplay, "read"),
			jsonResponse[routerreplay.TrajectoryResponse](http.StatusOK, "Successful replay response"),
			errorResponses(http.StatusBadRequest, http.StatusNotFound, http.StatusInternalServerError, http.StatusServiceUnavailable),
		),
		managedRoute(
			EndpointMetadata{
				Path:        apiObservabilityReplaysPath + "/runs",
				Method:      "GET",
				Description: "List agent runs, one summary per session over the filtered records, latest activity first",
				Parameters:  routerReplayRunListParameters(),
			},
			policy,
			(*ClassificationAPIServer).handleRouterReplay,
			pluginOperationFor(config.DecisionPluginRouterReplay, "read"),
			jsonResponse[routerreplay.RunListResponse](http.StatusOK, "Successful replay response"),
			errorResponses(http.StatusBadRequest, http.StatusNotFound, http.StatusInternalServerError, http.StatusServiceUnavailable),
		),
		managedRoute(
			EndpointMetadata{
				Path:        apiObservabilityReplaysPath + "/run",
				Method:      "GET",
				Description: "Read one agent run as a tree: its agents and their calls in time order, with each call's route, cost and outcome",
				Parameters: []OpenAPIParameter{
					requiredQueryParameter("session_id", "Session whose agent run should be returned, across recipes.", "string"),
				},
			},
			policy,
			(*ClassificationAPIServer).handleRouterReplay,
			pluginOperationFor(config.DecisionPluginRouterReplay, "read"),
			jsonResponse[routerreplay.RunResponse](http.StatusOK, "Successful replay response"),
			errorResponses(http.StatusBadRequest, http.StatusNotFound, http.StatusInternalServerError, http.StatusServiceUnavailable),
		),
		managedRoute(
			EndpointMetadata{
				Path:        apiObservabilityReplaysPath + "/models",
				Method:      "GET",
				Description: "List the configured models, each with the label Insights shows for it: its catalog display name, else its provider model id, else its configured name where two models would read alike",
			},
			policy,
			(*ClassificationAPIServer).handleRouterReplay,
			pluginOperationFor(config.DecisionPluginRouterReplay, "read"),
			jsonResponse[routerreplay.ModelListResponse](http.StatusOK, "Successful replay response"),
			errorResponses(http.StatusNotFound, http.StatusInternalServerError, http.StatusServiceUnavailable),
		),
		managedRoute(
			EndpointMetadata{
				Path:        apiObservabilityReplaysPath + "/dataset",
				Method:      "GET",
				Description: "Export a shadow comparison dataset manifest built from the selected Router Replay records",
				Parameters:  routerReplayDatasetParameters(),
			},
			policy,
			(*ClassificationAPIServer).handleRouterReplay,
			pluginOperationFor(config.DecisionPluginRouterReplay, "read"),
			jsonResponse[shadowdataset.Manifest](http.StatusOK, "Shadow comparison dataset manifest"),
			errorResponses(http.StatusBadRequest, http.StatusNotFound, http.StatusInternalServerError, http.StatusServiceUnavailable),
		),
		// Judge tasks carry captured prompt and answer text, so the route asks
		// for replay.detail up front rather than serving a redacted task a
		// judge could not use.
		managedRoute(
			EndpointMetadata{
				Path:        apiObservabilityReplaysPath + "/dataset/judge-tasks",
				Method:      "GET",
				Description: "Build blinded pairwise judge tasks over the shadow comparison dataset",
				Parameters: append(routerReplayDatasetParameters(),
					requiredQueryParameter("blinding_key", "Secret that derives the opaque arm labels. Keep it from the judge, since it maps each label back to a model.", "string")),
			},
			routePolicy{Permission: PermReplayDetail, Sensitivity: SensitivityReplay},
			(*ClassificationAPIServer).handleRouterReplay,
			pluginOperationFor(config.DecisionPluginRouterReplay, "read"),
			jsonResponse[shadowdataset.JudgeTaskSet](http.StatusOK, "Blinded judge tasks"),
			errorResponses(http.StatusBadRequest, http.StatusNotFound, http.StatusInternalServerError, http.StatusServiceUnavailable),
		),
		managedRoute(
			EndpointMetadata{Path: apiObservabilityReplaysPath + "/{id}", Method: "GET", Description: "Read one Router Replay record"},
			policy,
			(*ClassificationAPIServer).handleRouterReplay,
			pluginOperationFor(config.DecisionPluginRouterReplay, "read"),
			jsonResponse[routerreplay.RoutingRecord](http.StatusOK, "Successful replay response"),
			errorResponses(http.StatusBadRequest, http.StatusNotFound, http.StatusInternalServerError, http.StatusServiceUnavailable),
		),
	}
}

func routerReplayFilterParameters() []OpenAPIParameter {
	return []OpenAPIParameter{
		queryParameter("search", "Case-insensitive text search across replay records.", "string"),
		queryParameter("recipe", "Filter by recipe name.", "string"),
		queryParameter("decision", "Filter by decision name.", "string"),
		queryParameter("model", "Filter by selected model.", "string"),
		queryParameter("session_id", "Filter by logical session identifier.", "string"),
		queryParameter("has_session", "With true, keep only the records that belong to a session, as the agent runs hold them.", "boolean"),
		queryParameter("turn_id", "Filter by agent turn: the requests a Codex turn sent and the ones it started, such as its approval reviews, matched on turn_id or parent_turn_id.", "string"),
		queryParameter("harness", "Keep the records of these harnesses, comma-separated: claude_code, codex, opencode, deepseek_harness, cursor, openclaw, antigravity, and api_client for the records no harness sent.", "string"),
		queryParameter("since", "Keep the records at or after this RFC 3339 timestamp, such as 2026-11-15T15:00:00Z; send an offset's + as %2B.", "string"),
		queryParameter("cache_status", "Filter by response-cache outcome.", "string", "all", "cached", "streamed"),
		queryParameter("request_kind", "Filter by request kind; codex_approval_review selects Codex approval reviews.", "string", "all", "codex_approval_review"),
		queryParameter("review_status", "Filter approval reviews by status.", "string", "all", "pending", "completed", "tool_call", "invalid", "failed", "cancelled"),
		queryParameter("review_outcome", "Filter completed approval reviews by verdict.", "string", "all", "allow", "deny"),
		queryParameter("review_risk", "Filter completed approval reviews by reported risk.", "string", "all", "low", "medium", "high", "critical"),
	}
}

func routerReplayAggregateParameters() []OpenAPIParameter {
	return append(routerReplayFilterParameters(),
		queryParameter("interval", "With since, also return traffic: the records in contiguous intervals of this length from since to now, such as 5m or 1h; at least 1m and at most 1000 intervals.", "string"),
	)
}

func routerReplayDatasetParameters() []OpenAPIParameter {
	parameters := routerReplayFilterParameters()
	return append(parameters,
		requiredQueryParameter("seed", "Seed that fixes split assignment; the same records under the same seed reproduce the same manifest.", "string"),
		requiredQueryParameter("split", "Repeatable split written as name:weight, for example train:8.", "string"),
		queryParameter("balance_by", "Group a balance cap applies to. Requires balance_max.", "string", "recipe", "decision", "primary_model"),
		queryParameter("balance_max", "Most examples one group may contribute. Requires balance_by.", "integer"),
	)
}

func routerReplayListParameters() []OpenAPIParameter {
	parameters := routerReplayFilterParameters()
	return append(parameters,
		queryParameter("limit", "Maximum records; defaults to 20 and is capped at 100.", "integer"),
		queryParameter("offset", "Zero-based result offset.", "integer"),
		queryParameter("showDetails", "Include full replay details when the principal has replay_detail permission.", "boolean"),
	)
}

// routerReplayRunListParameters are the filters with since read as a window:
// the list comes from the window's last scan, refreshed in the background.
func routerReplayRunListParameters() []OpenAPIParameter {
	parameters := routerReplayFilterParameters()
	for index, parameter := range parameters {
		if parameter.Name == "since" {
			parameters[index] = queryParameter("since", "Summarize the records of a window back from now (24h, 90m, 7d, up to the retention) or back to an RFC 3339 time, to the minute; defaults to 24h. The answer's since and refreshed_at say which scan it comes from.", "string")
		}
	}
	return append(parameters,
		queryParameter("limit", "Maximum runs; defaults to 20 and is capped at 100.", "integer"),
		queryParameter("offset", "Zero-based result offset.", "integer"),
	)
}

func (s *ClassificationAPIServer) handleRouterReplay(w http.ResponseWriter, r *http.Request) {
	runtime, release := s.currentReplayRuntime()
	defer release()
	if runtime == nil {
		s.writeReplayUnavailableResponse(w)
		return
	}

	requestTarget := r.URL.Path
	if r.URL.RawQuery != "" {
		requestTarget += "?" + r.URL.RawQuery
	}
	response, handled := runtime.HandleReplayRequest(r.Context(), r.Method, requestTarget)
	if !handled {
		s.writeErrorResponse(w, http.StatusNotFound, "REPLAY_UNAVAILABLE", "router replay is disabled or unavailable")
		return
	}

	body := response.Body
	if !s.canViewReplayDetails(r) {
		redacted, _, err := redaction.RedactResponseBody(body)
		if err != nil {
			s.writeErrorResponse(w, http.StatusInternalServerError, "REPLAY_REDACTION_ERROR", "router replay response could not be safely redacted")
			return
		}
		body = redacted
	}

	statusCode := response.StatusCode
	if statusCode < 100 || statusCode > 599 {
		s.writeErrorResponse(w, http.StatusInternalServerError, "REPLAY_INVALID_STATUS", "Internal server error")
		return
	}
	if statusCode >= 400 {
		var payload struct {
			Error struct {
				Message string `json:"message"`
			} `json:"error"`
		}
		message := http.StatusText(statusCode)
		if json.Unmarshal(body, &payload) == nil && payload.Error.Message != "" {
			message = payload.Error.Message
		}
		s.writeErrorResponse(w, statusCode, fmt.Sprintf("REPLAY_HTTP_%d", statusCode), message)
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set(headers.XContentTypeOptions, "nosniff")
	w.WriteHeader(statusCode)
	_, _ = w.Write(body)
}

func (s *ClassificationAPIServer) currentReplayRuntime() (routerruntime.ReplayRuntime, func()) {
	if s == nil || s.runtimeRegistry == nil {
		return nil, func() {}
	}
	return s.runtimeRegistry.AcquireReplayRuntime()
}

// writeReplayUnavailableResponse distinguishes the startup window, where the
// serving configuration opens a Replay recorder but no router generation has
// published a runtime yet, from Replay being disabled. A client can retry a
// 503 but a 404 means the feature is off and no retry will help. The stores
// are the ones the Router opens recorders for, so a config that turns Replay
// off in the default recipe alone is not left waiting for a runtime.
func (s *ClassificationAPIServer) writeReplayUnavailableResponse(w http.ResponseWriter) {
	cfg := s.servingConfig()
	if cfg == nil {
		cfg = s.currentConfig()
	}
	if cfg != nil && len(cfg.RouterReplayMemoryStores()) > 0 {
		w.Header().Set("Retry-After", "1")
		s.writeErrorResponse(w, http.StatusServiceUnavailable, "REPLAY_STARTING", "router replay is starting; retry shortly")
		return
	}
	s.writeErrorResponse(w, http.StatusNotFound, "REPLAY_UNAVAILABLE", "router replay is disabled or unavailable")
}

func (s *ClassificationAPIServer) canViewReplayDetails(r *http.Request) bool {
	if r == nil {
		return false
	}
	principal, ok := managementPrincipalFromContext(r.Context())
	if !ok {
		return false
	}
	roles := s.managementAuthPolicy().Roles
	return principal.hasPermission(PermReplayDetail, roles)
}
