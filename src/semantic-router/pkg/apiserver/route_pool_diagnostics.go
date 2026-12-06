//go:build !windows

package apiserver

import (
	"errors"
	"net/http"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/pooldiagnostics"
)

type PoolDiagnosticRequest struct {
	Recipe   string                  `json:"recipe"`
	Decision string                  `json:"decision"`
	Profile  pooldiagnostics.Profile `json:"profile"`
}
type PoolDiagnosticResponse struct {
	ConfigVersion uint64                  `json:"config_version"`
	ConfigHash    string                  `json:"config_hash"`
	Report        *pooldiagnostics.Report `json:"report"`
}

func apiPoolDiagnosticRoutes() []apiRoute {
	return []apiRoute{managedRoute(
		EndpointMetadata{Path: apiDiagnosticsPath + "/model-pools", Method: http.MethodPost, Description: "Explain declared pool roles and evidence gaps without changing routing"},
		routePolicy{Permission: PermConfigRead, Sensitivity: SensitivityConfig},
		(*ClassificationAPIServer).handlePoolDiagnostics,
		strictJSONBodyFor[PoolDiagnosticRequest](), jsonResponse[PoolDiagnosticResponse](http.StatusOK, "Pool roles at a fixed reference profile"), errorResponses(400, 404, 503, 500),
	)}
}

func (s *ClassificationAPIServer) handlePoolDiagnostics(w http.ResponseWriter, r *http.Request) {
	var request PoolDiagnosticRequest
	if err := s.parseStrictJSONRequest(r, &request); err != nil {
		s.writeJSONRequestError(w, err)
		return
	}
	if request.Recipe == "" || request.Decision == "" {
		s.writeErrorResponse(w, 400, "INVALID_POOL_SCOPE", "recipe and decision are required")
		return
	}
	if err := request.Profile.Validate(); err != nil {
		s.writeErrorResponse(w, 400, "INVALID_REFERENCE_PROFILE", err.Error())
		return
	}
	snapshot, release, ok := s.runtimeRegistry.AcquireConfigSnapshot()
	if !ok {
		s.writeErrorResponse(w, 503, "CONFIG_SNAPSHOT_UNAVAILABLE", "A published configuration snapshot is required")
		return
	}
	defer release()
	report, err := pooldiagnostics.Build(snapshot.Config(), request.Recipe, request.Decision, request.Profile)
	if errors.Is(err, pooldiagnostics.ErrScope) {
		s.writeErrorResponse(w, 404, "POOL_NOT_FOUND", "No decision exists in the selected recipe")
		return
	}
	if err != nil {
		s.writeErrorResponse(w, 400, "INVALID_POOL", err.Error())
		return
	}
	s.writeJSONResponse(w, 200, PoolDiagnosticResponse{ConfigVersion: snapshot.Version(), ConfigHash: snapshot.Hash(), Report: report})
}
