package router

import (
	"net/http"

	"github.com/vllm-project/semantic-router/dashboard/backend/auth"
	"github.com/vllm-project/semantic-router/dashboard/backend/handlers"
)

func srBenchRouteContracts() []auth.RouteContract {
	const base = handlers.SRBenchAPIPath
	read := func(path string) auth.RouteContract {
		return auth.ProtectedRoute(base+path, auth.PermEvalRead, auth.SensitivitySensitive, auth.ResourceOwnerEvaluation, http.MethodGet)
	}
	write := func(path, action string) auth.RouteContract {
		return auth.ProtectedMutationRoute(base+path, auth.PermEvalWrite, action, auth.SensitivitySensitive, auth.ResourceOwnerEvaluation, 8<<20, http.MethodPost)
	}
	contracts := []auth.RouteContract{read("")}
	for _, path := range []string{
		"/health", "/catalog", "/datasets", "/datasets/selection", "/targets",
		"/comparison-options", "/dataset-preparations/options",
		"/datasets/{id}", "/dataset-preparations/{id}",
		"/runs/{id}", "/runs/{id}/report",
	} {
		contracts = append(contracts, read(path))
	}
	contracts = append(contracts,
		read("/workloads/status"),
		read("/workloads/targets"),
		read("/workloads/projects/{id}/runs/{runID}").Requiring(auth.PermRequestContentRead),
		read("/workloads/projects/{id}/runs/{runID}/overview"),
		read("/workloads/projects/{id}/iterations"),
		auth.Route(base+"/workloads/projects/{id}/runs/{runID}/review/{ordinal}",
			auth.ReadPolicy(http.MethodGet, auth.PermEvalRead, auth.SensitivitySensitive, auth.ResourceOwnerEvaluation),
			auth.MutationPolicy(http.MethodPost, auth.PermEvalWrite, "srbench.workload.review.submit", auth.SensitivitySensitive, auth.ResourceOwnerEvaluation, 8<<20)).Requiring(auth.PermRequestContentRead),
		write("/workloads/projects/{id}/plans", "srbench.workload.plan.create"),
		auth.ProtectedMutationRoute(base+"/workloads/projects/{id}/runs/{runID}/cancel",
			auth.PermEvalRun, "srbench.workload.run.cancel", auth.SensitivitySensitive, auth.ResourceOwnerEvaluation, 8<<20, http.MethodPost),
		read("/workloads/projects/{id}/traces").Requiring(auth.PermRequestContentRead),
		write("/workloads/projects/{id}/rotate-token", "srbench.workload.token.rotate"),
		write("/workloads/projects/{id}/retention", "srbench.workload.retention.set"),
		write("/workloads/projects/{id}/delete", "srbench.workload.project.delete"),
		read("/workloads/projects/{id}/datasets/{datasetID}").Requiring(auth.PermRequestContentRead),
		write("/workloads/projects/{id}/imports/preview", "srbench.workload.import.preview"),
		auth.Route(base+"/workloads/projects/{id}/datasets",
			auth.ReadPolicy(http.MethodGet, auth.PermEvalRead, auth.SensitivitySensitive, auth.ResourceOwnerEvaluation),
			auth.MutationPolicy(http.MethodPost, auth.PermEvalWrite, "srbench.workload.dataset.create", auth.SensitivitySensitive, auth.ResourceOwnerEvaluation, 8<<20)),
		auth.Route(base+"/workloads/projects",
			auth.ReadPolicy(http.MethodGet, auth.PermEvalRead, auth.SensitivitySensitive, auth.ResourceOwnerEvaluation),
			auth.MutationPolicy(http.MethodPost, auth.PermEvalWrite, "srbench.workload.project.create", auth.SensitivitySensitive, auth.ResourceOwnerEvaluation, 8<<20)),
		read("/workloads/projects/{id}/runs/{runID}/report").Requiring(auth.PermRequestContentRead),
	)
	// Cases, calls and results quote prompts and answers, and a dataset can be
	// built from recorded traffic.
	for _, path := range []string{
		"/replay-options", "/datasets/{id}/cases", "/runs/{id}/results", "/runs/{id}/events",
		"/runs/{id}/calls", "/runs/{id}/calls/{callID}",
	} {
		contracts = append(contracts, read(path).Requiring(auth.PermRequestContentRead))
	}
	for _, path := range []string{"/plans", "/replays", "/datasets/compose"} {
		contracts = append(contracts, write(path, "srbench.write"))
	}
	compare := auth.ReadPolicy(http.MethodPost, auth.PermEvalRead, auth.SensitivitySensitive, auth.ResourceOwnerEvaluation)
	compare.MaxBodyBytes = 8 << 20
	contracts = append(contracts, auth.Route(base+"/comparisons", compare).Requiring(auth.PermRequestContentRead))
	for _, path := range []string{"/runs", "/experiments/{id}/runs", "/workloads/projects/{id}/runs"} {
		create := auth.MutationPolicy(http.MethodPost, auth.PermEvalWrite, "srbench.run.create", auth.SensitivitySensitive, auth.ResourceOwnerEvaluation, 8<<20)
		create.AdditionalPermissions = []string{auth.PermEvalRun}
		contracts = append(contracts, auth.Route(base+path,
			auth.ReadPolicy(http.MethodGet, auth.PermEvalRead, auth.SensitivitySensitive, auth.ResourceOwnerEvaluation), create))
	}
	for _, path := range []string{"/experiments", "/dataset-preparations"} {
		contracts = append(contracts, auth.Route(base+path,
			auth.ReadPolicy(http.MethodGet, auth.PermEvalRead, auth.SensitivitySensitive, auth.ResourceOwnerEvaluation),
			auth.MutationPolicy(http.MethodPost, auth.PermEvalWrite, "srbench.create", auth.SensitivitySensitive, auth.ResourceOwnerEvaluation, 8<<20)))
	}
	contracts = append(contracts, auth.Route(base+"/experiments/{id}",
		auth.ReadPolicy(http.MethodGet, auth.PermEvalRead, auth.SensitivitySensitive, auth.ResourceOwnerEvaluation),
		auth.MutationPolicy(http.MethodDelete, auth.PermEvalWrite, "srbench.experiment.delete", auth.SensitivitySensitive, auth.ResourceOwnerEvaluation, 8<<20)))
	for _, action := range []string{"cancel", "regrade", "export", "recover-plan", "recover", "reconcile-usage", "candidate-plan"} {
		policy := auth.MutationPolicy(http.MethodPost, auth.PermEvalWrite, "srbench.run."+action, auth.SensitivitySensitive, auth.ResourceOwnerEvaluation, 8<<20)
		if action == "cancel" {
			policy.Permission = auth.PermEvalRun
		}
		if action == "recover" {
			policy.AdditionalPermissions = []string{auth.PermEvalRun}
		}
		contracts = append(contracts, auth.Route(base+"/runs/{id}/"+action, policy))
	}
	return contracts
}
