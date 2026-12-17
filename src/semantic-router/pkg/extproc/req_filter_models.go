package extproc

import (
	"net/url"
	"slices"
	"time"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/publicmodels"
)

type (
	OpenAIModel     = publicmodels.OpenAIModel
	OpenAIModelList = publicmodels.OpenAIModelList
)

// handleModelsRequest handles GET /v1/models requests and returns a direct response
// Whether to include configured models is controlled by the config's ListBackendModels setting (default: false)
// A listener restricted to some models lists only those of them the catalog has.
func (r *OpenAIRouter) handleModelsRequest(path string, ctx *RequestContext) *ext_proc.ProcessingResponse {
	served, active := r.clientPolicies()
	resp := publicmodels.NewClientOpenAIModelList(r.Config, time.Now().Unix(), served, active, headerValueCI(ctx, headers.Authorization))
	if ctx.ListenerModels != nil {
		resp.Data = slices.DeleteFunc(resp.Data, func(model OpenAIModel) bool {
			return !ctx.ListenerModels.Allows(model.ID)
		})
	}
	var body any = resp
	if asksCodexCatalog(path) {
		body = codexModelCatalog{OpenAIModelList: resp, Models: []struct{}{}}
	}
	response := r.createJSONResponse(200, body)
	appendImmediateResponseHeader(response, "cache-control", "no-store")
	return response
}

// codexModelCatalog answers the list Codex asks for on a ChatGPT login,
// GET /v1/models?client_version=...: Codex reads models in its own catalog
// form, which the Router does not publish, so the catalog is empty and Codex
// keeps its default metadata instead of logging that it cannot read the list.
type codexModelCatalog struct {
	OpenAIModelList
	Models []struct{} `json:"models"`
}

func asksCodexCatalog(path string) bool {
	parsed, err := url.Parse(path)
	return err == nil && parsed.Query().Has("client_version")
}
