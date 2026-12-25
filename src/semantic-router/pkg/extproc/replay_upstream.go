package extproc

import (
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
)

// dispatchUpstream is the backend a provider dispatch sends its request to,
// as the Router's configuration names it: the backend, the provider it is
// configured as, and the model the Router asks it for. A model's several
// backends share the provider and model, but Envoy picks the one that
// answers, so none of them is named.
func dispatchUpstream(dispatch *providerDispatch) routerreplay.UpstreamAttribution {
	if dispatch == nil || dispatch.backendName == "" {
		return routerreplay.UpstreamAttribution{}
	}
	upstream := routerreplay.UpstreamAttribution{Model: dispatch.upstreamModel}
	if !dispatch.backendPooled {
		upstream.Backend = dispatch.backendName
	}
	if dispatch.profile != nil {
		// A provider type the catalog does not know is left out.
		upstream.Provider, _ = dispatch.profile.ProviderType()
	}
	return upstream
}

// recordReplayUpstream records in Replay the backend whose answer the request
// read and what the answer said about who answered. A reply that carries an
// error, or none, is no answer and names nobody. A Looper answer spans several
// calls, so its record names none of them; each hop is a request of its own,
// whose record names the backend that answered it.
func (r *OpenAIRouter) recordReplayUpstream(ctx *RequestContext, answer *llmprotocol.Response) {
	if ctx == nil || answer == nil || answer.Error != nil ||
		ctx.replayUpstream == (routerreplay.UpstreamAttribution{}) || ctx.LooperStreamingActive {
		return
	}
	recorder := r.responseGuardReplayRecorder(ctx)
	if recorder == nil {
		return
	}
	upstream := ctx.replayUpstream
	upstream.Reported = routerreplay.ReportedIdentity{Model: answer.Reported.Model, Provider: answer.Reported.Provider}
	if err := recorder.UpdateUpstreamAttribution(ctx.RouterReplayID, upstream); err != nil {
		logging.ComponentErrorEvent("extproc", "router_replay_upstream_update_failed", map[string]interface{}{
			"request_id": ctx.RequestID,
			"replay_id":  ctx.RouterReplayID,
			"error":      err.Error(),
		})
	}
}
