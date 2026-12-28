package routerreplay

import "github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"

// UpstreamAttribution names the backend whose reply answered a record and
// what the reply said about who answered.
type UpstreamAttribution = store.UpstreamAttribution

// ReportedIdentity is what a reply said about who answered it.
type ReportedIdentity = store.ReportedIdentity

// UpdateUpstreamAttribution records the call that answered a record, in its
// route diagnostics.
func (r *Recorder) UpdateUpstreamAttribution(id string, upstream UpstreamAttribution) error {
	ctx, cancel := r.replayOperationContext()
	defer cancel()
	return r.storage.UpdateUpstreamAttribution(ctx, id, upstream)
}
