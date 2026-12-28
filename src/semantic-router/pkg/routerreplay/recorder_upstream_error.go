package routerreplay

import "github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"

// UpstreamError is what a record keeps of the upstream error reply its
// request got, without the reply's text.
type UpstreamError = store.UpstreamError

// UpdateUpstreamError records the upstream error reply of a record, in its
// route diagnostics.
func (r *Recorder) UpdateUpstreamError(id string, upstreamError UpstreamError) error {
	ctx, cancel := r.replayOperationContext()
	defer cancel()
	return r.storage.UpdateUpstreamError(ctx, id, upstreamError)
}
