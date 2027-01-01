package extproc

import "github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"

// requestClientStore sends a Responses backend the store its client sent, as
// it sent it, and none when it sent none. The Router keeps the response object
// itself and takes store off a Responses client's request, so it puts the
// client's value back here; a backend of another format, where store means
// another thing or nothing, gets none. On a person's login it is always
// store: false, which ChatGPT's Codex backend requires. Every backend of a
// configuration with a caller backend is one.
func (r *OpenAIRouter) requestClientStore(ctx *RequestContext, format llmprotocol.WireFormat, dispatchRequest *llmprotocol.Request) {
	if format != llmprotocol.OpenAIResponsesV1 || dispatchRequest == nil {
		return
	}
	store := r.backendStore(ctx, dispatchRequest)
	if sameStore(dispatchRequest.Store, store) {
		return
	}
	dispatchRequest.Store = store
	// The source bytes no longer describe the dispatch request.
	dispatchRequest.Generation++
}

// backendStore is the store a Responses backend gets, nil for none: a Responses
// client's as the Router recorded it before taking it off the request, another
// client's, and a shadow's, as the request carries it.
func (r *OpenAIRouter) backendStore(ctx *RequestContext, request *llmprotocol.Request) *bool {
	switch {
	case r != nil && r.Config != nil && r.Config.HasCallerBackends():
		return llmprotocol.Bool(false)
	case request.Store == nil && ctx != nil && ctx.ResponseObjectState != nil && ctx.ResponseObjectState.StoreSet:
		return llmprotocol.Bool(ctx.ResponseObjectState.ShouldStore)
	}
	return request.Store
}

// storesItems reports whether a Responses backend keeps the items of a request
// for a later one to name: those of a Responses client, unless it says otherwise.
// Any other client has its whole conversation in every request.
func (r *OpenAIRouter) storesItems(ctx *RequestContext, request *llmprotocol.Request) bool {
	store := r.backendStore(ctx, request)
	return request.Trusted.SourceFormat == llmprotocol.OpenAIResponsesV1 && (store == nil || *store)
}

func sameStore(left, right *bool) bool {
	if left == nil || right == nil {
		return left == right
	}
	return *left == *right
}
