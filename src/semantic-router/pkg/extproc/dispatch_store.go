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
	store := clientStore(ctx, dispatchRequest)
	if r != nil && r.Config != nil && r.Config.HasCallerBackends() {
		store = llmprotocol.Bool(false)
	}
	if sameStore(dispatchRequest.Store, store) {
		return
	}
	dispatchRequest.Store = store
	// The source bytes no longer describe the dispatch request.
	dispatchRequest.Generation++
}

// clientStore is the store the client sent, nil when it sent none: a Responses
// client's as the Router recorded it before taking it off the request,
// another client's as its request still carries it.
func clientStore(ctx *RequestContext, request *llmprotocol.Request) *bool {
	if ctx != nil && ctx.ResponseObjectState != nil {
		state := ctx.ResponseObjectState
		if !state.StoreSet {
			return nil
		}
		store := state.ShouldStore
		return &store
	}
	return request.Store
}

func sameStore(left, right *bool) bool {
	if left == nil || right == nil {
		return left == right
	}
	return *left == *right
}
