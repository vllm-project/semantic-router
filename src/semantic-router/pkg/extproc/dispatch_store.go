package extproc

import "github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"

// requestUnstored sends a Responses backend store: false, so that it keeps no
// copy of the call: the Router keeps the conversation itself, in its own
// response store and in the history each call carries. A client that sets
// store: true itself gets it passed through, except on a person's login,
// where ChatGPT's Codex backend refuses a request that does not say
// store: false. Every backend of a configuration with a caller backend is one.
func (r *OpenAIRouter) requestUnstored(ctx *RequestContext, format llmprotocol.WireFormat, dispatchRequest *llmprotocol.Request) {
	if format != llmprotocol.OpenAIResponsesV1 || dispatchRequest == nil {
		return
	}
	stored := clientAskedForStorage(ctx, dispatchRequest) && (r == nil || r.Config == nil || !r.Config.HasCallerBackends())
	if dispatchRequest.Store != nil && *dispatchRequest.Store == stored {
		return
	}
	dispatchRequest.Store = &stored
	// The source bytes no longer describe the dispatch request.
	dispatchRequest.Generation++
}

// clientAskedForStorage reports whether the client set store: true itself. A
// Responses client's store is the Router's to keep, recorded before the
// request reaches a backend; another client's is still on the request.
func clientAskedForStorage(ctx *RequestContext, request *llmprotocol.Request) bool {
	if ctx != nil && ctx.ResponseObjectState != nil {
		return ctx.ResponseObjectState.StoreSet && ctx.ResponseObjectState.ShouldStore
	}
	return request.Store != nil && *request.Store
}
