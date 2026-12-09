package extproc

import (
	"strings"
	"sync"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/clientauth"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
)

// Use the admitted name before recipe selection and provider model rewriting.
func (r *OpenAIRouter) responseCreationOrigin(ctx *RequestContext, model string) responseapi.ResponseOrigin {
	name := r.unservedRouteTarget(strings.TrimSpace(model), ctx)
	served, _ := r.clientPolicies()
	if served.IsExplicit(config.ChatAPI, name) {
		return responseapi.ResponseOrigin{Entrypoint: name}
	}
	return responseapi.ResponseOrigin{Model: name}
}

// responseReader takes the policy active once storage has supplied the origin.
// All records in a continuation are checked against that same policy.
type responseReader struct {
	policy *clientauth.Policy
	key    string
}

func (r *OpenAIRouter) responseReader(ctx *RequestContext) responseReader {
	_, active := r.clientPolicies()
	return responseReader{policy: active, key: clientauth.BearerToken(headerValueCI(ctx, headers.Authorization))}
}

func (reader responseReader) allows(origin responseapi.ResponseOrigin) bool {
	switch {
	case origin.Entrypoint != "":
		return origin.Model == "" && reader.policy.IsExplicit(config.ChatAPI, origin.Entrypoint) &&
			reader.policy.Authorize(config.ChatAPI, origin.Entrypoint, reader.key)
	case origin.Model != "":
		return true
	default:
		return !reader.policy.AnyRequired()
	}
}

func (r *OpenAIRouter) authorizeResponseChain(ctx *RequestContext, destination responseapi.ResponseOrigin) func(responseapi.ResponseOrigin) error {
	reader := sync.OnceValue(func() responseReader { return r.responseReader(ctx) })
	return func(origin responseapi.ResponseOrigin) error {
		// A legacy record has no reliable creation name. Its model may be the
		// selected backend, so only the legacy access rule applies.
		if !reader().allows(origin) {
			return responseAccessDenied()
		}
		if origin.Entrypoint != "" && origin.Entrypoint != destination.Entrypoint {
			return responseAccessDenied()
		}
		if origin.Model != "" && origin.Model != destination.Model && origin.Model != destination.Entrypoint {
			return responseAccessDenied()
		}
		return nil
	}
}

func responseAccessDenied() *llmprotocol.ProtocolError {
	return llmprotocol.NewError(llmprotocol.ErrorAuthentication, "response_access_denied", "Access to the stored response is denied.", nil)
}
