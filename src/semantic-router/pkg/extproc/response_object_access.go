package extproc

import (
	"crypto/sha256"
	"encoding/hex"
	"strings"
	"sync"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/clientauth"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responsestore"
)

// Use the admitted name before recipe selection and provider model rewriting.
func (r *OpenAIRouter) responseCreationOrigin(ctx *RequestContext, model string) responseapi.ResponseOrigin {
	name := r.unservedRouteTarget(strings.TrimSpace(model), ctx)
	served, _ := r.clientPolicies()
	owner := responseOwner(ctx)
	if served.IsExplicit(config.ChatAPI, name) {
		return responseapi.ResponseOrigin{Entrypoint: name, Owner: owner}
	}
	return responseapi.ResponseOrigin{Model: name, Owner: owner}
}

// responseOwner is the digest a stored response records of the authenticated
// user, read only from the trusted user id header, never from the body.
func responseOwner(ctx *RequestContext) string {
	user := strings.TrimSpace(authHeaderUserID(ctx))
	if user == "" {
		return ""
	}
	sum := sha256.Sum256([]byte("vsr-response-owner\x00" + user))
	return hex.EncodeToString(sum[:16])
}

// responseReader takes the policy active once storage has supplied the origin.
// All records in a continuation are checked against that same policy.
type responseReader struct {
	policy *clientauth.Policy
	key    string
	owner  string
}

func (r *OpenAIRouter) responseReader(ctx *RequestContext) responseReader {
	_, active := r.clientPolicies()
	return responseReader{policy: active, key: clientauth.BearerToken(headerValueCI(ctx, headers.Authorization)), owner: responseOwner(ctx)}
}

// owns reports whether the reader may know the record exists: a record a
// user stored belongs to that user alone, and a record without an owner
// follows the entrypoint rules.
func (reader responseReader) owns(origin responseapi.ResponseOrigin) bool {
	return origin.Owner == "" || origin.Owner == reader.owner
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
		// Another user's record answers as an unknown id, so ids reveal nothing.
		if !reader().owns(origin) {
			return responsestore.ErrNotFound
		}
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
