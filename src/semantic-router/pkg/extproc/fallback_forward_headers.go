package extproc

import (
	"maps"
	"net/http"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// messagesFeatureHeaders say which version of Anthropic's API a request speaks
// and which beta features its body uses, such as thinking.block_binding. The
// API refuses a body with a feature its headers don't name.
var messagesFeatureHeaders = []string{"anthropic-version", "anthropic-beta"}

// fallbackRequestHeaders are the headers of a call the Router makes itself for
// a client's request, such as a fallback attempt, besides its credential, which
// the connector sets last: the backend's static headers, a Messages client's
// feature headers for a Messages backend that sets none, and the client's value
// of each header the policy forwards laid over them.
func fallbackRequestHeaders(ctx *RequestContext, dispatch *providerDispatch, orch *fallback.Orchestrator) map[string]string {
	out := make(map[string]string)
	if dispatch.profile != nil {
		maps.Copy(out, dispatch.profile.ExtraHeaders)
	}
	if ctx != nil && ctx.SourceFormat == llmprotocol.AnthropicMessagesV1 && dispatch.targetFormat == llmprotocol.AnthropicMessagesV1 {
		static := make(http.Header, len(out))
		for name, value := range out {
			static.Set(name, value)
		}
		for _, name := range messagesFeatureHeaders {
			if value := headerValueCI(ctx, name); value != "" && static.Get(name) == "" {
				out[name] = value
			}
		}
	}
	for _, name := range forwardedFallbackHeaders(ctx, orch) {
		for static := range out {
			if strings.EqualFold(static, name) {
				delete(out, static)
			}
		}
		out[name] = headerValueCI(ctx, name)
	}
	if needsMessageEffortBeta(dispatch) {
		betas := http.CanonicalHeaderKey(messagesFeatureHeaders[1])
		for name, value := range out {
			if http.CanonicalHeaderKey(name) == betas {
				out[name] = withMessageEffortBeta(value)
				return out
			}
		}
		out[messagesFeatureHeaders[1]] = messageEffortBeta
	}
	return out
}

// forwardedFallbackHeaders names, in lower case and in the policy's order,
// the client headers a fallback attempt the Router sends itself copies: each
// header in the policy's forward_request_headers that the client sent.
func forwardedFallbackHeaders(ctx *RequestContext, orch *fallback.Orchestrator) []string {
	if orch == nil {
		return nil
	}
	var names []string
	for _, listed := range orch.Policy().ForwardRequestHeaders {
		name := strings.ToLower(strings.TrimSpace(listed))
		if headerValueCI(ctx, name) != "" {
			names = append(names, name)
		}
	}
	return names
}
