package extproc

import (
	"fmt"
	"net/http"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"

	modelcatalog "github.com/vllm-project/semantic-router/src/semantic-router/pkg/catalog"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// routingFailure is why the Router could not route a request, as its client
// sees it: the HTTP status, and a stable code and short message in the
// client's error envelope. The Router's own reason, with the request details,
// goes only to its log, under the request id.
type routingFailure struct {
	status   int
	category llmprotocol.ErrorCategory
	code     string
	message  string
	// param names the request field at fault, as OpenAI's error does.
	param string
}

// These are the only routing failures a client can see, and the Router API
// reference documents every one. A candidate-budget rejection keeps the code
// and message of its selection.RequestBudgetError; for its length, a Messages
// client reads "prompt is too long: " before the message.
var (
	routingFailureNoRoute = routingFailure{
		status: http.StatusBadRequest, category: llmprotocol.ErrorInvalidRequest,
		code: "no_route", message: "no route matched the request",
	}
	// A refusal on the Router's count names the window and the count
	// instead (contextLengthFailure).
	routingFailureContextLength = routingFailure{
		status: http.StatusBadRequest, category: llmprotocol.ErrorInvalidRequest,
		code: "context_length_exceeded", message: "the request exceeds the context window of the models that can serve it",
		param: "messages",
	}
	routingFailureDecisionUnresolved = routingFailure{
		status: http.StatusServiceUnavailable, category: llmprotocol.ErrorInternal,
		code: "decision_unresolved", message: "the routing decision could not be resolved",
	}
	routingFailureNoEligibleModel = routingFailure{
		status: http.StatusServiceUnavailable, category: llmprotocol.ErrorInternal,
		code: "no_eligible_model", message: "no model is eligible to serve the request",
	}
	routingFailureToolSelection = routingFailure{
		status: http.StatusServiceUnavailable, category: llmprotocol.ErrorInternal,
		code: "tool_selection_failed", message: "the tools for the request could not be selected",
	}
	routingFailureImageRouteRequired = routingFailure{
		status: http.StatusBadRequest, category: llmprotocol.ErrorInvalidRequest,
		code: "image_route_required", message: "the Images API needs a route that answers with a generated image",
	}
	// routingFailureModelNotReady answers a request routed to a model with no
	// backend yet, as every model of a recipe has before its setup binds one.
	routingFailureModelNotReady = routingFailure{
		status: http.StatusServiceUnavailable, category: llmprotocol.ErrorUpstreamUnavailable,
		code: "model_not_ready", message: "the model has no backend yet; finish setup in the Dashboard, then try again",
	}
)

// modelNotReadyError is a model the config names with no backend, such as a
// recipe's model before its setup binds one.
type modelNotReadyError struct {
	model string
}

func (err *modelNotReadyError) Error() string {
	return fmt.Sprintf("model %q has no configured backend", err.model)
}

// declaresModelWithoutBackend reports whether the config declares model, under
// providers.models, with no backend to reach it.
func declaresModelWithoutBackend(cfg *config.RouterConfig, model string) bool {
	if cfg == nil {
		return false
	}
	_, declared := cfg.ModelConfig[model]
	return declared && len(cfg.GetEndpointsForModel(model)) == 0
}

// modelNotFoundFailure answers a model the Router does not serve as OpenAI
// does, which its SDKs read as an unknown model, not a credential problem.
// The message names the model the client sent.
func modelNotFoundFailure(model string) routingFailure {
	message := fmt.Sprintf("The model `%s` does not exist or you do not have access to it.", model)
	if modelcatalog.RetiredBuiltInModel(model) {
		message = fmt.Sprintf("The model `%s` does not exist: %s", model, modelcatalog.RetiredBuiltInModelMessage(model))
	}
	return routingFailure{
		status: http.StatusNotFound, category: llmprotocol.ErrorNotFound,
		code: "model_not_found", message: message,
	}
}

// routingFailureResponse answers a request with failure. The client's error
// envelope is rendered from it when the reply is encoded for the client.
func (r *OpenAIRouter) routingFailureResponse(ctx *RequestContext, failure routingFailure) *ext_proc.ProcessingResponse {
	if ctx != nil {
		ctx.ImmediateProtocolError = llmprotocol.NewError(failure.category, failure.code, failure.message, nil)
		ctx.ImmediateProtocolError.Parameter = failure.param
	}
	return r.createErrorResponse(failure.status, failure.message)
}

// logRoutingFailure records why a request was not routed, under the request
// id and with the code its client receives.
func logRoutingFailure(ctx *RequestContext, event, code string, cause error) {
	requestID := ""
	if ctx != nil {
		requestID = ctx.RequestID
	}
	logging.ComponentWarnEvent("extproc", event, map[string]interface{}{
		"request_id": requestID,
		"code":       code,
		"error":      cause.Error(),
	})
}
