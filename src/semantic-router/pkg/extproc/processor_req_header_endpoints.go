package extproc

import (
	"net/http"
	"strings"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

func (r *OpenAIRouter) handleModelsRequestHeaders(
	method string,
	path string,
	ctx *RequestContext,
) *ext_proc.ProcessingResponse {
	if method != http.MethodGet || normalizeRequestPath(path) != "/v1/models" {
		return nil
	}

	logging.ComponentDebugEvent("extproc", "models_request_intercepted", map[string]interface{}{
		"method": method,
		"path":   path,
	})
	return r.handleModelsRequest(path, ctx)
}

func (r *OpenAIRouter) handleResponseAPIRequestHeaders(
	method string,
	path string,
	ctx *RequestContext,
) (*ext_proc.ProcessingResponse, error) {
	path = normalizeRequestPath(path)
	if !strings.HasPrefix(path, "/v1/responses") && !isAzureResponsesCollection(path) {
		return nil, nil
	}
	if r.Config != nil && r.Config.ResponseAPI.Enabled && !r.ResponseAPIFilter.storeReady(ctx.TraceContext) {
		message := "the Responses API is enabled but its store failed to start, check global.services.response_api"
		if r.ResponseAPIFilter != nil {
			message = "the Responses API store is still connecting, retry the request"
		}
		ctx.ImmediateProtocolError = llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "response_store_unavailable", message, nil)
		return r.createErrorResponse(503, ctx.ImmediateProtocolError.Message), nil
	}

	switch method {
	case "GET":
		return r.handleResponseAPIGet(path, ctx)
	case "DELETE":
		return r.handleResponseAPIDelete(path, ctx)
	case "POST":
		logging.ComponentDebugEvent("extproc", "response_api_request_detected", map[string]interface{}{
			"request_id": ctx.RequestID,
			"method":     method,
			"path":       path,
			"operation":  "create_response",
		})
	}

	return nil, nil
}

func (r *OpenAIRouter) handleResponseAPIGet(
	path string,
	ctx *RequestContext,
) (*ext_proc.ProcessingResponse, error) {
	if responseID := extractResponseIDFromInputItemsPath(path); responseID != "" {
		logResponseAPIOperation(ctx, "GET", path, "get_input_items", responseID)
		return r.getStoredInputItems(ctx, responseID)
	}
	responseID := extractResponseIDFromPath(path)
	if responseID == "" {
		return nil, nil
	}
	logResponseAPIOperation(ctx, "GET", path, "get_response", responseID)
	return r.getStoredResponse(ctx, responseID)
}

func (r *OpenAIRouter) handleResponseAPIDelete(
	path string,
	ctx *RequestContext,
) (*ext_proc.ProcessingResponse, error) {
	responseID := extractResponseIDFromPath(path)
	if responseID == "" {
		return nil, nil
	}
	logResponseAPIOperation(ctx, "DELETE", path, "delete_response", responseID)
	return r.deleteStoredResponse(ctx, responseID)
}

func logResponseAPIOperation(
	ctx *RequestContext,
	method, path, operation, responseID string,
) {
	logging.ComponentDebugEvent("extproc", "response_api_request_intercepted", map[string]interface{}{
		"request_id":  ctx.RequestID,
		"method":      method,
		"path":        path,
		"operation":   operation,
		"response_id": responseID,
	})
}

// extractResponseIDFromPath extracts the response ID from a path like /v1/responses/{id}.
func extractResponseIDFromPath(path string) string {
	if idx := strings.Index(path, "?"); idx != -1 {
		path = path[:idx]
	}

	const prefix = "/v1/responses/"
	if !strings.HasPrefix(path, prefix) {
		return ""
	}

	responseID := strings.TrimSuffix(strings.TrimPrefix(path, prefix), "/")
	if strings.Contains(responseID, "/") {
		return ""
	}
	if responseID != "" && strings.HasPrefix(responseID, "resp_") {
		return responseID
	}
	return ""
}

// extractResponseIDFromInputItemsPath extracts the response ID from /v1/responses/{id}/input_items.
func extractResponseIDFromInputItemsPath(path string) string {
	if idx := strings.Index(path, "?"); idx != -1 {
		path = path[:idx]
	}

	const (
		prefix = "/v1/responses/"
		suffix = "/input_items"
	)
	if !strings.HasPrefix(path, prefix) || !strings.HasSuffix(path, suffix) {
		return ""
	}

	responseID := strings.TrimSuffix(strings.TrimPrefix(path, prefix), suffix)
	if responseID != "" && strings.HasPrefix(responseID, "resp_") {
		return responseID
	}
	return ""
}

// detectSourceFormat classifies the public wire format from the request path.
func detectSourceFormat(path string, ctx *RequestContext) {
	switch {
	case strings.HasPrefix(path, "/v1/messages"):
		ctx.SourceFormat = llmprotocol.AnthropicMessagesV1
		logging.Debugf("Detected Anthropic client protocol from path: %s", path)
	case strings.HasPrefix(path, "/v1/responses"):
		ctx.SourceFormat = llmprotocol.OpenAIResponsesV1
	case isAzureResponsesCollection(path):
		ctx.SourceFormat = llmprotocol.OpenAIResponsesV1
	case normalizeRequestPath(path) == imagesGenerationsPath:
		ctx.SourceFormat = llmprotocol.OpenAIImagesV1
	case isVideosPath(path):
		ctx.SourceFormat = llmprotocol.OpenAIVideosV1
		ctx.videosCreate = normalizeRequestPath(path) == videosCollectionPath
	case normalizeRequestPath(path) == audioSpeechPath:
		ctx.SourceFormat = llmprotocol.OpenAISpeechV1
	default:
		ctx.SourceFormat = llmprotocol.OpenAIChatV1
	}
}
