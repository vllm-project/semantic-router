package extproc

import (
	"encoding/json"
	"net/http"
	"strings"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
)

func responseObjectPublicID(ctx *RequestContext) string {
	if ctx == nil || ctx.SourceFormat != llmprotocol.OpenAIResponsesV1 || ctx.ResponseObjectState == nil {
		return ""
	}
	return strings.TrimSpace(ctx.ResponseObjectState.GeneratedResponseID)
}

func requiresClientResponseRewrite(ctx *RequestContext) bool {
	if ctx == nil {
		return false
	}
	looperNeedsRewrite := ctx.LooperStreamingActive && ctx.SourceFormat != llmprotocol.OpenAIChatV1
	crossProtocol := ctx.TargetFormat != "" && ctx.TargetFormat != ctx.SourceFormat
	return looperNeedsRewrite || crossProtocol ||
		responseObjectPublicID(ctx) != ""
}

func responseObjectPreviousID(ctx *RequestContext) string {
	if ctx == nil || ctx.SourceFormat != llmprotocol.OpenAIResponsesV1 || ctx.ResponseObjectState == nil {
		return ""
	}
	return strings.TrimSpace(ctx.ResponseObjectState.PreviousResponseID)
}

// responseObjectRender is the request context a Responses client's response
// objects repeat: the turn's lineage and the settings the client sent, never
// the request as routing changed it.
func responseObjectRender(ctx *RequestContext) llmprotocol.ResponseRenderContext {
	if ctx == nil || ctx.SourceFormat != llmprotocol.OpenAIResponsesV1 {
		return llmprotocol.ResponseRenderContext{}
	}
	return llmprotocol.ResponseRenderContext{
		PreviousResponseID: responseObjectPreviousID(ctx),
		RequestEcho:        ctx.ProtocolEnvelope.ResponseRender.RequestEcho,
	}
}

// persistImmediateResponseObject retains successful inference short-circuits
// after their final client representation has been selected.
func (r *OpenAIRouter) persistImmediateResponseObject(response *ext_proc.ProcessingResponse, ctx *RequestContext) {
	if response == nil {
		return
	}
	immediate := response.GetImmediateResponse()
	if immediate == nil {
		return
	}
	status := int(immediate.GetStatus().GetCode())
	if status < 200 || status >= 300 {
		return
	}
	r.persistResponseObject(ctx)
}

// persistResponseObject retains the final neutral Responses result. Retention
// is optional and never changes an otherwise successful inference response.
func (r *OpenAIRouter) persistResponseObject(ctx *RequestContext) {
	if ctx != nil {
		r.persistResponse(ctx, ctx.SemanticResponse, isUpstreamTransportError(ctx))
	}
}

// persistResponse retains answer as the turn's Responses object: the
// client's answer, which a block replaces with its own. upstreamFailed skips
// the write; a block's answer is stored whatever the answer it replaces
// returned, since the client received it as a completed turn.
//
//nolint:cyclop // Persistence maps the complete neutral response lifecycle into one stored object transaction.
func (r *OpenAIRouter) persistResponse(ctx *RequestContext, answer *llmprotocol.Response, upstreamFailed bool) {
	if r == nil || r.ResponseAPIFilter == nil || !r.ResponseAPIFilter.IsEnabled() ||
		ctx == nil || ctx.SourceFormat != llmprotocol.OpenAIResponsesV1 ||
		ctx.ResponseObjectState == nil || answer == nil {
		return
	}
	state := ctx.ResponseObjectState
	if state.PersistenceAttempted {
		return
	}
	state.PersistenceAttempted = true
	if upstreamFailed {
		return
	}
	// A decision can tighten the client's store preference. Like store:false,
	// drop suppresses this turn's write without changing generation or lineage.
	if !state.ShouldStore || retentionDropsResponseContent(ctx) || answer.Error != nil ||
		strings.TrimSpace(answer.ID) == "" {
		return
	}

	engine, err := r.protocolEngine(ctx)
	if err != nil {
		logResponseObjectPersistenceFailure(ctx, err)
		return
	}
	encoded, err := engine.EncodeResponse(
		llmprotocol.OpenAIResponsesV1,
		*answer,
		llmprotocol.Envelope{},
	)
	if err != nil {
		logResponseObjectPersistenceFailure(ctx, err)
		return
	}
	var response responseapi.ResponseAPIResponse
	if err := json.Unmarshal(encoded.Body, &response); err != nil {
		logResponseObjectPersistenceFailure(ctx, err)
		return
	}
	response.PreviousResponseID = state.PreviousResponseID
	response.ConversationID = state.ConversationID
	response.Instructions = state.Instructions
	response.Metadata = cloneResponseMetadata(state.Metadata)
	if response.OutputText == "" {
		response.OutputText = responseObjectOutputText(response.Output)
	}

	stored := &responseapi.StoredResponse{
		ID: response.ID, Object: "response", Origin: state.Origin,
		CreatedAt: response.CreatedAt, Model: response.Model, Status: response.Status,
		IncompleteDetails: response.IncompleteDetails,
		Input:             cloneResponseInputItems(state.Input), Output: response.Output,
		OutputText: response.OutputText, PreviousResponseID: response.PreviousResponseID,
		ConversationID: response.ConversationID, Usage: response.Usage,
		Instructions: response.Instructions, RequestEcho: state.RequestEcho,
		Metadata: response.Metadata, Error: response.Error,
	}
	if err := r.ResponseAPIFilter.store.StoreResponse(ctx.TraceContext, stored); err != nil {
		state.PersistenceErr = err
		logResponseObjectPersistenceFailure(ctx, err)
	}
}

const responseStoreUnavailableMessage = "the response could not be stored, so it could not be continued; retry the request"

// responseStoreUnavailable answers a buffered Responses turn whose write
// failed with 503, which a client retries, instead of the completed response
// whose id previous_response_id could never find. It is nil for any other
// turn, and for a streamed one, whose client already has the answer.
func (r *OpenAIRouter) responseStoreUnavailable(ctx *RequestContext) *ext_proc.ProcessingResponse {
	if ctx == nil || ctx.IsStreamingResponse || ctx.ResponseObjectState == nil || ctx.ResponseObjectState.PersistenceErr == nil {
		return nil
	}
	ctx.ImmediateProtocolError = llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "response_store_unavailable",
		responseStoreUnavailableMessage, ctx.ResponseObjectState.PersistenceErr)
	return r.encodeImmediateResponseForClient(
		r.createErrorResponseOnPath(http.StatusServiceUnavailable, responseStoreUnavailableMessage, ctx.ResponsePath), ctx)
}

func cloneResponseInputItems(items []responseapi.InputItem) []responseapi.InputItem {
	if len(items) == 0 {
		return nil
	}
	cloned := make([]responseapi.InputItem, len(items))
	copy(cloned, items)
	for index := range cloned {
		if cloned[index].Input != nil {
			input := *cloned[index].Input
			cloned[index].Input = &input
		}
		cloned[index].Content = append(json.RawMessage(nil), cloned[index].Content...)
		cloned[index].Output = append(json.RawMessage(nil), cloned[index].Output...)
		cloned[index].Summary = append(json.RawMessage(nil), cloned[index].Summary...)
		cloned[index].Result = append(json.RawMessage(nil), cloned[index].Result...)
	}
	return cloned
}

func responseObjectOutputText(items []responseapi.OutputItem) string {
	var result strings.Builder
	for _, item := range items {
		for _, content := range item.Content {
			if content.Type == responseapi.ContentTypeOutputText {
				result.WriteString(content.Text)
			}
		}
	}
	return result.String()
}

func logResponseObjectPersistenceFailure(ctx *RequestContext, err error) {
	fields := map[string]interface{}{"error": err.Error()}
	if ctx != nil {
		fields["request_id"] = ctx.RequestID
	}
	logging.ComponentWarnEvent("extproc", "response_object_persistence_failed", fields)
}
