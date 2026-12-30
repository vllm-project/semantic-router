package extproc

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	typev3 "github.com/envoyproxy/go-control-plane/envoy/type/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responsestore"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/wirejson"
)

// ResponseAPIFilter owns optional Responses object CRUD. Generation is handled
// by the neutral codec runtime and never depends on this store.
type ResponseAPIFilter struct {
	store   responsestore.ResponseStore
	enabled bool
}

// NewResponseAPIFilter creates a new Response API filter.
func NewResponseAPIFilter(store responsestore.ResponseStore) *ResponseAPIFilter {
	return &ResponseAPIFilter{
		store:   store,
		enabled: store != nil && store.IsEnabled(),
	}
}

// IsEnabled returns whether Response API is enabled.
func (f *ResponseAPIFilter) IsEnabled() bool {
	return f.enabled
}

func (f *ResponseAPIFilter) storeReady(ctx context.Context) bool {
	if f == nil {
		return false
	}
	redis, ok := f.store.(*responsestore.RedisStore)
	return !ok || redis.StartupReady(ctx)
}

// responseStoreNotReady is why the Responses API can't use its store, nil when it
// can or is off: the store failed to start, or Redis has not answered since this
// configuration opened it, as after a reload while Redis is away.
func (r *OpenAIRouter) responseStoreNotReady(ctx *RequestContext) *llmprotocol.ProtocolError {
	if r.Config == nil || !r.Config.ResponseAPI.Enabled || r.ResponseAPIFilter.storeReady(ctx.TraceContext) {
		return nil
	}
	message := "the Responses API is enabled but its store failed to start, check global.services.response_api"
	if r.ResponseAPIFilter != nil {
		message = "the Responses API store is still connecting, retry the request"
	}
	return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "response_store_unavailable", message, nil)
}

// readiness returns the Redis store's startup check for /ready, or nil when the
// filter has no Redis store to wait for.
func (f *ResponseAPIFilter) readiness() func() bool {
	if f == nil {
		return nil
	}
	redis, ok := f.store.(*responsestore.RedisStore)
	if !ok {
		return nil
	}
	return func() bool { return redis.StartupReady(context.Background()) }
}

// Close releases the response store.
func (f *ResponseAPIFilter) Close() error {
	if f == nil || f.store == nil {
		return nil
	}
	return f.store.Close()
}

// ResponseObjectState is request-scoped state for optional Responses object
// persistence. It is not part of generation or protocol translation.
type ResponseObjectState struct {
	// Origin is captured at ingress and retained only in the private store.
	Origin responseapi.ResponseOrigin

	// GeneratedResponseID is the Router-owned public identity for this turn.
	// Provider response IDs remain transport metadata and never become object
	// store keys.
	GeneratedResponseID string

	// PreviousResponseID from the request (for conversation chaining)
	PreviousResponseID string

	// ConversationHistory fetched from store
	ConversationHistory []*responseapi.StoredResponse

	// ConversationID is the client-visible OpenAI Conversations object this
	// response belongs to. Strict external membership: populated only when
	// the request explicitly supplies conversation_id. A previous_response_id
	// chain never implies membership: conversation and lineage are two
	// separate, non-inheriting mechanisms (see issue #2999). Persisted
	// verbatim on StoredResponse and echoed in the Response API JSON body;
	// never inferred.
	ConversationID string

	// SessionTrackingID is the Router-internal correlation key for session
	// telemetry, cache-warmth estimation, and model-transition detection.
	// Always non-empty and namespaced by source so it can never be mistaken
	// for a real conversation_id or response_id downstream; see
	// determineSessionTrackingID. Never serialized to the client and never
	// written to StoredResponse.
	SessionTrackingID string

	// Input, Instructions, and Metadata are immutable ingress snapshots used for
	// retention. Later routing and plugin mutations must not alter stored input.
	Input        []responseapi.InputItem
	Instructions string

	// RequestEcho is the ingress request echo the Responses object repeats,
	// captured before routing mutation so a stored response returns the settings
	// the client sent. It is the retrieval-side counterpart of the live
	// response-object defaults.
	RequestEcho json.RawMessage

	// Presence distinguishes an empty top-level instruction from input items.
	HasTopLevelInstructions bool
	Metadata                map[string]string
	ShouldStore             bool
	// StoreSet records that the request set store itself. A request that
	// leaves it unset is stored, as OpenAI's default, yet still carries its
	// whole conversation.
	StoreSet bool

	// AutoStore preserves the client's memory-write opt-out after provider
	// materialization removes Router-owned controls from the neutral request.
	AutoStore *bool

	// PersistenceAttempted prevents multiple terminal response paths from
	// retaining the same object twice.
	PersistenceAttempted bool

	// PersistenceErr is the store's error when this turn's write failed after
	// its failover budget. A buffered answer then goes out as 503, not as a
	// completed response whose id no continuation can find.
	PersistenceErr error

	// ProviderContextApplied makes conversation materialization idempotent
	// across retries and multi-step execution. Object identifiers and store
	// controls belong to this Router edge, not to the selected model protocol.
	ProviderContextApplied bool
}

// CarriesWholeConversation reports whether the request carries its whole
// conversation: no previous_response_id, and store false, as Codex sends it,
// or left unset. Its turns are then tied together as a Chat request's are,
// from the request itself, not by retained lineage. A request that asks for
// store: true keeps lineage for its continuations.
func (s *ResponseObjectState) CarriesWholeConversation() bool {
	return s != nil && s.PreviousResponseID == "" && (!s.ShouldStore || !s.StoreSet)
}

// prepareResponseObjectState derives object identity and optional retained history from
// an already validated neutral request. Stateless POST generation remains
// available without a store; an explicit previous_response_id fails closed if
// its history cannot be retrieved.
func (r *OpenAIRouter) prepareResponseObjectState(
	ctx *RequestContext,
	request llmprotocol.Request,
	sourceBody []byte,
) (*ResponseObjectState, error) {
	// The Router keeps no Conversations objects: it could neither load a
	// conversation's items nor add this response to it.
	if request.ConversationID != "" {
		protocolError := llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_conversation",
			"conversation is not supported by the Router; continue a stored response with previous_response_id", nil)
		protocolError.Parameter = "conversation"
		return nil, protocolError
	}
	state := &ResponseObjectState{
		Origin:              r.responseCreationOrigin(ctx, request.Model),
		GeneratedResponseID: responseapi.GenerateResponseID(),
		PreviousResponseID:  request.PreviousResponseID,
		Metadata:            cloneResponseMetadata(request.Metadata),
		ShouldStore:         request.Store == nil || *request.Store,
		StoreSet:            request.Store != nil,
	}
	// A response that is not kept and goes on from none needs no store, such as
	// each of Codex's, which carries its whole conversation. A store that failed to
	// start was named when the request's headers came.
	if r.ResponseAPIFilter != nil && (state.ShouldStore || state.PreviousResponseID != "") {
		if unavailable := r.responseStoreNotReady(ctx); unavailable != nil {
			return nil, unavailable
		}
	}
	state.Input, state.Instructions, state.HasTopLevelInstructions = snapshotResponseObjectRequest(sourceBody, request, state.ShouldStore)
	if request.AutoStore != nil {
		autoStore := *request.AutoStore
		state.AutoStore = &autoStore
	}
	if request.PreviousResponseID != "" {
		history, err := r.readResponseHistory(ctx, request.PreviousResponseID, state.Origin)
		if err != nil {
			return nil, err
		}
		state.ConversationHistory = history
	}
	state.ConversationID = request.ConversationID
	state.SessionTrackingID = determineSessionTrackingID(
		request.ConversationID, state.ConversationHistory, state.GeneratedResponseID,
	)
	return state, nil
}

func (r *OpenAIRouter) readResponseHistory(ctx *RequestContext, id string, destination responseapi.ResponseOrigin) ([]*responseapi.StoredResponse, error) {
	f := r.ResponseAPIFilter
	if f == nil || !f.enabled {
		return nil, llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "response_history_unavailable", "retained response history is unavailable", nil)
	}
	history, err := f.store.ReadAuthorizedChain(ctx.TraceContext, id, r.authorizeResponseChain(ctx, destination))
	var accessErr *llmprotocol.ProtocolError
	switch {
	case errors.As(err, &accessErr):
		return nil, accessErr
	case errors.Is(err, responsestore.ErrNotFound) || (err == nil && len(history) == 0):
		return nil, llmprotocol.NewError(llmprotocol.ErrorNotFound, "previous_response_not_found", "previous response was not found", err)
	case err != nil:
		logging.Warnf("Failed to fetch response history (error_class=%T)", err)
		return nil, llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "response_history_unavailable", "retained response history is unavailable", err)
	default:
		return history, nil
	}
}

// readStoredResponse authorizes the same record that supplies the public payload.
func (r *OpenAIRouter) readStoredResponse(ctx *RequestContext, id string) (*responseapi.StoredResponse, *ext_proc.ProcessingResponse) {
	f := r.ResponseAPIFilter
	if f == nil || !f.enabled {
		return nil, responseObjectNotFound(id)
	}
	record, err := f.store.GetResponse(ctx.TraceContext, id)
	if err != nil {
		return nil, r.storedResponseError(ctx, id, err)
	}
	reader := r.responseReader(ctx)
	if !reader.owns(record.Origin) {
		return nil, responseObjectNotFound(id)
	}
	if !reader.allows(record.Origin) {
		return nil, r.responseObjectProtocolError(ctx, responseAccessDenied())
	}
	return record, nil
}

// getStoredResponse handles GET /v1/responses/{id}.
func (r *OpenAIRouter) getStoredResponse(ctx *RequestContext, responseID string) (*ext_proc.ProcessingResponse, error) {
	stored, refused := r.readStoredResponse(ctx, responseID)
	if refused != nil {
		return refused, nil
	}
	// Encode through the Responses wire codec so the retrieved object repeats
	// the response-object defaults and the settings echoed at creation.
	body, err := protocolcodec.EncodeStoredResponse(stored)
	if err != nil {
		logging.Errorf("Response API: Error encoding stored response: %v", err)
		return createResponseAPIError(500, "Error serializing response"), nil
	}

	return createImmediateJSONResponse(200, body), nil
}

// deleteStoredResponse handles DELETE /v1/responses/{id}.
func (r *OpenAIRouter) deleteStoredResponse(ctx *RequestContext, responseID string) (*ext_proc.ProcessingResponse, error) {
	f := r.ResponseAPIFilter
	if f == nil || !f.enabled {
		return responseObjectNotFound(responseID), nil
	}
	reader := r.responseReader(ctx)
	err := f.store.DeleteResponseIf(ctx.TraceContext, responseID, func(origin responseapi.ResponseOrigin) error {
		if !reader.owns(origin) {
			return responsestore.ErrNotFound
		}
		if !reader.allows(origin) {
			return responseAccessDenied()
		}
		return nil
	})
	if err != nil {
		return r.storedResponseError(ctx, responseID, err), nil
	}

	// Return deletion confirmation
	deleteResp := responseapi.DeleteResponseResult{
		ID:      responseID,
		Object:  "response.deleted",
		Deleted: true,
	}

	body, err := json.Marshal(deleteResp)
	if err != nil {
		logging.Errorf("Response API: Error marshaling delete response: %v", err)
		return createResponseAPIError(500, "Error serializing response"), nil
	}

	return createImmediateJSONResponse(200, body), nil
}

func (r *OpenAIRouter) storedResponseError(ctx *RequestContext, id string, err error) *ext_proc.ProcessingResponse {
	if errors.Is(err, responsestore.ErrNotFound) {
		return responseObjectNotFound(id)
	}
	var protocolError *llmprotocol.ProtocolError
	if errors.As(err, &protocolError) {
		return r.responseObjectProtocolError(ctx, protocolError)
	}
	logging.Errorf("Response API: stored response operation failed (error_class=%T)", err)
	return createResponseAPIError(500, "Error accessing stored response")
}

// getStoredInputItems handles GET /v1/responses/{id}/input_items.
func (r *OpenAIRouter) getStoredInputItems(ctx *RequestContext, responseID string) (*ext_proc.ProcessingResponse, error) {
	stored, refused := r.readStoredResponse(ctx, responseID)
	if refused != nil {
		return refused, nil
	}
	inputItems := r.ResponseAPIFilter.buildInputItemsList(stored)

	// Create response with pagination structure
	listResp := responseapi.InputItemsListResponse{
		Object:  "list",
		Data:    inputItems,
		FirstID: "",
		LastID:  "",
		HasMore: false,
	}

	if len(inputItems) > 0 {
		listResp.FirstID = inputItems[0].ID
		listResp.LastID = inputItems[len(inputItems)-1].ID
	}

	body, err := json.Marshal(listResp)
	if err != nil {
		logging.Errorf("Response API: Error marshaling input items: %v", err)
		return createResponseAPIError(500, "Error serializing response"), nil
	}

	return createImmediateJSONResponse(200, body), nil
}

func responseObjectNotFound(responseID string) *ext_proc.ProcessingResponse {
	return createResponseAPIError(404, "Response not found: "+responseID)
}

// snapshotResponseObjectRequest reads a request's input, if it is to be stored, and its
// top-level instructions as the client sent them.
func snapshotResponseObjectRequest(sourceBody []byte, request llmprotocol.Request, stored bool) ([]responseapi.InputItem, string, bool) {
	var wire struct {
		Instructions json.RawMessage `json:"instructions"`
	}
	var input struct {
		Input json.RawMessage `json:"input"`
	}
	if wirejson.Unmarshal(sourceBody, &wire) == nil && (!stored || wirejson.Unmarshal(sourceBody, &input) == nil) {
		items := parseResponseAPIInputItems(input.Input)
		// Omitted means no top-level instructions: the decoded request's
		// instruction blocks then hold only leading input items, listed above.
		if len(wire.Instructions) == 0 {
			return items, "", false
		}
		var instructions string
		if json.Unmarshal(wire.Instructions, &instructions) == nil {
			return items, instructions, !bytes.Equal(bytes.TrimSpace(wire.Instructions), []byte("null"))
		}
		return items, responseObjectInstructionText(request.Instructions), false
	}
	return nil, responseObjectInstructionText(request.Instructions), false
}

func parseResponseAPIInputItems(input json.RawMessage) []responseapi.InputItem {
	if len(input) == 0 {
		return nil
	}
	var items []responseapi.InputItem
	if wirejson.Unmarshal(input, &items) == nil {
		for index := range items {
			if items[index].Type == "" {
				items[index].Type = responseapi.ItemTypeMessage
			}
			if items[index].ID == "" {
				items[index].ID = responseapi.GenerateItemID(items[index].Type)
			}
			if items[index].Status == "" {
				items[index].Status = responseapi.StatusCompleted
			}
		}
		return items
	}
	var text string
	if json.Unmarshal(input, &text) == nil {
		return []responseapi.InputItem{{
			ID: responseapi.GenerateItemID(responseapi.ItemTypeMessage), Type: responseapi.ItemTypeMessage,
			Role: responseapi.RoleUser, Content: append(json.RawMessage(nil), input...),
			Status: responseapi.StatusCompleted,
		}}
	}
	return nil
}

func responseObjectInstructionText(blocks []llmprotocol.InstructionBlock) string {
	var text string
	for _, block := range blocks {
		for _, content := range block.Content {
			if content.Kind != llmprotocol.ContentText || content.Text == "" {
				continue
			}
			if text != "" {
				text += "\n"
			}
			text += content.Text
		}
	}
	return text
}

func cloneResponseMetadata(metadata map[string]string) map[string]string {
	if len(metadata) == 0 {
		return nil
	}
	cloned := make(map[string]string, len(metadata))
	for key, value := range metadata {
		cloned[key] = value
	}
	return cloned
}

// buildInputItemsList builds the input items list from a stored response.
func (f *ResponseAPIFilter) buildInputItemsList(stored *responseapi.StoredResponse) []responseapi.InputItem {
	var items []responseapi.InputItem

	// Add instructions as system message if present
	if stored.Instructions != "" {
		contentParts := []responseapi.ContentPart{{Type: "input_text", Text: stored.Instructions}}
		contentJSON, _ := json.Marshal(contentParts)
		// Derive this synthesized item's identity from the response so repeated
		// reads, including of old records, stay stable without writing to storage.
		items = append(items, responseapi.InputItem{
			ID:      responseapi.ItemIDPrefix + "instructions_" + stored.ID,
			Type:    "message",
			Role:    "system",
			Content: contentJSON,
			Status:  "completed",
		})
	}

	// Add stored input items
	items = append(items, stored.Input...)

	return items
}

// Namespace prefixes for SessionTrackingID. Kept distinct from the
// responseapi ID prefixes (resp_, conv_) so an internal tracking key can
// never be confused for a store-addressable object ID downstream.
const (
	sessionTrackingConversationPrefix = "respapi:conversation:"
	sessionTrackingLineagePrefix      = "respapi:lineage:"
)

// determineSessionTrackingID computes the Router-internal correlation key
// used for session telemetry, cache-warmth estimation, and model-transition
// detection. Kept deliberately separate from ConversationID, which is strict
// OpenAI-spec external membership (see ResponseObjectState) and must never
// be inferred from lineage.
//
// The lineage case (previous_response_id only, no explicit conversation_id)
// keys on the chain root's response ID, and a request that starts a chain on
// that of its own response, the root of whatever continues it. This is
// best-effort: two independent
// previous_response_id-only continuations of the same parent (a lineage
// fork) share this key today, which can borrow cache-warmth/model state
// across branches that don't actually share generation history. Full branch
// isolation needs a lineage ID propagated parent-to-child on StoredResponse
// - tracked as a follow-up, not built here, since this fix's scope is
// closing the external conversation_id leak. This key is never less precise
// than the single shared key every response used before this change.
func determineSessionTrackingID(explicit string, history []*responseapi.StoredResponse, generatedResponseID string) string {
	if explicit != "" {
		return sessionTrackingConversationPrefix + explicit
	}
	if len(history) > 0 && history[0] != nil && history[0].ID != "" {
		return sessionTrackingLineagePrefix + history[0].ID
	}
	return sessionTrackingLineagePrefix + generatedResponseID
}

// createResponseAPIError creates an error response in OpenAI format.
func createResponseAPIError(statusCode int, message string) *ext_proc.ProcessingResponse {
	statusCode = errorResponseStatusCode(statusCode)
	errorType := "invalid_request_error"
	if statusCode >= 500 {
		errorType = "api_error"
	}
	errorResp := map[string]interface{}{
		"error": map[string]interface{}{
			"message": message,
			"type":    errorType,
			"code":    statusCode,
		},
	}

	body, _ := json.Marshal(errorResp)
	return createImmediateJSONResponse(statusCode, body)
}

// createImmediateJSONResponse creates an immediate response with JSON body.
func createImmediateJSONResponse(statusCode int, body []byte) *ext_proc.ProcessingResponse {
	return &ext_proc.ProcessingResponse{
		Response: &ext_proc.ProcessingResponse_ImmediateResponse{
			ImmediateResponse: &ext_proc.ImmediateResponse{
				Status: &typev3.HttpStatus{
					Code: statusCodeToImmediateResponseCode(statusCode),
				},
				Headers: &ext_proc.HeaderMutation{
					SetHeaders: []*core.HeaderValueOption{
						{
							Header: &core.HeaderValue{
								Key:      "content-type",
								RawValue: []byte("application/json"),
							},
						},
					},
				},
				Body: body,
			},
		},
	}
}
