package extproc

import (
	"encoding/json"
	"hash/fnv"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	httputil "github.com/vllm-project/semantic-router/src/semantic-router/pkg/utils/http"
)

// A call made for a hosted web search, such as Claude Code's WebSearch call,
// that no model it may reach runs is answered by the Router, calling none,
// with the search's failure in the client's own protocol: the search ran as
// unavailable, as a provider reports a search it could not run, followed by
// a short text saying so. A client reports that to its model as a failed
// search and carries on, where an error would fail its turn.

// searchUnavailableText is the answer's text after the failed search.
const searchUnavailableText = "Web search isn't available here: no model this request can reach searches the web, so no search was run."

// searchUnavailableQueryPrefix opens the user message of Claude Code's
// WebSearch call, before the query.
const searchUnavailableQueryPrefix = "Perform a web search for the query:"

// searchUnavailable is the refusal of a call made for a hosted web search
// that no model it may reach runs: tools are the searches, and refusal is the
// error a client would have got, which x-vsr-warnings and Replay keep.
type searchUnavailable struct {
	refusal *llmprotocol.ProtocolError
	tools   []llmprotocol.Tool
}

func (e *searchUnavailable) Error() string { return e.refusal.Error() }
func (e *searchUnavailable) Unwrap() error { return e.refusal }

// answerSearchUnavailable answers the call with the search's failure,
// buffered or streamed as the client asked; the refusal when it cannot be
// encoded.
func (r *OpenAIRouter) answerSearchUnavailable(ctx *RequestContext, unavailable *searchUnavailable) *ext_proc.ProcessingResponse {
	response := searchUnavailableResponse(ctx, unavailable)
	body, contentType, _, err := r.encodeSyntheticResponse(ctx, response, ctx.ExpectStreamingResponse)
	if err != nil {
		logging.ComponentErrorEvent("extproc", "search_unavailable_encode_failed", map[string]interface{}{
			"request_id": ctx.RequestID, "format": ctx.SourceFormat, "error": err.Error(),
		})
		ctx.ImmediateProtocolError = unavailable.refusal
		return nil
	}
	ctx.ResponsePath = headers.ResponsePathSearchUnavailable
	ctx.searchUnavailableReason = unavailable.refusal.Message
	ctx.ImmediateResponseEncoded = true
	// The answer comes after routing and before any dispatch, as a refusal
	// would, so it opens the request's record the same way.
	r.openRoutedRouterReplay(ctx)
	return httputil.CreateFastResponseWithBody(body, contentType, headers.ResponsePathSearchUnavailable)
}

// searchUnavailableResponse is the answer in the client's protocol: for a
// Messages client, Anthropic's server_tool_use and a web_search_tool_result
// whose error_code is unavailable; for a Responses client, a failed
// web_search_call; then the text. Their IDs mark them as the Router's, so a
// client sending them back reaches no backend with them
// (llmprotocol.DropTranslatedSearches).
func searchUnavailableResponse(ctx *RequestContext, unavailable *searchUnavailable) *llmprotocol.Response {
	responseID := routerResponseID(ctx, "search-unavailable")
	query := searchUnavailableQuery(ctx.SemanticRequest)
	suffix := "unavailable_" + strconv.FormatUint(stableSearchID(responseID), 36)
	var contents []llmprotocol.Content
	switch ctx.SourceFormat {
	case llmprotocol.AnthropicMessagesV1:
		id := llmprotocol.TranslatedAnthropicSearchPrefix + suffix
		failure := map[string]string{"type": "web_search_tool_result_error", "error_code": "unavailable"}
		use, _ := json.Marshal(map[string]any{"type": "server_tool_use", "id": id, "name": unavailable.tools[0].Name, "input": map[string]string{"query": query}})
		result, _ := json.Marshal(map[string]any{"type": "web_search_tool_result", "tool_use_id": id, "content": failure})
		contents = append(contents,
			llmprotocol.Content{Kind: llmprotocol.ContentServerTool, Raw: use},
			llmprotocol.Content{Kind: llmprotocol.ContentServerTool, Raw: result})
	case llmprotocol.OpenAIResponsesV1:
		call, _ := json.Marshal(map[string]any{
			"id": llmprotocol.TranslatedResponsesSearchPrefix + suffix, "type": "web_search_call", "status": "failed",
			"action": map[string]any{"type": "search", "query": query, "queries": []string{query}},
		})
		contents = append(contents, llmprotocol.Content{Kind: llmprotocol.ContentServerTool, Raw: call, RawFormat: llmprotocol.OpenAIResponsesV1})
	}
	contents = append(contents, llmprotocol.Content{Kind: llmprotocol.ContentText, Text: searchUnavailableText})
	return &llmprotocol.Response{
		Generation: 1,
		ID:         responseID,
		CreatedAt:  time.Now().UTC(),
		Model:      ctx.RequestModel,
		Output: []llmprotocol.OutputItem{{
			ID: llmprotocol.StableID(responseID, "0"), Role: llmprotocol.RoleAssistant, Content: contents,
		}},
		StopReason: llmprotocol.StopEndTurn,
		Usage:      authoritativeZeroUsage(),
	}
}

// searchUnavailableQuery is the search the call asked for: the text of its
// last user message, after the opening of Claude Code's WebSearch call when
// it has one.
func searchUnavailableQuery(request *llmprotocol.Request) string {
	if request == nil {
		return ""
	}
	for index := len(request.Messages) - 1; index >= 0; index-- {
		message := request.Messages[index]
		if message.Role != llmprotocol.RoleUser {
			continue
		}
		var text strings.Builder
		for _, content := range message.Content {
			if content.Kind == llmprotocol.ContentText {
				text.WriteString(content.Text)
			}
		}
		query := text.String()
		if at := strings.Index(query, searchUnavailableQueryPrefix); at >= 0 {
			query = query[at+len(searchUnavailableQueryPrefix):]
		}
		query = strings.TrimSpace(query)
		if utf8.RuneCountInString(query) > 200 {
			query = string([]rune(query)[:200])
		}
		return query
	}
	return ""
}

func stableSearchID(responseID string) uint64 {
	hash := fnv.New64a()
	_, _ = hash.Write([]byte(responseID))
	return hash.Sum64()
}

// searchUnavailableWarnings is the x-vsr-warnings member of a web search
// answered as unavailable, with the refusal's reason.
func searchUnavailableWarnings(ctx *RequestContext) []headers.Item {
	if ctx.searchUnavailableReason == "" {
		return nil
	}
	return []headers.Item{headers.Token(headers.WarningSearchUnavailable).With("reason", headers.String(ctx.searchUnavailableReason))}
}
