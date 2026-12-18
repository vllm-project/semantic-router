package extproc

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
)

// searchModels are two Responses models, search-gpt behind a gateway that
// runs OpenAI's hosted tools and takes their encrypted reasoning back, as its
// server_tools and reasoning_continuity capabilities say, and
// plain-responses on a model server that runs none; search-claude behind an
// Anthropic-compatible gateway, which runs Anthropic's; chat-only and
// gemini-chat, Chat models that run neither, as Gemma and Gemini rungs do;
// and fail-search-gpt, a GPT that runs search but answers every call with a
// 503.
const searchModels = `    - name: search-gpt
      provider_model_id: search-gpt
      api_format: responses
      capabilities: [chat, tools, streaming, server_tools, reasoning_continuity]
      backend_refs: [{name: fake-search-gpt, endpoint: BACKEND, protocol: http, provider: openai-compatible}]
    - name: plain-responses
      provider_model_id: plain-responses
      api_format: responses
      backend_refs: [{name: fake-plain-responses, endpoint: BACKEND, protocol: http, provider: vllm}]
    - name: search-claude
      provider_model_id: search-claude
      api_format: messages
      backend_refs: [{name: fake-search-claude, endpoint: BACKEND, protocol: http, provider: anthropic-compatible}]
    - name: chat-only
      provider_model_id: chat-only
      api_format: openai
      backend_refs: [{name: fake-chat-only, endpoint: BACKEND, protocol: http, provider: vllm}]
    - name: fail-search-gpt
      provider_model_id: fail-model
      api_format: responses
      capabilities: [chat, tools, streaming, server_tools]
      backend_refs: [{name: fake-fail-search-gpt, endpoint: BACKEND, protocol: http, provider: openai-compatible}]
    - name: gemini-chat
      provider_model_id: gemini-chat
      api_format: openai
      backend_refs: [{name: fake-gemini-chat, endpoint: BACKEND, protocol: http, provider: openai-compatible}]
`

const searchSignals = `        - {name: searchgpt, operator: OR, keywords: ["SEARCHGPT"], case_sensitive: true}
        - {name: plainresp, operator: OR, keywords: ["PLAINRESP"], case_sensitive: true}
        - {name: searcheither, operator: OR, keywords: ["SEARCHEITHER"], case_sensitive: true}
        - {name: searchclaude, operator: OR, keywords: ["SEARCHCLAUDE"], case_sensitive: true}
        - {name: chatonly, operator: OR, keywords: ["CHATONLY"], case_sensitive: true}
        - {name: quickfree, operator: OR, keywords: ["QUICKFREE"], case_sensitive: true}
        - {name: gptfirst, operator: OR, keywords: ["GPTFIRST"], case_sensitive: true}
        - {name: geminiclaude, operator: OR, keywords: ["GEMINICLAUDE"], case_sensitive: true}
        - {name: gptclaude, operator: OR, keywords: ["GPTCLAUDE"], case_sensitive: true}
`

const searchDecisions = `      - name: searchgpt
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: searchgpt}]}
        modelRefs: [{model: search-gpt}]
      - name: plainresp
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: plainresp}]}
        modelRefs: [{model: plain-responses}]
      - name: searcheither
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: searcheither}]}
        modelRefs: [{model: plain-responses}, {model: search-gpt}]
      - name: searchclaude
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: searchclaude}]}
        modelRefs: [{model: search-claude}]
      - name: chatonly
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: chatonly}]}
        modelRefs: [{model: chat-only}]
      - name: quickfree
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: quickfree}]}
        modelRefs: [{model: chat-only}, {model: search-claude}]
        fallback: {enabled: true, max_attempts: 2}
      - name: gptfirst
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: gptfirst}]}
        modelRefs: [{model: fail-search-gpt}, {model: chat-only}, {model: search-claude}]
        fallback: {enabled: true, max_attempts: 3}
      - name: geminiclaude
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: geminiclaude}]}
        modelRefs: [{model: gemini-chat}, {model: search-claude}]
      - name: gptclaude
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: gptclaude}]}
        modelRefs: [{model: search-gpt}, {model: search-claude}]
`

func withSearchModels(cfg string) string {
	cfg = strings.Replace(cfg, "entrypoints:\n", strings.ReplaceAll(searchModels, "BACKEND", servedBackendAddress(cfg))+"entrypoints:\n", 1)
	return strings.Replace(cfg, "    decisions:\n      - name: block\n", searchSignals+"    decisions:\n"+searchDecisions+"      - name: block\n", 1)
}

func acceptingWebSearchLoss(cfg string) string {
	return strings.Replace(cfg, "global:\n  router:\n", "global:\n  router:\n    allow_lossy_translation: [tools.web_search]\n", 1)
}

const (
	searchCallItem      = `{"type":"web_search_call","id":"ws_search_1","status":"completed","action":{"type":"search","query":"latest stable Linux kernel","queries":["latest stable Linux kernel"]}}`
	searchCallSources   = `{"type":"web_search_call","id":"ws_search_1","status":"completed","action":{"type":"search","query":"latest stable Linux kernel","queries":["latest stable Linux kernel"],"sources":[{"type":"url","url":"https://www.kernel.org/"}]}}`
	searchCallStarted   = `{"type":"web_search_call","id":"ws_search_1","status":"in_progress"}`
	searchAnswerText    = "Linux 7.2 is the latest stable kernel."
	searchCitation      = `{"type":"url_citation","url":"https://www.kernel.org/","title":"The Linux Kernel Archives","start_index":0,"end_index":9}`
	searchToolAsWritten = `{"type":"web_search","external_web_access":false,"search_context_size":"medium"}`
)

// codexSearchTurn is a Codex call with web search on, as Codex 0.176 sends it
// through a custom provider: its function tool, the hosted web search tool,
// and the turns before it.
func codexSearchTurn(text string, stream bool, history string) string {
	return fmt.Sprintf(`{"model":"vllm-sr/auto","stream":%t,"store":false,"include":["reasoning.encrypted_content"],"tool_choice":"auto",`+
		`"tools":[{"type":"function","name":"exec_command","parameters":{"type":"object"}},%s],`+
		`"input":[%s{"role":"user","content":%q}]}`, stream, searchToolAsWritten, history, text)
}

// writeResponsesSearchAnswer answers a Responses request as a gateway in front
// of OpenAI's models does: with a web search and a cited answer when the
// request declares web search and the model runs it, and plainly otherwise.
// The call lists its sources when the request includes them.
func writeResponsesSearchAnswer(w http.ResponseWriter, r *http.Request, body map[string]any, model string) {
	if !strings.HasSuffix(r.URL.Path, "/responses") {
		http.NotFound(w, r)
		return
	}
	searches := false
	tools, _ := body["tools"].([]any)
	for _, tool := range tools {
		if definition, _ := tool.(map[string]any); definition["type"] == "web_search" {
			searches = model == "search-gpt"
		}
	}
	call := searchCallItem
	include, _ := body["include"].([]any)
	for _, value := range include {
		if value == "web_search_call.action.sources" {
			call = searchCallSources
		}
	}
	text, citations := "ok from "+model, ""
	if searches {
		text, citations = searchAnswerText, searchCitation
	}
	message := fmt.Sprintf(`{"type":"message","id":"msg_search_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":%q,"annotations":[%s]}]}`, text, citations)
	output := message
	if searches {
		output = call + "," + message
	}
	usage := `{"input_tokens":20,"input_tokens_details":{"cached_tokens":0},"output_tokens":10,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":30}`
	completed := fmt.Sprintf(`{"id":"resp_search_1","object":"response","created_at":1,"model":%q,"status":"completed","output":[%s],"usage":%s}`, model, output, usage)
	if body["stream"] != true {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(completed))
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	sequence := 0
	event := func(eventType, data string) {
		_, _ = fmt.Fprintf(w, "event: %s\ndata: {\"type\":%q,\"sequence_number\":%d,%s}\n\n", eventType, eventType, sequence, data)
		w.(http.Flusher).Flush()
		sequence++
	}
	event("response.created", fmt.Sprintf(`"response":{"id":"resp_search_1","object":"response","created_at":1,"model":%q,"status":"in_progress","output":[]}`, model))
	index := 0
	if searches {
		event("response.output_item.added", `"output_index":0,"item":`+searchCallStarted)
		for _, progress := range []string{"in_progress", "searching", "completed"} {
			event("response.web_search_call."+progress, `"output_index":0,"item_id":"ws_search_1"`)
		}
		event("response.output_item.done", `"output_index":0,"item":`+call)
		index = 1
	}
	event("response.output_item.added", fmt.Sprintf(`"output_index":%d,"item":{"type":"message","id":"msg_search_1","role":"assistant","status":"in_progress","content":[]}`, index))
	event("response.content_part.added", fmt.Sprintf(`"output_index":%d,"item_id":"msg_search_1","content_index":0,"part":{"type":"output_text","text":"","annotations":[]}`, index))
	event("response.output_text.delta", fmt.Sprintf(`"output_index":%d,"item_id":"msg_search_1","content_index":0,"delta":%q`, index, text))
	if searches {
		event("response.output_text.annotation.added", fmt.Sprintf(`"output_index":%d,"item_id":"msg_search_1","content_index":0,"annotation_index":0,"annotation":%s`, index, searchCitation))
	}
	event("response.output_text.done", fmt.Sprintf(`"output_index":%d,"item_id":"msg_search_1","content_index":0,"text":%q`, index, text))
	event("response.content_part.done", fmt.Sprintf(`"output_index":%d,"item_id":"msg_search_1","content_index":0,"part":{"type":"output_text","text":%q,"annotations":[%s]}`, index, text, citations))
	event("response.output_item.done", fmt.Sprintf(`"output_index":%d,"item":%s`, index, message))
	event("response.completed", `"response":`+completed)
}

// sentTools are the tools a backend call carried, each as written.
func sentTools(t *testing.T, call map[string]any) []string {
	t.Helper()
	tools, _ := call["tools"].([]any)
	written := make([]string, 0, len(tools))
	for _, tool := range tools {
		body, err := json.Marshal(tool)
		require.NoError(t, err)
		written = append(written, string(body))
	}
	return written
}

// Codex's hosted web search reaches a Responses backend that runs it as
// written, and its search reaches the client whole: the web_search_call item
// with its query and the answer's citation, buffered, and each event of the
// search, streamed, in OpenAI's order.
func TestHostedWebSearchReachesAResponsesBackendThatRunsIt(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			h := newServedModelHarness(t, withSearchModels)
			answer := h.send(t, "/v1/responses", codexSearchTurn("SEARCHGPT What is the latest stable Linux kernel?", stream, ""))
			require.Equal(t, http.StatusOK, answer.status, string(answer.body))
			require.Equal(t, []string{"search-gpt"}, answer.called)
			require.Contains(t, sentTools(t, answer.bodies[0]), mustCompactJSON(t, searchToolAsWritten))

			body := string(answer.body)
			require.Contains(t, body, `"action":{"type":"search","query":"latest stable Linux kernel","queries":["latest stable Linux kernel"]}`)
			require.Contains(t, body, `"url":"https://www.kernel.org/"`)
			require.Contains(t, body, searchAnswerText)
			if !stream {
				return
			}
			order := []string{
				"response.output_item.added", "response.web_search_call.in_progress", "response.web_search_call.searching",
				"response.web_search_call.completed", "response.output_item.done", "response.output_text.delta",
				"response.output_text.annotation.added", "response.completed",
			}
			last := -1
			for _, eventType := range order {
				at := strings.Index(body[last+1:], "event: "+eventType+"\n")
				require.GreaterOrEqual(t, at, 0, "%s is missing or out of order in %s", eventType, body)
				last += at + 1
			}
			require.Contains(t, body, `"item":`+searchCallStarted, "the call starts as the backend started it, without its action")
		})
	}
}

// A turn after a search sends the backend that runs it the web_search_call
// item Codex sends back, as written, before the answer that used it.
func TestHostedWebSearchHistoryReachesTheBackendThatRunsIt(t *testing.T) {
	h := newServedModelHarness(t, withSearchModels)
	history := `{"role":"user","content":"What is the latest stable Linux kernel?"},` + searchCallItem + `,` +
		`{"type":"message","id":"msg_search_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"` + searchAnswerText + `","annotations":[` + searchCitation + `]}]},`
	answer := h.send(t, "/v1/responses", codexSearchTurn("SEARCHGPT When was it released?", false, history))
	require.Equal(t, http.StatusOK, answer.status, string(answer.body))
	input, _ := answer.bodies[0]["input"].([]any)
	var sent []string
	for _, item := range input {
		body, err := json.Marshal(item)
		require.NoError(t, err)
		sent = append(sent, string(body))
	}
	require.Contains(t, sent, mustCompactJSON(t, searchCallItem))
}

// A Responses backend that runs no hosted tools refuses Codex's web search,
// naming the setting that accepts the loss, and selection passes over it for
// one that runs it. With the loss accepted, it gets the turn without the tool
// and without the search history, and the client is told.
func TestHostedWebSearchOnABackendThatDoesNotRunIt(t *testing.T) {
	h := newServedModelHarness(t, withSearchModels)
	refused := h.send(t, "/v1/responses", codexSearchTurn("PLAINRESP What is the latest stable Linux kernel?", false, ""))
	require.Equal(t, http.StatusBadRequest, refused.status)
	require.Contains(t, string(refused.body), "tools.web_search in global.router.allow_lossy_translation")
	require.Empty(t, refused.called)

	passed := h.send(t, "/v1/responses", codexSearchTurn("SEARCHEITHER What is the latest stable Linux kernel?", false, ""))
	require.Equal(t, http.StatusOK, passed.status, string(passed.body))
	require.Equal(t, []string{"search-gpt"}, passed.called, "selection kept the backend that cannot search")

	h = newServedModelHarness(t, withSearchModels, acceptingWebSearchLoss)
	history := searchCallItem + `,`
	dropped := h.send(t, "/v1/responses", codexSearchTurn("PLAINRESP When was it released?", false, history))
	require.Equal(t, http.StatusOK, dropped.status, string(dropped.body))
	require.Equal(t, []string{"plain-responses"}, dropped.called)
	sent, err := json.Marshal(dropped.bodies[0])
	require.NoError(t, err)
	require.NotContains(t, string(sent), "web_search")
	require.Contains(t, dropped.header.Get("x-vsr-warnings"), "tools.web_search")
}

// A response kept for previous_response_id keeps its web search call, and the
// next turn sends it back as the call it was: the store reads and writes the
// items through the same codec as the wire.
func TestAStoredWebSearchCallReplaysIntoTheNextTurn(t *testing.T) {
	engine := protocolcodec.NewBuiltinEngine()
	decoded, _, _, err := engine.DecodeResponse(llmprotocol.OpenAIResponsesV1, []byte(fmt.Sprintf(
		`{"id":"resp_search_1","object":"response","created_at":1,"model":"search-gpt","status":"completed","output":[%s,`+
			`{"type":"message","id":"msg_search_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":%q,"annotations":[%s]}]}],`+
			`"usage":{"input_tokens":20,"output_tokens":10,"total_tokens":30}}`, searchCallItem, searchAnswerText, searchCitation)))
	require.NoError(t, err)
	encoded, err := engine.EncodeResponse(llmprotocol.OpenAIResponsesV1, decoded, llmprotocol.Envelope{})
	require.NoError(t, err)
	var public responseapi.ResponseAPIResponse
	require.NoError(t, json.Unmarshal(encoded.Body, &public))
	stored := &responseapi.StoredResponse{
		ID: "resp_search_1", Output: public.Output,
		Input: []responseapi.InputItem{{Type: "message", Role: "user", Content: json.RawMessage(`"What is the latest stable Linux kernel?"`)}},
	}

	history, err := materializeStoredResponseHistory(engine, []*responseapi.StoredResponse{stored})
	require.NoError(t, err)
	replayed, err := engine.EncodeRequest(llmprotocol.OpenAIResponsesV1, *history, llmprotocol.Envelope{})
	require.NoError(t, err)
	var sent struct {
		Input []json.RawMessage `json:"input"`
	}
	require.NoError(t, json.Unmarshal(replayed.Body, &sent))
	require.Len(t, sent.Input, 3, string(replayed.Body))
	require.JSONEq(t, searchCallItem, string(sent.Input[1]), "the stored call is replayed as it was")
}

func mustCompactJSON(t *testing.T, value string) string {
	t.Helper()
	var decoded any
	require.NoError(t, json.Unmarshal([]byte(value), &decoded))
	body, err := json.Marshal(decoded)
	require.NoError(t, err)
	return string(body)
}
