package extproc

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

// reasoningModels are GPTs behind a gateway in front of OpenAI's models that
// reason before they search: reason-gpt, whose model declares no reasoning
// continuity, and continuity-gpt, whose model does.
const reasoningModels = `    - name: reason-gpt
      provider_model_id: reason-gpt
      api_format: responses
      capabilities: [chat, tools, streaming, server_tools]
      backend_refs: [{name: fake-reason-gpt, endpoint: BACKEND, protocol: http, provider: openai-compatible}]
    - name: continuity-gpt
      provider_model_id: continuity-gpt
      api_format: responses
      capabilities: [chat, tools, streaming, server_tools, reasoning_continuity]
      backend_refs: [{name: fake-continuity-gpt, endpoint: BACKEND, protocol: http, provider: openai-compatible}]
`

const reasoningSignals = `        - {name: reasongpt, operator: OR, keywords: ["REASONGPT"], case_sensitive: true}
        - {name: continuitygpt, operator: OR, keywords: ["CONTINUITYGPT"], case_sensitive: true}
        - {name: failclaude, operator: OR, keywords: ["FAILCLAUDE"], case_sensitive: true}
`

const reasoningDecisions = `      - name: reasongpt
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: reasongpt}]}
        modelRefs: [{model: reason-gpt}]
      - name: continuitygpt
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: continuitygpt}]}
        modelRefs: [{model: continuity-gpt}]
      - name: failclaude
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: failclaude}]}
        modelRefs: [{model: fail-search-gpt}, {model: search-claude}]
        fallback: {enabled: true, max_attempts: 2}
`

// withReasoningModels adds reasoningModels and their decisions to a config
// withSearchModels already extended.
func withReasoningModels(cfg string) string {
	cfg = strings.Replace(cfg, "entrypoints:\n", strings.ReplaceAll(reasoningModels, "BACKEND", servedBackendAddress(cfg))+"entrypoints:\n", 1)
	return strings.Replace(cfg, "    decisions:\n", reasoningSignals+"    decisions:\n"+reasoningDecisions, 1)
}

// searchTurnHistory is the step in which a GPT reasoned, searched and
// answered with a citation, as Codex sends it back on its next call.
const searchTurnHistory = `{"role":"user","content":"What is the latest stable Linux kernel?"},` +
	`{"type":"reasoning","id":"rs_reason_1","summary":[],"encrypted_content":"gAAAAB-reason-1"},` +
	`{"type":"web_search_call","id":"ws_reason_1","status":"completed","action":{"type":"search","query":"latest stable Linux kernel"}},` +
	`{"type":"message","id":"msg_reason_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Linux 7.2 is the latest stable kernel.",` +
	`"annotations":[{"type":"url_citation","url":"https://www.kernel.org/","title":"The Linux Kernel Archives","start_index":0,"end_index":9}]}]},`

// pairingRefusal is OpenAI's answer to a web_search_call whose reasoning item
// a request leaves out.
const pairingRefusal = `{"error":{"message":"Item 'ws_reason_1' of type 'web_search_call' was provided without its required 'reasoning' item: 'rs_reason_1'.","type":"invalid_request_error","param":"input","code":null}}`

// writeReasoningSearchAnswer answers as OpenAI's Responses API does after a
// reasoning model's search: it refuses a web_search_call no reasoning item
// precedes, and otherwise answers plainly.
func writeReasoningSearchAnswer(w http.ResponseWriter, r *http.Request, body map[string]any, model string) {
	input, _ := body["input"].([]any)
	reasoned := false
	for _, entry := range input {
		item, _ := entry.(map[string]any)
		switch {
		case item["type"] == "reasoning":
			reasoned = true
		case item["type"] == "web_search_call" && item["id"] != nil && !reasoned:
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(pairingRefusal))
			return
		}
	}
	writeResponsesSearchAnswer(w, r, body, model)
}

// responsesItemTypes names each input item a backend call carried by its
// type, and each message by its role.
func responsesItemTypes(t *testing.T, call map[string]any) []string {
	t.Helper()
	input, _ := call["input"].([]any)
	types := make([]string, 0, len(input))
	for _, entry := range input {
		item, _ := entry.(map[string]any)
		kind, _ := item["type"].(string)
		if role, _ := item["role"].(string); kind == "" || kind == "message" {
			kind = role
		}
		types = append(types, kind)
	}
	return types
}

// Codex's call after a search on a GPT whose backend does not receive the
// encrypted reasoning reaches it without the search and its citation, which
// OpenAI refuses without the reasoning item that produced them, and the
// response says so. Its answer stays in the history.
func TestAReplayedSearchNeverReachesAResponsesBackendWithoutItsReasoning(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			h := newServedModelHarness(t, withSearchModels, withReasoningModels)
			answer := h.send(t, "/v1/responses", codexSearchTurn("REASONGPT And the release before it?", stream, searchTurnHistory))
			require.Equal(t, http.StatusOK, answer.status, string(answer.body))
			require.Equal(t, []string{"reason-gpt"}, answer.called)
			sent, err := json.Marshal(answer.bodies[0])
			require.NoError(t, err)
			require.NotContains(t, string(sent), "web_search_call")
			require.Contains(t, string(sent), "url_citation", "the answer keeps the citation, which names its URL")
			require.NotContains(t, string(sent), "gAAAAB-reason-1")
			require.Contains(t, string(sent), "Linux 7.2 is the latest stable kernel.")
			require.Equal(t, []string{"user", "assistant", "user"}, responsesItemTypes(t, answer.bodies[0]))
			warnings := answer.header.Get("x-vsr-warnings")
			require.Contains(t, warnings, `field="content.server_tool"`)
			require.Contains(t, warnings, `field="include"`)
			require.Contains(t, string(answer.body), "ok from reason-gpt")
		})
	}
}

// A model whose capabilities list reasoning_continuity gets the encrypted
// reasoning back, and with it the search that reasoning produced.
func TestAModelThatDeclaresReasoningContinuityGetsItsSearchBack(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			h := newServedModelHarness(t, withSearchModels, withReasoningModels)
			answer := h.send(t, "/v1/responses", codexSearchTurn("CONTINUITYGPT And the release before it?", stream, searchTurnHistory))
			require.Equal(t, http.StatusOK, answer.status, string(answer.body))
			require.Equal(t, []string{"continuity-gpt"}, answer.called)
			require.Equal(t, []string{"user", "reasoning", "web_search_call", "assistant", "user"}, responsesItemTypes(t, answer.bodies[0]))
			sent, err := json.Marshal(answer.bodies[0])
			require.NoError(t, err)
			require.Contains(t, string(sent), `"encrypted_content":"gAAAAB-reason-1"`)
			require.Contains(t, string(sent), `"id":"ws_reason_1"`)
			require.Equal(t, []any{"reasoning.encrypted_content"}, answer.bodies[0]["include"])
			require.NotContains(t, answer.header.Get("x-vsr-warnings"), "content.server_tool")
		})
	}
}

// When the GPT fails, the turn after a search fails over to Claude, which
// gets the history without the GPT's search and reasoning, and answers.
func TestACodexTurnAfterASearchFailsOverToClaude(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			h := newServedModelHarness(t, withSearchModels, withReasoningModels)
			answer := h.send(t, "/v1/responses", codexSearchTurn("FAILCLAUDE And the release before it?", stream, searchTurnHistory))
			require.Equal(t, http.StatusOK, answer.status, string(answer.body))
			require.Equal(t, []string{"fail-model", "search-claude"}, answer.called)
			sent, err := json.Marshal(answer.bodies[1])
			require.NoError(t, err)
			for _, gone := range []string{"ws_reason_1", "gAAAAB-reason-1", `"thinking"`} {
				require.NotContains(t, string(sent), gone)
			}
			require.Contains(t, string(sent), "Linux 7.2 is the latest stable kernel.")
		})
	}
}
