package extproc

import (
	"encoding/json"
	"fmt"
	"net/http"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
)

// requireAnsweredWithoutSearch checks an answer the model gave without the
// web search it cannot run: its call carried no web search, and the client
// is told the tool was dropped, with nobody passed over for it.
func requireAnsweredWithoutSearch(t *testing.T, answer servedCall, model string) {
	t.Helper()
	require.Equal(t, http.StatusOK, answer.status, string(answer.body))
	require.Equal(t, model, answer.called[len(answer.called)-1])
	sent, err := json.Marshal(answer.bodies[len(answer.bodies)-1])
	require.NoError(t, err)
	require.NotContains(t, string(sent), "web_search")
	require.Contains(t, string(answer.body), "ok from "+model)
	warnings := answer.header.Get("x-vsr-warnings")
	require.Contains(t, warnings, `protocol;action=dropped`)
	require.Contains(t, warnings, `field="tools.web_search"`)
	require.NotContains(t, warnings, "passed_over")
	require.Empty(t, answer.record.RouteDiagnostics.PassedOver)
}

// A Codex turn carries web search on every call, which says nothing about
// whether the turn will search, so the tool never chooses the model: on a
// route of Gemma before Haiku, Gemma answers, without searching and with the
// warning, though Haiku runs the search. So does Gemini before Claude.
func TestACodexTurnKeepsTheDecisionsOrder(t *testing.T) {
	for rung, model := range map[string]string{"QUICKFREE": "chat-only", "GEMINICLAUDE": "gemini-chat"} {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/stream=%t", model, stream), func(t *testing.T) {
				answer := newServedModelHarness(t, withSearchModels, acceptingWebSearchLoss).
					send(t, "/v1/responses", codexSearchTurn(rung+" Which Go release is current?", stream, ""))
				requireAnsweredWithoutSearch(t, answer, model)
				require.Equal(t, []string{model}, answer.called)
			})
		}
	}
}

// Without the loss accepted, a Codex turn keeps the refusal it always had:
// the model that cannot search refuses the tool, so selection passes over it
// for the next, which searches as Anthropic's tool.
func TestACodexTurnWithoutTheLossPassesOverAModelThatRefuses(t *testing.T) {
	answer := newServedModelHarness(t, withSearchModels).send(t, "/v1/responses", codexSearchTurn("QUICKFREE Which Go release is current?", false, ""))
	require.Equal(t, http.StatusOK, answer.status, string(answer.body))
	require.Equal(t, []string{"search-claude"}, answer.called)
	require.Contains(t, string(answer.body), translatedCall)
	require.NotContains(t, answer.header.Get("x-vsr-warnings"), "passed_over")
}

// A Codex turn on a route whose first model is a GPT that searches gets the
// search natively, as written.
func TestACodexTurnOnAGPTSearchesNatively(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			answer := newServedModelHarness(t, withSearchModels, acceptingWebSearchLoss).
				send(t, "/v1/responses", codexSearchTurn("GPTCLAUDE Which Linux kernel is the latest stable one?", stream, ""))
			require.Equal(t, http.StatusOK, answer.status, string(answer.body))
			require.Equal(t, []string{"search-gpt"}, answer.called)
			require.Contains(t, sentTools(t, answer.bodies[0]), mustCompactJSON(t, searchToolAsWritten))
			require.Contains(t, string(answer.body), `"action":{"type":"search","query":"latest stable Linux kernel","queries":["latest stable Linux kernel"]}`)
			require.NotContains(t, string(answer.body), "ws_srvtoolu_")
		})
	}
}

// A GPT-first Codex route whose GPT fails upstream fails over in the
// decision's order too: the next model answers, without searching when it
// cannot, though a later one could.
func TestACodexTurnFailsOverInTheDecisionsOrder(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			answer := newServedModelHarness(t, withSearchModels, acceptingWebSearchLoss).
				send(t, "/v1/responses", codexSearchTurn("GPTFIRST Which Go release is current?", stream, ""))
			require.Equal(t, []string{"fail-model", "chat-only"}, answer.called)
			requireAnsweredWithoutSearch(t, answer, "chat-only")
			require.Contains(t, answer.header.Get("x-vsr-warnings"), `fallback;model="fail-search-gpt";status=503`)
		})
	}
}

// A Codex turn on a route where no model can search keeps its first model's
// refusal, naming the setting that accepts the loss; with it accepted, the
// model answers without searching, and the client is told.
func TestACodexTurnOnARouteThatRunsNoSearch(t *testing.T) {
	refused := newServedModelHarness(t, withSearchModels).send(t, "/v1/responses", codexSearchTurn("CHATONLY What changed in the latest kernel?", false, ""))
	require.Equal(t, http.StatusBadRequest, refused.status, string(refused.body))
	require.Contains(t, string(refused.body), `Responses tool type \"web_search\" runs only on a Responses backend that runs hosted tools`)
	require.Contains(t, string(refused.body), "tools.web_search in global.router.allow_lossy_translation")
	require.Empty(t, refused.called)

	for _, stream := range []bool{false, true} {
		answer := newServedModelHarness(t, withSearchModels, acceptingWebSearchLoss).
			send(t, "/v1/responses", codexSearchTurn("CHATONLY What changed in the latest kernel?", stream, ""))
		requireAnsweredWithoutSearch(t, answer, "chat-only")
	}
}

// searchUnavailableReason is why chat-only is passed over for a search call,
// and the route's refusal the client would have got.
const (
	searchUnavailablePassOver = `passed_over;model="chat-only";field="tools.web_search";reason="runs no web search (%s)"`
	searchUnavailableWarning  = `search_unavailable;reason="no model of decision \"chatonly\" runs the request's web search (%s)`
)

// requireSearchAnsweredAsUnavailable checks a search call answered by the
// Router with the search's failure: a 200 on the search_unavailable path, no
// model called, chat-only passed over, and the reason in x-vsr-warnings.
func requireSearchAnsweredAsUnavailable(t *testing.T, answer servedCall, toolType string) {
	t.Helper()
	require.Equal(t, http.StatusOK, answer.status, string(answer.body))
	require.Empty(t, answer.called)
	require.Equal(t, "search_unavailable", answer.header.Get("x-vsr-response-path"))
	warnings := answer.header.Get("x-vsr-warnings")
	require.Contains(t, warnings, fmt.Sprintf(searchUnavailablePassOver, toolType))
	require.Contains(t, warnings, fmt.Sprintf(searchUnavailableWarning, toolType))
	require.Equal(t, []routerreplay.PassedOverCandidate{{Model: "chat-only", Field: "tools.web_search", Reason: "runs no web search (" + toolType + ")"}},
		answer.record.RouteDiagnostics.PassedOver)
	require.Contains(t, string(answer.body), searchUnavailableText)
}

// Claude Code's WebSearch call carries only the search, so a route where no
// model can search never answers it without searching, even with the loss
// accepted: an answer without the search would be made up. The Router answers
// it instead, calling no model, with the search's failure in Anthropic's own
// shape, so Claude Code tells its model the search failed and carries on.
func TestAWebSearchCallOnARouteWithoutASearcherFailsTheSearch(t *testing.T) {
	for setting, edits := range map[string][]func(string) string{
		"loss accepted":     {withSearchModels, acceptingWebSearchLoss},
		"loss not accepted": {withSearchModels},
	} {
		t.Run(setting+"/buffered", func(t *testing.T) {
			answer := newServedModelHarness(t, edits...).send(t, "/v1/messages", claudeCodeSearchTurn("CHATONLY Perform a web search for the query: latest kernel", false))
			requireSearchAnsweredAsUnavailable(t, answer, "web_search_20250305")
			var message struct {
				Type       string            `json:"type"`
				StopReason string            `json:"stop_reason"`
				Content    []json.RawMessage `json:"content"`
			}
			require.NoError(t, json.Unmarshal(answer.body, &message), string(answer.body))
			require.Equal(t, "message", message.Type)
			require.Equal(t, "end_turn", message.StopReason)
			require.Len(t, message.Content, 3, string(answer.body))
			var use struct {
				Type  string            `json:"type"`
				ID    string            `json:"id"`
				Name  string            `json:"name"`
				Input map[string]string `json:"input"`
			}
			require.NoError(t, json.Unmarshal(message.Content[0], &use))
			require.Equal(t, "server_tool_use", use.Type)
			require.Equal(t, "web_search", use.Name)
			require.Equal(t, "latest kernel", use.Input["query"])
			require.JSONEq(t, `{"type":"web_search_tool_result","tool_use_id":"`+use.ID+`","content":{"type":"web_search_tool_result_error","error_code":"unavailable"}}`,
				string(message.Content[1]))
			require.JSONEq(t, `{"type":"text","text":"`+searchUnavailableText+`"}`, string(message.Content[2]))
		})
		t.Run(setting+"/streamed", func(t *testing.T) {
			answer := newServedModelHarness(t, edits...).send(t, "/v1/messages", claudeCodeSearchTurn("CHATONLY Perform a web search for the query: latest kernel", true))
			requireSearchAnsweredAsUnavailable(t, answer, "web_search_20250305")
			var blocks []string
			var result map[string]any
			for _, event := range sseData(t, answer.body) {
				if event["type"] != "content_block_start" {
					continue
				}
				block, _ := event["content_block"].(map[string]any)
				blocks = append(blocks, fmt.Sprint(block["type"]))
				if block["type"] == "web_search_tool_result" {
					result = block
				}
			}
			require.Equal(t, []string{"server_tool_use", "web_search_tool_result", "text"}, blocks)
			requireJSONField(t, result["content"], `{"type":"web_search_tool_result_error","error_code":"unavailable"}`)
			require.Contains(t, string(answer.body), "event: message_stop")
		})
	}
}

// A Responses call made for the search fails it the same way: a failed
// web_search_call, then the text.
func TestAResponsesSearchCallOnARouteWithoutASearcherFailsTheSearch(t *testing.T) {
	body := func(stream bool) string {
		return fmt.Sprintf(`{"model":"vllm-sr/auto","stream":%t,"store":false,"tools":[{"type":"web_search"}],`+
			`"input":[{"role":"user","content":"CHATONLY What changed in the latest kernel?"}]}`, stream)
	}
	buffered := newServedModelHarness(t, withSearchModels, acceptingWebSearchLoss).send(t, "/v1/responses", body(false))
	requireSearchAnsweredAsUnavailable(t, buffered, "web_search")
	var response struct {
		Status string            `json:"status"`
		Output []json.RawMessage `json:"output"`
	}
	require.NoError(t, json.Unmarshal(buffered.body, &response), string(buffered.body))
	require.Equal(t, "completed", response.Status)
	require.Len(t, response.Output, 2, string(buffered.body))
	var call struct {
		Type   string `json:"type"`
		Status string `json:"status"`
		Action struct {
			Query string `json:"query"`
		} `json:"action"`
	}
	require.NoError(t, json.Unmarshal(response.Output[0], &call))
	require.Equal(t, "web_search_call", call.Type)
	require.Equal(t, "failed", call.Status)
	require.Equal(t, "CHATONLY What changed in the latest kernel?", call.Action.Query)

	streamed := newServedModelHarness(t, withSearchModels, acceptingWebSearchLoss).send(t, "/v1/responses", body(true))
	requireSearchAnsweredAsUnavailable(t, streamed, "web_search")
	require.Contains(t, string(streamed.body), `"status":"failed"`)
	require.NotContains(t, string(streamed.body), "response.web_search_call.completed")
	require.Contains(t, string(streamed.body), "event: response.completed")
}

// Claude Code's WebSearch call on a route whose first model cannot search
// reaches the first one that can, which runs Anthropic's search as sent, and
// the client and Replay say why the first was passed over. The model passed
// over is never called.
func TestAWebSearchCallReachesTheFirstCandidateThatRunsIt(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			answer := newServedModelHarness(t, withSearchModels, acceptingWebSearchLoss).
				send(t, "/v1/messages", claudeCodeSearchTurn("QUICKFREE Perform a web search for the query: current Go release", stream))
			require.Equal(t, http.StatusOK, answer.status, string(answer.body))
			require.Equal(t, []string{"search-claude"}, answer.called)
			require.Equal(t, []string{`{"max_uses":8,"name":"web_search","type":"web_search_20250305"}`}, sentTools(t, answer.bodies[0]))
			require.Contains(t, string(answer.body), "srvtoolu_1")
			reason := "runs no web search (web_search_20250305), which search-claude runs"
			require.Contains(t, answer.header.Get("x-vsr-warnings"), `passed_over;model="chat-only";field="tools.web_search";reason="`+reason+`"`)
			require.Equal(t, []routerreplay.PassedOverCandidate{{Model: "chat-only", Field: "tools.web_search", Reason: reason}},
				answer.record.RouteDiagnostics.PassedOver)
		})
	}
}

// A request that carries only a web search and forbids every tool will not
// search, so the tool never chooses the model and is never answered as a
// search that failed: the decision's first model answers without it.
func TestAToolChoiceOfNoneIsNoSearchCall(t *testing.T) {
	const responses = `{"model":"vllm-sr/auto","store":false,"stream":%t,"tools":[{"type":"web_search"}],"tool_choice":"none","input":"%s Sum up our notes."}`
	const messages = `{"model":"vllm-sr/auto","max_tokens":64,"stream":%t,"tools":[{"type":"web_search_20250305","name":"web_search"}],` +
		`"tool_choice":{"type":"none"},"messages":[{"role":"user","content":"%s Sum up our notes."}]}`
	for _, tc := range []struct{ name, path, body, rung, model string }{
		{"no model searches", "/v1/responses", responses, "PLAINRESP", "plain-responses"},
		{"a later model searches", "/v1/responses", responses, "SEARCHEITHER", "plain-responses"},
		{"no model searches for a Messages client", "/v1/messages", messages, "PLAINRESP", "plain-responses"},
		{"a later model searches for a Messages client", "/v1/messages", messages, "QUICKFREE", "chat-only"},
	} {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/stream=%t", tc.name, stream), func(t *testing.T) {
				answer := newServedModelHarness(t, withSearchModels, acceptingWebSearchLoss).send(t, tc.path, fmt.Sprintf(tc.body, stream, tc.rung))
				require.Equal(t, http.StatusOK, answer.status, string(answer.body))
				require.Equal(t, []string{tc.model}, answer.called)
				require.Contains(t, string(answer.body), "ok from "+tc.model)
				require.NotContains(t, string(answer.body), searchUnavailableText)
				require.Empty(t, answer.record.RouteDiagnostics.PassedOver)
			})
		}
	}
}

// A request without hosted tools routes as it always did: the route's first
// model answers, and nothing is passed over.
func TestARequestWithoutHostedToolsRoutesAsBefore(t *testing.T) {
	plain := map[string]string{
		"/v1/responses": `{"model":"vllm-sr/auto","store":false,"tools":[{"type":"function","name":"exec_command","parameters":{"type":"object"}}],` +
			`"input":[{"role":"user","content":"QUICKFREE What changed in Go 1.27?"}]}`,
		"/v1/messages": `{"model":"vllm-sr/auto","max_tokens":64,"messages":[{"role":"user","content":"QUICKFREE What changed in Go 1.27?"}]}`,
	}
	for path, body := range plain {
		t.Run(path, func(t *testing.T) {
			answer := newServedModelHarness(t, withSearchModels, acceptingWebSearchLoss).send(t, path, body)
			require.Equal(t, http.StatusOK, answer.status, string(answer.body))
			require.Equal(t, []string{"chat-only"}, answer.called)
			require.NotContains(t, answer.header.Get("x-vsr-warnings"), "passed_over")
			require.Empty(t, answer.record.RouteDiagnostics.PassedOver)
		})
	}
}
