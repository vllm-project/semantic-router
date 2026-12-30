package extproc

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

// writeAnthropicSearchAnswer answers a Messages request as an
// Anthropic-compatible gateway does: with a web search and an answer citing
// it when the request declares Anthropic's web search, and plainly otherwise.
func writeAnthropicSearchAnswer(w http.ResponseWriter, r *http.Request, body map[string]any) {
	if !strings.HasSuffix(r.URL.Path, "/messages") {
		http.NotFound(w, r)
		return
	}
	searches := false
	tools, _ := body["tools"].([]any)
	for _, tool := range tools {
		if definition, _ := tool.(map[string]any); definition["type"] == "web_search_20250305" {
			searches = true
		}
	}
	content := `[{"type":"text","text":"ok from search-claude"}]`
	if searches {
		content = `[` + serverToolCall + `,` + serverToolResult + `,` + serverToolCited + `]`
	}
	if body["stream"] != true {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(w, `{"id":"msg_claude_1","type":"message","role":"assistant","model":"search-claude","content":%s,`+
			`"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":20,"output_tokens":10,"server_tool_use":{"web_search_requests":1}}}`, content)
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	event := func(data string) {
		var typed struct {
			Type string `json:"type"`
		}
		_ = json.Unmarshal([]byte(data), &typed)
		_, _ = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", typed.Type, data)
		w.(http.Flusher).Flush()
	}
	event(`{"type":"message_start","message":{"id":"msg_claude_1","type":"message","role":"assistant","model":"search-claude","content":[],` +
		`"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":20,"output_tokens":1}}}`)
	if searches {
		event(`{"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{}}}`)
		event(`{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"query\":\"current Go release\"}"}}`)
		event(`{"type":"content_block_stop","index":0}`)
		event(`{"type":"content_block_start","index":1,"content_block":` + serverToolResult + `}`)
		event(`{"type":"content_block_stop","index":1}`)
		event(`{"type":"content_block_start","index":2,"content_block":{"type":"text","text":"","citations":[]}}`)
		event(`{"type":"content_block_delta","index":2,"delta":{"type":"citations_delta","citation":` + serverToolCitation + `}}`)
		event(`{"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"Go 1.27.4 is current."}}`)
		event(`{"type":"content_block_stop","index":2}`)
	} else {
		event(`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`)
		event(`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok from search-claude"}}`)
		event(`{"type":"content_block_stop","index":0}`)
	}
	event(`{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":10,"server_tool_use":{"web_search_requests":1}}}`)
	event(`{"type":"message_stop"}`)
}

// claudeCodeSearchTurn is the call Claude Code 2.1.325's WebSearch tool makes:
// one query, with Anthropic's web search the only tool.
func claudeCodeSearchTurn(text string, stream bool) string {
	return fmt.Sprintf(`{"model":"vllm-sr/auto","max_tokens":1024,"stream":%t,`+
		`"tools":[{"type":"web_search_20250305","name":"web_search","max_uses":8}],"messages":[{"role":"user","content":%q}]}`, stream, text)
}

// sseData decodes the data of each server-sent event in a stream.
func sseData(t *testing.T, body []byte) []map[string]any {
	t.Helper()
	var events []map[string]any
	for _, line := range strings.Split(string(body), "\n") {
		data, found := strings.CutPrefix(line, "data: ")
		if !found || data == "[DONE]" {
			continue
		}
		var event map[string]any
		require.NoError(t, json.Unmarshal([]byte(data), &event), data)
		events = append(events, event)
	}
	return events
}

func requireJSONField(t *testing.T, value any, want string) {
	t.Helper()
	got, err := json.Marshal(value)
	require.NoError(t, err)
	require.JSONEq(t, want, string(got))
}

const (
	translatedCall = `{"id":"ws_srvtoolu_1","type":"web_search_call","status":"completed","action":{"type":"search","query":"current Go release",` +
		`"queries":["current Go release"],"sources":[{"type":"url","url":"https://go.dev/doc/devel/release"}]}}`
	translatedCitation = `{"type":"url_citation","url":"https://go.dev/doc/devel/release","title":"Go","start_index":0,"end_index":21}`
)

// Codex's web search on a Claude rung reaches it as Anthropic's tool, and
// Claude's search comes back as OpenAI's: one web_search_call with its query
// and the results as its sources, and the citation as an annotation spanning
// the text it cites, buffered and with each of OpenAI's events, streamed.
func TestCodexSearchesOnAClaudeRung(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			h := newServedModelHarness(t, withSearchModels)
			answer := h.send(t, "/v1/responses", codexSearchTurn("SEARCHCLAUDE Which Go release is current?", stream, ""))
			require.Equal(t, http.StatusOK, answer.status, string(answer.body))
			require.Equal(t, []string{"search-claude"}, answer.called)
			require.Contains(t, sentTools(t, answer.bodies[0]), `{"name":"web_search","type":"web_search_20250305"}`)
			require.Contains(t, answer.header.Get("x-vsr-warnings"), "tools.web_search")

			body := string(answer.body)
			require.Contains(t, body, translatedCall)
			require.Contains(t, body, translatedCitation)
			require.NotContains(t, body, "server_tool_use", "Anthropic's blocks reached a Responses client")
			require.NotContains(t, body, "encrypted_index", "Anthropic's citations reached a Responses client")
			if !stream {
				return
			}
			order := []string{
				"response.output_item.added", "response.web_search_call.in_progress", "response.web_search_call.searching",
				"response.web_search_call.completed", "response.output_item.done", "response.output_text.delta",
				"response.output_text.annotation.added", "response.output_text.done", "response.completed",
			}
			last := -1
			for _, eventType := range order {
				at := strings.Index(body[last+1:], "event: "+eventType+"\n")
				require.GreaterOrEqual(t, at, 0, "%s is missing or out of order in %s", eventType, body)
				last += at + 1
			}
			require.Contains(t, body, `"item":{"id":"ws_srvtoolu_1","type":"web_search_call","status":"in_progress"}`)
		})
	}
}

// Claude Code's web search on a GPT rung reaches it as OpenAI's tool, asking
// for the sources, and GPT's search comes back as Anthropic's: the call with
// its query, the result listing each source, and the citation quoting the
// text it spans. A buffered result titles each source by its citation; a
// stream has none by then, and titles it by its URL.
func TestClaudeCodeSearchesOnAGPTRung(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			h := newServedModelHarness(t, withSearchModels)
			answer := h.send(t, "/v1/messages", claudeCodeSearchTurn("SEARCHGPT Perform a web search for the query: latest stable Linux kernel", stream))
			require.Equal(t, http.StatusOK, answer.status, string(answer.body))
			require.Equal(t, []string{"search-gpt"}, answer.called)
			require.Equal(t, []string{`{"type":"web_search"}`}, sentTools(t, answer.bodies[0]))
			require.Contains(t, answer.bodies[0]["include"], "web_search_call.action.sources")

			call := `{"type":"server_tool_use","id":"srvtoolu_ws_search_1","name":"web_search","input":{"query":"latest stable Linux kernel"}}`
			citation := `{"type":"web_search_result_location","url":"https://www.kernel.org/","title":"The Linux Kernel Archives","cited_text":"Linux 7.2","encrypted_index":""}`
			title := "The Linux Kernel Archives"
			if stream {
				title = "https://www.kernel.org/"
			}
			result := `{"type":"web_search_tool_result","tool_use_id":"srvtoolu_ws_search_1","content":[` +
				`{"type":"web_search_result","title":"` + title + `","url":"https://www.kernel.org/","encrypted_content":""}]}`
			if !stream {
				var message struct {
					Content []json.RawMessage `json:"content"`
				}
				require.NoError(t, json.Unmarshal(answer.body, &message), string(answer.body))
				require.Len(t, message.Content, 3, string(answer.body))
				require.JSONEq(t, call, string(message.Content[0]))
				require.JSONEq(t, result, string(message.Content[1]))
				require.JSONEq(t, `{"type":"text","text":"`+searchAnswerText+`","citations":[`+citation+`]}`, string(message.Content[2]))
				return
			}
			var blocks []string
			var query, citations []any
			for _, event := range sseData(t, answer.body) {
				switch event["type"] {
				case "content_block_start":
					block, _ := event["content_block"].(map[string]any)
					blocks = append(blocks, fmt.Sprint(block["type"]))
					if block["type"] == "web_search_tool_result" {
						requireJSONField(t, block, result)
					}
				case "content_block_delta":
					delta, _ := event["delta"].(map[string]any)
					switch delta["type"] {
					case "input_json_delta":
						query = append(query, delta["partial_json"])
					case "citations_delta":
						citations = append(citations, delta["citation"])
					}
				}
			}
			require.Equal(t, []string{"server_tool_use", "web_search_tool_result", "text"}, blocks)
			require.Equal(t, []any{`{"query":"latest stable Linux kernel"}`}, query)
			require.Len(t, citations, 1)
			requireJSONField(t, citations[0], citation)
		})
	}
}

// Codex sends back each search it got. One the Router translated reaches no
// backend: OpenAI does not know it, and Anthropic needs its own encrypted
// results. GPT's own reaches GPT only. A Claude rung gets the answers without
// their URL citations, which it takes only from its own search.
func TestSearchHistoryOnTheNextTurn(t *testing.T) {
	answerItem := `{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Go 1.27.4 is current.","annotations":[` + translatedCitation + `]}]}`
	history := `{"role":"user","content":"Which Go release is current?"},` + translatedCall + `,` + answerItem + `,` + searchCallItem + `,`
	for rung, model := range map[string]string{"SEARCHGPT": "search-gpt", "SEARCHCLAUDE": "search-claude"} {
		t.Run(model, func(t *testing.T) {
			answer := newServedModelHarness(t, withSearchModels).send(t, "/v1/responses", codexSearchTurn(rung+" And the one before it?", false, history))
			require.Equal(t, http.StatusOK, answer.status, string(answer.body))
			require.Equal(t, []string{model}, answer.called)
			sent, err := json.Marshal(answer.bodies[0])
			require.NoError(t, err)
			require.NotContains(t, string(sent), "ws_srvtoolu_1")
			require.Contains(t, string(sent), "Go 1.27.4 is current.")
			if model == "search-gpt" {
				require.Contains(t, string(sent), `"id":"ws_search_1"`)
				require.Contains(t, string(sent), "url_citation")
				return
			}
			require.NotContains(t, string(sent), "ws_search_1")
			require.NotContains(t, string(sent), "url_citation")
			require.NotContains(t, string(sent), "citations")
			require.Contains(t, answer.header.Get("x-vsr-warnings"), "content.citations")
		})
	}
}

// A Messages client sends back the reply of a search the Router translated
// from GPT's as it received it. The next backend gets the answer without the
// search and without the citations the Router wrote for it, whose
// encrypted_index only Anthropic can fill, and x-vsr-warnings reports each of
// the two drops once: on a GPT or a Claude rung that searches itself, and on
// a Chat model server in a turn without the tool.
func TestMessagesClientReplaysTranslatedSearchHistory(t *testing.T) {
	question := "SEARCHGPT Perform a web search for the query: latest stable Linux kernel"
	searchTool := `"tools":[{"type":"web_search_20250305","name":"web_search","max_uses":8}],`
	for _, backend := range []struct{ rung, model, tools, turns, answer string }{
		{
			"SEARCHGPT", "search-gpt", searchTool, "input",
			`{"type":"message","role":"assistant","phase":"final_answer","content":[{"type":"output_text","text":"` + searchAnswerText + `","annotations":[]}]}`,
		},
		{"SEARCHCLAUDE", "search-claude", searchTool, "messages", `{"role":"assistant","content":[{"type":"text","text":"` + searchAnswerText + `"}]}`},
		{"CHATONLY", "chat-only", "", "messages", `{"role":"assistant","content":"` + searchAnswerText + `"}`},
	} {
		t.Run(backend.model, func(t *testing.T) {
			h := newServedModelHarness(t, withSearchModels)
			first := h.send(t, "/v1/messages", claudeCodeSearchTurn(question, false))
			require.Equal(t, http.StatusOK, first.status, string(first.body))
			require.Equal(t, []string{"search-gpt"}, first.called)
			var reply struct {
				Content json.RawMessage `json:"content"`
			}
			require.NoError(t, json.Unmarshal(first.body, &reply), string(first.body))
			require.Contains(t, string(reply.Content), `"id":"srvtoolu_ws_search_1"`)
			require.Contains(t, string(reply.Content), `"encrypted_index":""`)

			next := fmt.Sprintf(`{"model":"vllm-sr/auto","max_tokens":1024,%s"messages":[{"role":"user","content":%q},`+
				`{"role":"assistant","content":%s},{"role":"user","content":%q}]}`,
				backend.tools, question, reply.Content, backend.rung+" And the one before it?")
			answer := h.send(t, "/v1/messages", next)
			require.Equal(t, http.StatusOK, answer.status, string(answer.body))
			require.Equal(t, []string{backend.model}, answer.called)
			turns, _ := answer.bodies[0][backend.turns].([]any)
			require.Len(t, turns, 3)
			requireJSONField(t, turns[1], backend.answer)
			warnings := strings.Join(answer.header.Values("x-vsr-warnings"), ", ")
			require.Equal(t, 1, strings.Count(warnings, `field="content.server_tool"`), warnings)
			require.Equal(t, 1, strings.Count(warnings, `field="content.citations"`), warnings)
			require.Contains(t, warnings, droppedFieldWarning("citations the Router wrote for a translated search are left out with it; the cited text stays", "content.citations"))
		})
	}
}

// The same reply sent back after a turn with Anthropic's own search. A Claude
// rung keeps that turn whole, with its search and its citation, and gets the
// translated turn as text. A GPT rung reads neither search: both answers
// reach it as text, and x-vsr-warnings reports the history it cannot read
// beside the two drops.
func TestMessagesClientReplaysTranslatedSearchAfterAnthropicsOwn(t *testing.T) {
	own := `[` + serverToolCall + `,` + serverToolResult + `,` + serverToolCited + `]`
	unread := "server tool calls, results and citations left out for a backend that cannot read them"
	responsesText := func(text string) string {
		return `{"type":"message","role":"assistant","phase":"final_answer","content":[{"type":"output_text","text":"` + text + `","annotations":[]}]}`
	}
	for _, backend := range []struct {
		rung, model, turns, ownTurn, translatedTurn string
		unread                                      int
	}{
		{
			"SEARCHCLAUDE", "search-claude", "messages", `{"role":"assistant","content":` + own + `}`,
			`{"role":"assistant","content":[{"type":"text","text":"` + searchAnswerText + `"}]}`, 0,
		},
		{"SEARCHGPT", "search-gpt", "input", responsesText("Go 1.27.4 is current."), responsesText(searchAnswerText), 1},
	} {
		t.Run(backend.model, func(t *testing.T) {
			h := newServedModelHarness(t, withSearchModels)
			searched := h.send(t, "/v1/messages", claudeCodeSearchTurn("SEARCHGPT Which Linux kernel is current?", false))
			require.Equal(t, http.StatusOK, searched.status, string(searched.body))
			require.Equal(t, []string{"search-gpt"}, searched.called)
			var reply struct {
				Content json.RawMessage `json:"content"`
			}
			require.NoError(t, json.Unmarshal(searched.body, &reply), string(searched.body))
			require.Contains(t, string(reply.Content), `"id":"srvtoolu_ws_search_1"`)
			require.Contains(t, string(reply.Content), `"encrypted_index":""`)
			next := fmt.Sprintf(`{"model":"vllm-sr/auto","max_tokens":1024,"messages":[{"role":"user","content":"Which Go release is current?"},`+
				`{"role":"assistant","content":%s},{"role":"user","content":"Which Linux kernel is current?"},{"role":"assistant","content":%s},`+
				`{"role":"user","content":%q}]}`, own, reply.Content, backend.rung+" What came before?")
			answer := h.send(t, "/v1/messages", next)
			require.Equal(t, http.StatusOK, answer.status, string(answer.body))
			require.Equal(t, []string{backend.model}, answer.called)
			turns, _ := answer.bodies[0][backend.turns].([]any)
			require.Len(t, turns, 5)
			requireJSONField(t, turns[1], backend.ownTurn)
			requireJSONField(t, turns[3], backend.translatedTurn)
			warnings := strings.Join(answer.header.Values("x-vsr-warnings"), ", ")
			require.Equal(t, 1+backend.unread, strings.Count(warnings, `field="content.server_tool"`), warnings)
			require.Equal(t, backend.unread, strings.Count(warnings, unread), warnings)
			require.Equal(t, 1, strings.Count(warnings, `field="content.citations"`), warnings)
		})
	}
}
