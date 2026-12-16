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

// Claude Code's WebSearch call carries only the search, so a route where no
// model can search refuses it, even with the loss accepted: an answer without
// the search would be made up. No model is called.
func TestAWebSearchCallIsNeverAnsweredWithoutSearching(t *testing.T) {
	calls := map[string]string{
		"buffered": claudeCodeSearchTurn("CHATONLY Perform a web search for the query: latest kernel", false),
		"streamed": claudeCodeSearchTurn("CHATONLY Perform a web search for the query: latest kernel", true),
	}
	for name, body := range calls {
		for setting, edits := range map[string][]func(string) string{
			"loss accepted":     {withSearchModels, acceptingWebSearchLoss},
			"loss not accepted": {withSearchModels},
		} {
			t.Run(name+"/"+setting, func(t *testing.T) {
				refused := newServedModelHarness(t, edits...).send(t, "/v1/messages", body)
				require.Equal(t, http.StatusBadRequest, refused.status, string(refused.body))
				require.Contains(t, string(refused.body), `no model of decision \"chatonly\" runs the request's web search (web_search_20250305)`)
				require.Contains(t, string(refused.body), "tools.web_search in allow_lossy_translation never drops a tool the request is made for")
				require.Empty(t, refused.called)
			})
		}
	}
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
