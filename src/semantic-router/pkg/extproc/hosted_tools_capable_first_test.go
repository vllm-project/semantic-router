package extproc

import (
	"encoding/json"
	"fmt"
	"net/http"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
)

// gemmaPassedOver is how x-vsr-warnings names chat-only, passed over for the
// web search it cannot run, and passedOverInReplay how Replay does.
const gemmaPassedOver = `passed_over;model="chat-only";field="tools.web_search";reason="runs no web search (web_search), which search-claude runs"`

var passedOverInReplay = []routerreplay.PassedOverCandidate{
	{Model: "chat-only", Field: "tools.web_search", Reason: "runs no web search (web_search), which search-claude runs"},
}

// A Codex turn on a route whose first model cannot search, as Gemma before
// Haiku on a free route, goes to the first one that can, which searches as
// Anthropic's tool, whether the operator accepts losing the search or not.
// The model that cannot is never called, and the client and Replay say why it
// was passed over.
func TestCodexSearchesOnTheFirstCandidateThatRunsIt(t *testing.T) {
	for name, edits := range map[string][]func(string) string{
		"loss accepted":     {withSearchModels, acceptingWebSearchLoss},
		"loss not accepted": {withSearchModels},
	} {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/stream=%t", name, stream), func(t *testing.T) {
				answer := newServedModelHarness(t, edits...).send(t, "/v1/responses", codexSearchTurn("QUICKFREE Which Go release is current?", stream, ""))
				require.Equal(t, http.StatusOK, answer.status, string(answer.body))
				require.Equal(t, []string{"search-claude"}, answer.called)
				require.Contains(t, sentTools(t, answer.bodies[0]), `{"name":"web_search","type":"web_search_20250305"}`)
				require.Contains(t, string(answer.body), translatedCall)
				require.Contains(t, answer.header.Get("x-vsr-warnings"), gemmaPassedOver)
				require.Equal(t, passedOverInReplay, answer.record.RouteDiagnostics.PassedOver)
			})
		}
	}
}

// A GPT-first Codex route whose GPT fails upstream fails over past the model
// that cannot search to the next one that can, which still searches. The
// model passed over is never visited, so it neither takes the call's place in
// the chain nor counts as a failure of its backend.
func TestCodexFailsOverToTheNextCandidateThatRunsIt(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			h := newServedModelHarness(t, withSearchModels, acceptingWebSearchLoss)
			answer := h.send(t, "/v1/responses", codexSearchTurn("GPTFIRST Which Go release is current?", stream, ""))
			require.Equal(t, http.StatusOK, answer.status, string(answer.body))
			require.Equal(t, []string{"fail-model", "search-claude"}, answer.called)
			require.Contains(t, string(answer.body), translatedCall)
			warnings := answer.header.Get("x-vsr-warnings")
			require.Contains(t, warnings, `fallback;model="fail-search-gpt";status=503`)
			require.Contains(t, warnings, `passed_over;model="chat-only";field="tools.web_search";reason="runs no web search (web_search), which fail-search-gpt runs"`)

			var chain fallback.ExecutionRecord
			require.NoError(t, json.Unmarshal([]byte(fallbackOutcome(t, answer.record)["execution_record"]), &chain))
			require.NotContains(t, chain.VisitedModels, "chat-only")
			require.Empty(t, chain.Skipped)
			for _, attempt := range chain.Attempts {
				require.NotEqual(t, "chat-only", attempt.Model)
			}
			require.Equal(t, fallback.StateClosed, h.router.FallbackOrchestrator.CircuitBreaker().GetState("fake-chat-only"))
		})
	}
}

// A Codex turn on a route where no model can search, as a Gemini-only one,
// is refused, naming the setting that accepts the loss. With it accepted,
// the model answers without searching, and the client is told.
func TestCodexOnARouteThatRunsNoSearch(t *testing.T) {
	refused := newServedModelHarness(t, withSearchModels).send(t, "/v1/responses", codexSearchTurn("CHATONLY What changed in the latest kernel?", false, ""))
	require.Equal(t, http.StatusBadRequest, refused.status, string(refused.body))
	require.Contains(t, string(refused.body), `no model of decision \"chatonly\" runs the request's web search (web_search)`)
	require.Contains(t, string(refused.body), "tools.web_search in global.router.allow_lossy_translation")
	require.Empty(t, refused.called)

	for _, stream := range []bool{false, true} {
		dropped := newServedModelHarness(t, withSearchModels, acceptingWebSearchLoss).
			send(t, "/v1/responses", codexSearchTurn("CHATONLY What changed in the latest kernel?", stream, ""))
		require.Equal(t, http.StatusOK, dropped.status, string(dropped.body))
		require.Equal(t, []string{"chat-only"}, dropped.called)
		sent, err := json.Marshal(dropped.bodies[0])
		require.NoError(t, err)
		require.NotContains(t, string(sent), "web_search")
		require.Contains(t, string(dropped.body), "ok from chat-only")
		warnings := dropped.header.Get("x-vsr-warnings")
		require.Contains(t, warnings, `protocol;action=dropped`)
		require.Contains(t, warnings, `field="tools.web_search"`)
		require.NotContains(t, warnings, "passed_over")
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
// reaches the first one that can, which runs Anthropic's search as sent.
func TestAWebSearchCallReachesTheFirstCandidateThatRunsIt(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			answer := newServedModelHarness(t, withSearchModels, acceptingWebSearchLoss).
				send(t, "/v1/messages", claudeCodeSearchTurn("QUICKFREE Perform a web search for the query: current Go release", stream))
			require.Equal(t, http.StatusOK, answer.status, string(answer.body))
			require.Equal(t, []string{"search-claude"}, answer.called)
			require.Equal(t, []string{`{"max_uses":8,"name":"web_search","type":"web_search_20250305"}`}, sentTools(t, answer.bodies[0]))
			require.Contains(t, string(answer.body), "srvtoolu_1")
			require.Contains(t, answer.header.Get("x-vsr-warnings"),
				`passed_over;model="chat-only";field="tools.web_search";reason="runs no web search (web_search_20250305), which search-claude runs"`)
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
