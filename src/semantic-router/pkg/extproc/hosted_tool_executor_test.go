package extproc

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/google/uuid"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// withHostedToolExecutors names global.router's hosted tool executors.
func withHostedToolExecutors(models ...string) func(string) string {
	return func(cfg string) string {
		return strings.Replace(cfg, "global:\n  router:\n", "global:\n  router:\n    hosted_tool_executors: ["+strings.Join(models, ", ")+"]\n", 1)
	}
}

// withRecipeExecutors names the agent recipe's.
func withRecipeExecutors(models ...string) func(string) string {
	return func(cfg string) string {
		return strings.Replace(cfg, "  - name: agent\n", "  - name: agent\n    hosted_tool_executors: ["+strings.Join(models, ", ")+"]\n", 1)
	}
}

// withChatOnlyExecutors names the chatonly decision's, with its fallback on.
func withChatOnlyExecutors(models ...string) func(string) string {
	return func(cfg string) string {
		return strings.Replace(cfg, "      - name: chatonly\n", "      - name: chatonly\n        hosted_tool_executors: ["+strings.Join(models, ", ")+"]\n"+
			"        fallback: {enabled: true, max_attempts: 3}\n", 1)
	}
}

const chatOnlySearchReason = `no model of decision \"chatonly\" runs the request's web search (%s)`

// requireAnsweredByExecutor checks a call made for the search that routing
// sent to executor, its decision's hosted tool executor, and served answered:
// the client is told which executor and why, chat-only is passed over, and
// Replay names the executor and the model that answered.
func requireAnsweredByExecutor(t *testing.T, answer servedCall, executor, served, toolType string) {
	t.Helper()
	require.Equal(t, http.StatusOK, answer.status, string(answer.body))
	require.NotEqual(t, headers.ResponsePathSearchUnavailable, answer.header.Get("x-vsr-response-path"))
	reason := fmt.Sprintf(chatOnlySearchReason, toolType)
	warnings := answer.header.Get("x-vsr-warnings")
	require.Contains(t, warnings, `hosted_tool_executor;model="`+executor+`";reason="`+reason+`"`)
	require.Contains(t, warnings, fmt.Sprintf(searchUnavailablePassOver, toolType))
	require.NotContains(t, warnings, "search_unavailable;")
	require.Equal(t, served, answer.record.SelectedModel)
	require.Equal(t, &routerreplay.HostedToolExecution{Model: executor, Reason: strings.ReplaceAll(reason, `\"`, `"`)},
		answer.record.RouteDiagnostics.HostedToolExecutor)
	require.NotContains(t, string(answer.body), searchUnavailableText)
}

// Claude Code's WebSearch call on a route where no model searches goes to the
// first hosted tool executor that does, instead of the search's failure, and
// its search comes back in Anthropic's own shape, with the loss accepted or
// not.
func TestAWebSearchCallGoesToAHostedToolExecutor(t *testing.T) {
	for setting, edits := range map[string][]func(string) string{
		"loss accepted":     {withSearchModels, acceptingWebSearchLoss, withHostedToolExecutors("search-claude")},
		"loss not accepted": {withSearchModels, withHostedToolExecutors("search-claude")},
	} {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/stream=%t", setting, stream), func(t *testing.T) {
				answer := newServedModelHarness(t, edits...).
					send(t, "/v1/messages", claudeCodeSearchTurn("CHATONLY Perform a web search for the query: current Go release", stream))
				require.Equal(t, []string{"search-claude"}, answer.called)
				require.Equal(t, []string{`{"max_uses":8,"name":"web_search","type":"web_search_20250305"}`}, sentTools(t, answer.bodies[0]))
				requireAnsweredByExecutor(t, answer, "search-claude", "search-claude", "web_search_20250305")
				require.Contains(t, string(answer.body), `"srvtoolu_1"`)
				require.Contains(t, string(answer.body), "web_search_tool_result")
			})
		}
	}
}

// A Responses call made for the search goes to an executor too: one that
// runs OpenAI's search gets it as written, and one that runs only
// Anthropic's gets it as that tool, its search coming back as a
// web_search_call.
func TestAResponsesSearchCallGoesToAHostedToolExecutor(t *testing.T) {
	body := func(stream bool) string {
		return fmt.Sprintf(`{"model":"vllm-sr/auto","stream":%t,"store":false,"tools":[{"type":"web_search"}],`+
			`"input":[{"role":"user","content":"CHATONLY What is the current Go release?"}]}`, stream)
	}
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("native/stream=%t", stream), func(t *testing.T) {
			answer := newServedModelHarness(t, withSearchModels, withHostedToolExecutors("search-gpt")).send(t, "/v1/responses", body(stream))
			require.Equal(t, []string{"search-gpt"}, answer.called)
			require.Equal(t, []string{`{"type":"web_search"}`}, sentTools(t, answer.bodies[0]))
			requireAnsweredByExecutor(t, answer, "search-gpt", "search-gpt", "web_search")
			require.Contains(t, string(answer.body), `"type":"web_search_call"`)
		})
		t.Run(fmt.Sprintf("translated/stream=%t", stream), func(t *testing.T) {
			answer := newServedModelHarness(t, withSearchModels, withHostedToolExecutors("search-claude")).send(t, "/v1/responses", body(stream))
			require.Equal(t, []string{"search-claude"}, answer.called)
			require.Contains(t, strings.Join(sentTools(t, answer.bodies[0]), ""), `"type":"web_search_20250305"`)
			requireAnsweredByExecutor(t, answer, "search-claude", "search-claude", "web_search")
			require.Contains(t, string(answer.body), `"id":"ws_srvtoolu_1"`)
		})
	}
}

// The executors are tried in their order, past any that cannot run the
// search, and those after the one chosen are its fallback chain.
func TestHostedToolExecutorsAreTriedInOrder(t *testing.T) {
	call := claudeCodeSearchTurn("CHATONLY Perform a web search for the query: current Go release", false)
	t.Run("past executors that cannot search", func(t *testing.T) {
		answer := newServedModelHarness(t, withSearchModels, withHostedToolExecutors("chat-only", "plain-responses", "search-gpt", "search-claude")).
			send(t, "/v1/messages", call)
		require.Equal(t, []string{"search-gpt"}, answer.called)
		require.Contains(t, strings.Join(sentTools(t, answer.bodies[0]), ""), `"type":"web_search"`)
		requireAnsweredByExecutor(t, answer, "search-gpt", "search-gpt", "web_search_20250305")
	})
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("failing over/stream=%t", stream), func(t *testing.T) {
			answer := newServedModelHarness(t, withSearchModels, withChatOnlyExecutors("fail-search-gpt", "search-claude")).
				send(t, "/v1/messages", claudeCodeSearchTurn("CHATONLY Perform a web search for the query: current Go release", stream))
			require.Equal(t, []string{"fail-model", "search-claude"}, answer.called)
			requireAnsweredByExecutor(t, answer, "fail-search-gpt", "search-claude", "web_search_20250305")
			require.Contains(t, answer.header.Get("x-vsr-warnings"), `fallback;model="fail-search-gpt";status=503`)
		})
	}
}

// A decision's list replaces its recipe's, and a recipe's the global one; an
// empty list names no executor, so the call keeps the search's failure, as it
// does when no executor named can search.
func TestHostedToolExecutorsAreOverriddenPerRecipeAndDecision(t *testing.T) {
	call := claudeCodeSearchTurn("CHATONLY Perform a web search for the query: current Go release", false)
	for _, tc := range []struct {
		name  string
		edits []func(string) string
		model string
	}{
		{"the recipe's list replaces the global one", []func(string) string{withHostedToolExecutors("search-gpt"), withRecipeExecutors("search-claude")}, "search-claude"},
		{"the decision's list replaces the recipe's", []func(string) string{withRecipeExecutors("search-claude"), withChatOnlyExecutors("search-gpt")}, "search-gpt"},
		{"an empty list names none", []func(string) string{withHostedToolExecutors("search-claude"), withChatOnlyExecutors()}, ""},
		{"no executor named searches", []func(string) string{withHostedToolExecutors("chat-only", "plain-responses")}, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			answer := newServedModelHarness(t, append([]func(string) string{withSearchModels}, tc.edits...)...).send(t, "/v1/messages", call)
			if tc.model == "" {
				requireSearchAnsweredAsUnavailable(t, answer, "web_search_20250305")
				require.Nil(t, answer.record.RouteDiagnostics.HostedToolExecutor)
				return
			}
			require.Equal(t, []string{tc.model}, answer.called)
			requireAnsweredByExecutor(t, answer, tc.model, tc.model, "web_search_20250305")
		})
	}
}

// A turn that merely carries web search, as every Codex turn does, never
// goes to an executor: whether it searches is the model's call, so its
// decision's model answers, without searching, as before.
func TestATurnThatCarriesWebSearchNeverGoesToAnExecutor(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			answer := newServedModelHarness(t, withSearchModels, acceptingWebSearchLoss, withHostedToolExecutors("search-gpt", "search-claude")).
				send(t, "/v1/responses", codexSearchTurn("CHATONLY What changed in the latest kernel?", stream, ""))
			requireAnsweredWithoutSearch(t, answer, "chat-only")
			require.Equal(t, []string{"chat-only"}, answer.called)
			require.NotContains(t, answer.header.Get("x-vsr-warnings"), "hosted_tool_executor")
			require.Nil(t, answer.record.RouteDiagnostics.HostedToolExecutor)
		})
	}
}

// The executor answers the session's search call without becoming the
// session's model: the session's last model stays its decision's.
func TestAHostedToolExecutorNeverBecomesTheSessionsModel(t *testing.T) {
	sessiontelemetry.ResetLastModelForTesting()
	t.Cleanup(sessiontelemetry.ResetLastModelForTesting)
	h := newServedModelHarness(t, withSearchModels, withHostedToolExecutors("search-claude"))
	session := routing.HeaderField{Name: "x-claude-code-session-id", Value: "executor-session"}
	key := sessionKey(&RequestContext{}, "agent", "executor-session")

	turn := h.send(t, "/v1/messages", `{"model":"vllm-sr/auto","max_tokens":64,"messages":[{"role":"user","content":"CHATONLY What changed in Go?"}]}`, session)
	require.Equal(t, []string{"chat-only"}, turn.called)
	model, _ := sessiontelemetry.GetLastModel(key)
	require.Equal(t, "chat-only", model)

	search := h.send(t, "/v1/messages", claudeCodeSearchTurn("CHATONLY Perform a web search for the query: current Go release", false), session)
	require.Equal(t, []string{"search-claude"}, search.called)
	model, _ = sessiontelemetry.GetLastModel(key)
	require.Equal(t, "chat-only", model, "the executor became the session's model")

	var message struct {
		Content []json.RawMessage `json:"content"`
	}
	require.NoError(t, json.Unmarshal(search.body, &message), string(search.body))
	require.Len(t, message.Content, 3)
}

// A stateless Responses thread keeps the model of its last ordinary turn
// through a search the executor answered, and through the executor's fallback.
func TestAHostedToolExecutorNeverBecomesTheThreadsModel(t *testing.T) {
	for name, executors := range map[string]func(string) string{
		"executor":          withHostedToolExecutors("search-claude"),
		"executor fallback": withChatOnlyExecutors("fail-search-gpt", "search-claude"),
	} {
		t.Run(name, func(t *testing.T) {
			sessiontelemetry.ResetLastModelForTesting()
			t.Cleanup(sessiontelemetry.ResetLastModelForTesting)
			h := newServedModelHarness(t, withSearchModels, executors, func(cfg string) string {
				cfg = strings.Replace(cfg, "  services:", "  services:\n    response_api: {enabled: true, store_backend: memory}", 1)
				return strings.Replace(cfg, "scope: session}", "scope: session, identity: {headers: {agent: thread-id}}}", 1)
			})
			run := uuid.NewString()
			send := func(body string) servedCall {
				return h.send(t, "/v1/responses", body,
					routing.HeaderField{Name: "session-id", Value: run}, routing.HeaderField{Name: "thread-id", Value: run})
			}
			threadModel := func() string {
				ctx := &RequestContext{Headers: map[string]string{"session-id": run, "thread-id": run}, ResponseObjectState: &ResponseObjectState{}}
				ctx.Routing.SelectRecipe(&config.RoutingRecipe{Name: "agent"})
				thread := h.router.openResponseThread(ctx)
				require.NotNil(t, thread)
				return thread.last.Model
			}
			turn := send(`{"model":"vllm-sr/auto","store":false,"input":"CHATONLY hello"}`)
			require.Equal(t, []string{"chat-only"}, turn.called)
			require.Equal(t, "chat-only", threadModel())
			search := send(`{"model":"vllm-sr/auto","store":false,"tools":[{"type":"web_search"}],"input":"CHATONLY What is the current Go release?"}`)
			require.Equal(t, http.StatusOK, search.status, string(search.body))
			require.Contains(t, search.called, "search-claude")
			require.Equal(t, "chat-only", threadModel(), "the executor became the thread's model")
		})
	}
}
