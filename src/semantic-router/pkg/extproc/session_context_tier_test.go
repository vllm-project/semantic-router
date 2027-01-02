package extproc

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// agentSession is one coding-agent conversation through a mixed-tier
// gateway: each turn resends the whole conversation, as agents do, under the
// session id the agent declares, if any.
type agentSession struct {
	t       *testing.T
	g       *mixedTierGateway
	id      string
	model   string
	headers map[string]string
	history []map[string]any
}

func newAgentSession(t *testing.T, g *mixedTierGateway, id string) *agentSession {
	return &agentSession{t: t, g: g, id: id, model: "vllm-sr/auto"}
}

// turn sends prompt with an output limit of limit tokens, and returns the
// model that served it; "" for a refused turn.
func (s *agentSession) turn(prompt string, limit int) string {
	s.t.Helper()
	model, _ := s.send(prompt, limit, false)
	return model
}

// toolTurn is turn continuing from a tool call the agent made for prompt and
// the call's result, as an agent's tool loop does.
func (s *agentSession) toolTurn(prompt string, limit int) string {
	s.t.Helper()
	model, _ := s.send(prompt, limit, true)
	return model
}

// send sends a turn and returns the model that served it and the response.
func (s *agentSession) send(prompt string, limit int, toolLoop bool) (string, *httptest.ResponseRecorder) {
	s.t.Helper()
	messages := append(append([]map[string]any(nil), s.history...), map[string]any{"role": "user", "content": prompt})
	request := map[string]any{"model": s.model, "max_tokens": limit, "messages": messages}
	if toolLoop {
		call := fmt.Sprintf("call_%d", len(messages))
		messages = append(messages,
			map[string]any{"role": "assistant", "content": nil, "tool_calls": []map[string]any{{
				"id": call, "type": "function", "function": map[string]any{"name": "read_file", "arguments": `{"path":"main.go"}`},
			}}},
			map[string]any{"role": "tool", "tool_call_id": call, "content": "package main"})
		request["messages"] = messages
		request["tools"] = []map[string]any{{"type": "function", "function": map[string]any{
			"name": "read_file", "description": "Read a file",
			"parameters": map[string]any{"type": "object", "properties": map[string]any{"path": map[string]any{"type": "string"}}},
		}}}
	}
	body, err := json.Marshal(request)
	require.NoError(s.t, err)
	sessionHeaders := map[string]string{}
	for name, value := range s.headers {
		sessionHeaders[name] = value
	}
	if s.id != "" {
		sessionHeaders[headers.VSRSessionID] = s.id
	}
	resp := s.g.post("/v1/chat/completions", string(body), sessionHeaders)
	served := s.g.served(s.t)
	if resp.Code == http.StatusOK {
		messages = append(messages, map[string]any{"role": "assistant", "content": "Done."})
		s.history = messages
	}
	return served, resp
}

// withSessionLock turns on the opt-in session lock: Router Learning's
// protection at session scope, without adaptation.
func withSessionLock(document string) string {
	return document + `global:
  router:
    learning:
      enabled: true
      adaptation: {enabled: false}
      protection: {enabled: true, scope: session}
`
}

// codingTask is a turn of an agent's task whose prompt the proxy tokenizer
// counts at about tokens.
func codingTask(t *testing.T, tokens int) string {
	t.Helper()
	return promptOfTokens(t, tokens)
}

func resetSessionMemory(t *testing.T) {
	t.Helper()
	reset := func() {
		sessiontelemetry.ResetRouterSessionMemoryForTesting()
		sessiontelemetry.ResetLastModelForTesting()
	}
	reset()
	t.Cleanup(reset)
}

// The reported session: a turn whose 128,000-token output limit only the 1M
// model holds lands there; the agent then lowers its limit to 8,192 tokens,
// as the report's workaround does, which the 135,168-token model would also
// hold. The session stays on the 1M tier for the rest of its turns instead of
// dropping to the smaller window mid-conversation.
func TestSessionKeepsItsContextTierAcrossTurns(t *testing.T) {
	for mode, adapter := range looperAdapters {
		t.Run(mode, func(t *testing.T) {
			resetSessionMemory(t)
			g := newMixedTierGateway(t, adapter, nil)
			session := newAgentSession(t, g, "agent-"+mode)
			require.Equal(t, "deepseek", session.turn(codingTask(t, reportedInputTokens), reportedOutputTokens))
			for turn := 2; turn <= 5; turn++ {
				require.Equal(t, "deepseek", session.turn(fmt.Sprintf("Step %d: fix the failing test.", turn), 8_192), "turn %d", turn)
			}
		})
	}
}

// Another session's tier is its own: a new session with a request the small
// window holds starts on the decision's first candidate, while the session
// on the 1M tier stays there.
func TestSessionContextTierStaysInItsSession(t *testing.T) {
	for mode, adapter := range looperAdapters {
		t.Run(mode, func(t *testing.T) {
			resetSessionMemory(t)
			g := newMixedTierGateway(t, adapter, nil)
			wide := newAgentSession(t, g, "wide-"+mode)
			small := newAgentSession(t, g, "small-"+mode)
			require.Equal(t, "deepseek", wide.turn(codingTask(t, reportedInputTokens), reportedOutputTokens))
			require.Equal(t, "kimi", small.turn(codingTask(t, reportedInputTokens), 8_192))
			require.Equal(t, "deepseek", wide.turn("Run the tests again.", 8_192))
			require.Equal(t, "kimi", small.turn("Run the tests again.", 8_192))
		})
	}
}

// A session moves up a tier when a turn needs the wider window, and then
// stays there; it is never held below the tier a turn needs.
func TestSessionContextTierAllowsUpgrades(t *testing.T) {
	for mode, adapter := range looperAdapters {
		t.Run(mode, func(t *testing.T) {
			resetSessionMemory(t)
			g := newMixedTierGateway(t, adapter, nil)
			session := newAgentSession(t, g, "upgrade-"+mode)
			require.Equal(t, "kimi", session.turn(codingTask(t, 2_000), 8_192))
			require.Equal(t, "kimi", session.turn("Add a unit test.", 8_192))
			require.Equal(t, "deepseek", session.turn(codingTask(t, reportedInputTokens), reportedOutputTokens))
			require.Equal(t, "deepseek", session.turn("Now commit it.", 8_192))
		})
	}
}

// Concurrent turns of one session read the same tier, and concurrent new
// sessions are not held by it.
func TestSessionContextTierUnderConcurrentTurns(t *testing.T) {
	resetSessionMemory(t)
	g := newMixedTierGateway(t, looperAdapters["sessions"], nil)
	wide := newAgentSession(t, g, "concurrent-wide")
	require.Equal(t, "deepseek", wide.turn(codingTask(t, reportedInputTokens), reportedOutputTokens))
	history := wide.history

	const workers = 8
	var wg sync.WaitGroup
	codes := make(chan int, 2*workers)
	for worker := 0; worker < workers; worker++ {
		wg.Add(2)
		go func(worker int) {
			defer wg.Done()
			messages := append(append([]map[string]any(nil), history...), map[string]any{"role": "user", "content": fmt.Sprintf("Task %d", worker)})
			body, err := json.Marshal(map[string]any{"model": "vllm-sr/auto", "max_tokens": 8_192, "messages": messages})
			if err != nil {
				codes <- 0
				return
			}
			codes <- g.post("/v1/chat/completions", string(body), map[string]string{headers.VSRSessionID: "concurrent-wide"}).Code
		}(worker)
		go func(worker int) {
			defer wg.Done()
			body := fmt.Sprintf(`{"model":"vllm-sr/auto","max_tokens":8192,"messages":[{"role":"user","content":"Fresh task %d"}]}`, worker)
			codes <- g.post("/v1/chat/completions", body, map[string]string{headers.VSRSessionID: fmt.Sprintf("concurrent-new-%d", worker)}).Code
		}(worker)
	}
	wg.Wait()
	close(codes)
	for code := range codes {
		require.Equal(t, http.StatusOK, code)
	}
	kimi, deepseek := g.kimi.ownCalls(), g.deepseek.ownCalls()
	require.Len(t, deepseek, workers, "every turn of the wide session stays on its tier")
	require.Len(t, kimi, workers, "new sessions start on the decision's first candidate")
	for _, call := range deepseek {
		require.Contains(t, call.Messages[len(call.Messages)-1].Content[0].Text, "Task ")
	}
}

// A session whose memory has expired, or was evicted under the store's cap,
// has no tier to keep: its next turn is routed as a new one.
func TestExpiredSessionHasNoContextTier(t *testing.T) {
	resetSessionMemory(t)
	g := newMixedTierGateway(t, looperAdapters["sessions"], nil)
	session := newAgentSession(t, g, "expiring")
	require.Equal(t, "deepseek", session.turn(codingTask(t, reportedInputTokens), reportedOutputTokens))
	require.Equal(t, "deepseek", session.turn("Keep going.", 8_192))
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	sessiontelemetry.ResetLastModelForTesting()
	require.Equal(t, "kimi", session.turn("Keep going.", 8_192))
}

// A conversation without a session id the client declares has only the
// Router's fingerprint of its first messages, which unrelated conversations
// can share. Its tier is not kept, so one conversation cannot hold another.
func TestUndeclaredSessionHasNoContextTier(t *testing.T) {
	resetSessionMemory(t)
	g := newMixedTierGateway(t, looperAdapters["sessions"], nil)
	session := newAgentSession(t, g, "")
	require.Equal(t, "deepseek", session.turn(codingTask(t, reportedInputTokens), reportedOutputTokens))
	require.Equal(t, "kimi", session.turn("Keep going.", 8_192))
}

// A turn whose decision has no candidate on the session's tier is routed
// among the candidates it has: the tier never turns a servable request into
// a refusal, and the session's next turn is back on its tier.
func TestContextTierYieldsWhenNoCandidateReachesIt(t *testing.T) {
	resetSessionMemory(t)
	g := newMixedTierGateway(t, looperAdapters["sessions"], func(document string) string {
		return strings.Replace(document, "    decisions:\n", `    signals:
      keywords:
        - {name: quick, operator: OR, keywords: ["QUICK"], case_sensitive: true}
    decisions:
      - name: quick
        priority: 10
        rules: {operator: AND, conditions: [{type: keyword, name: quick}]}
        modelRefs: [{model: kimi}]
`, 1)
	})
	session := newAgentSession(t, g, "drift")
	require.Equal(t, "deepseek", session.turn(codingTask(t, reportedInputTokens), reportedOutputTokens))
	require.Equal(t, "kimi", session.turn("QUICK: rename the variable.", 8_192))
	// The turn on the smaller window does not lower the session's tier.
	require.Equal(t, "deepseek", session.turn("Now continue the refactor.", 8_192))
}

// A failed backend still fails over: the session on the 1M tier is served
// by the smaller window when the 1M model's backend answers 503 and the
// decision falls back. The session memory hands the turn to the model that
// answered, and the session's tier stays the widest window that served it,
// so its next turn is back on the 1M model.
func TestContextTierLeavesFallbackToServe(t *testing.T) {
	resetSessionMemory(t)
	g := newMixedTierGateway(t, looperAdapters["sessions"], func(document string) string {
		return strings.Replace(document, "        algorithm: {type: static}\n",
			"        algorithm: {type: static}\n        fallback: {enabled: true, max_attempts: 2}\n", 1)
	})
	session := newAgentSession(t, g, "failover")
	require.Equal(t, "deepseek", session.turn(codingTask(t, reportedInputTokens), reportedOutputTokens))
	g.deepseek.status = http.StatusServiceUnavailable
	messages := append(append([]map[string]any(nil), session.history...), map[string]any{"role": "user", "content": "Keep going."})
	body, err := json.Marshal(map[string]any{"model": "vllm-sr/auto", "max_tokens": 8_192, "messages": messages})
	require.NoError(t, err)
	resp := g.post("/v1/chat/completions", string(body), map[string]string{headers.VSRSessionID: "failover"})
	require.Equal(t, http.StatusOK, resp.Code, resp.Body.String())
	require.Len(t, g.deepseek.ownCalls(), 1, "the tier's model is tried first")
	require.Len(t, g.kimi.ownCalls(), 1, "the fallback serves the turn")
	messages = append(messages, map[string]any{"role": "assistant", "content": "Done."})
	session.history = messages
	g.deepseek.status = 0
	require.Equal(t, "deepseek", session.turn("And the next step.", 8_192))
}

// Under on_refusal: switch_vendor, the turns that follow a refusal go to another
// vendor's model for the rest of the instruction. The tier does not take them
// back to the wider model that refused. The next instruction starts there again.
func TestContextTierLeavesAHandOverAfterARefusal(t *testing.T) {
	for _, tc := range []struct {
		name, path, question, model string
		config                      func(string) string
		refused                     []string
	}{
		{
			"content_filter", "/v1/messages", "REFUSEDFALLBACK", "refuse-late-msg",
			withRefusedFallback("{model: refuse-late-msg}, {model: other-chat}", switchVendor),
			[]string{"refuse-late-model"},
		},
		{
			"in words", "/v1/chat/completions", "REFUSETEXTCHAT", "refuse-text-chat",
			withRefusalText(switchVendor),
			[]string{"refuse-text-chat-model"},
		},
		{
			"a fallback candidate's", "/v1/messages", "REFUSEDFALLBACK", "refuse-late-msg",
			withRefusedFallback("{model: fail-msg}, {model: refuse-late-msg}, {model: other-chat}", switchVendor),
			[]string{"fail-model", "refuse-late-model"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			resetHeldFailoversForTesting()
			t.Cleanup(resetHeldFailoversForTesting)
			window := func(model string, tokens int) func(string) string {
				name := "    - name: " + model + "\n      provider_model_id"
				return replacing(t, name, strings.Replace(name, "\n", fmt.Sprintf("\n      context_window_size: %d\n", tokens), 1))
			}
			h, session := newServedModelHarness(t, tc.config, window(tc.model, 1_048_576), window("other-chat", 131_072)), newSession()
			history := []map[string]any{agentUserText(tc.question + " write the check")}
			send := func(said ...map[string]any) []string {
				history = append(history, said...)
				return h.exchange(t, tc.path, messagesBody(t, true, history...), session).called
			}
			require.Equal(t, tc.refused, send())
			for range 2 {
				require.Equal(t, []string{"chat-only"}, send(agentAssistantText("Here is how"), agentUserText(claudeCodeRefusalNote)))
			}
			require.Contains(t, send(agentAssistantText("Done."), agentUserText(tc.question+" write the next check")), tc.refused[len(tc.refused)-1])
		})
	}
}

// Without protection no instruction is held after a refusal, so the session
// stays on its tier.
func TestContextTierHoldsAfterARefusalWithoutProtection(t *testing.T) {
	resetHeldFailoversForTesting()
	t.Cleanup(resetHeldFailoversForTesting)
	wide := "    - name: refuse-late-msg\n"
	h, session := newServedModelHarness(t, withRefusedFallback("{model: fail-msg}, {model: refuse-late-msg}, {model: other-chat}", switchVendor),
		replacing(t, wide, wide+"      context_window_size: 1048576\n"),
		replacing(t, "    - name: fail-msg\n", "    - name: fail-msg\n      context_window_size: 131072\n"),
		replacing(t, "protection: {enabled: true, scope: session}", "protection: {enabled: false}")), newSession()
	history := []map[string]any{agentUserText("REFUSEDFALLBACK write the check")}
	for _, called := range [][]string{{"fail-model", "refuse-late-model"}, {"refuse-late-model"}, {"refuse-late-model"}} {
		require.Equal(t, called, h.exchange(t, "/v1/messages", messagesBody(t, true, history...), session).called)
		history = append(history, agentAssistantText("Here is how"), agentUserText("REFUSEDFALLBACK write the next check"))
	}
}

// A turn that the wider model did not answer whole does not raise the session's
// tier: the next turn goes back to the model that has served the session. Nor
// does it lower a tier that the wider model set before.
func TestAFailedTurnDoesNotRaiseTheContextTier(t *testing.T) {
	fallback := func(document string) string {
		return strings.Replace(document, "        algorithm: {type: static}\n",
			"        algorithm: {type: static}\n        fallback: {enabled: true, max_attempts: 2}\n", 1)
	}
	status := func(code int) func(*mixedTierGateway) {
		return func(g *mixedTierGateway) { g.deepseek.status = code }
	}
	reply := func(kind, body string, breaksOff bool) func(*mixedTierGateway) {
		return func(g *mixedTierGateway) {
			g.answerForDeepseek(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", kind)
				_, _ = io.WriteString(w, body)
				if breaksOff {
					w.(http.Flusher).Flush()
					panic(http.ErrAbortHandler)
				}
			})
		}
	}
	const sse, start = "text/event-stream", `data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"deepseek","choices":[{"index":0,"delta":{"role":"assistant","content":"half"},"finish_reason":null}]}` + "\n\n"
	for mode, adapter := range looperAdapters {
		for _, tc := range []struct {
			name             string
			fail             func(*mixedTierGateway)
			fallback, stream bool
			// native is a failure Envoy answers with its own 503, which the
			// response phase sees as one of the statuses above.
			native bool
		}{
			{name: "500", fail: status(http.StatusInternalServerError)},
			{name: "503", fail: status(http.StatusServiceUnavailable)},
			{name: "429", fail: status(http.StatusTooManyRequests)},
			{name: "400", fail: status(http.StatusBadRequest)},
			{name: "hangs up", fail: func(g *mixedTierGateway) { g.holdDeepseek(func() { panic(http.ErrAbortHandler) }) }, native: true},
			{name: "503, and so does its fallback", fallback: true, fail: func(g *mixedTierGateway) {
				g.deepseek.status, g.kimi.status = http.StatusServiceUnavailable, http.StatusServiceUnavailable
			}},
			{name: "an empty 200", fail: reply("application/json", "", false)},
			{name: "a 200 that is no answer", fail: reply("text/html", "<html>bad gateway</html>", false)},
			{name: "an error in a 200", fail: reply("application/json", `{"error":{"message":"no","type":"server_error"}}`, false)},
			{name: "a stream that breaks off", stream: true, fail: reply(sse, start, true), native: true},
			{name: "a stream that ends early", stream: true, fail: reply(sse, start, false)},
			{name: "an error in a stream", stream: true, fail: reply(sse, start+"data: {\"error\":{\"message\":\"no\",\"type\":\"server_error\"}}\n\n", false)},
		} {
			if mode == "extproc" && tc.native {
				continue
			}
			t.Run(mode+"/"+tc.name, func(t *testing.T) {
				resetSessionMemory(t)
				customize := fallback
				if !tc.fallback {
					customize = nil
				}
				g := newMixedTierGateway(t, adapter, customize)
				session := newAgentSession(t, g, "failed-turn")
				task := codingTask(t, reportedInputTokens)
				require.Equal(t, "kimi", session.turn("Open the project.", 8_192))
				failedTurn := func(prompt string, limit int) {
					tc.fail(g)
					body, err := json.Marshal(map[string]any{"model": "vllm-sr/auto", "max_tokens": limit, "stream": tc.stream, "messages": []map[string]any{{"role": "user", "content": prompt}}})
					require.NoError(t, err)
					resp := g.post("/v1/chat/completions", string(body), map[string]string{headers.VSRSessionID: "failed-turn"})
					require.Contains(t, resp.Body.String(), "error")
					g.deepseek.status, g.kimi.status = 0, 0
					g.holdDeepseek(nil)
					g.answerForDeepseek(nil)
					g.deepseek.ownCalls()
					g.kimi.ownCalls()
				}
				failedTurn(task, reportedOutputTokens)
				require.Equal(t, "kimi", session.turn("Take a smaller step.", 8_192))
				require.Equal(t, "deepseek", session.turn(task, reportedOutputTokens))
				failedTurn("Keep going.", 8_192)
				require.Equal(t, "deepseek", session.turn("Keep going.", 8_192))
			})
		}
	}
}

// An agent's tool loop keeps the tier like any other turn: the instruction
// that needed the 1M window and the tool turns after it stay there.
func TestSessionKeepsItsContextTierInAToolLoop(t *testing.T) {
	for mode, adapter := range looperAdapters {
		t.Run(mode, func(t *testing.T) {
			resetSessionMemory(t)
			g := newMixedTierGateway(t, adapter, nil)
			session := newAgentSession(t, g, "tools-"+mode)
			require.Equal(t, "deepseek", session.turn(codingTask(t, reportedInputTokens), reportedOutputTokens))
			require.Equal(t, "deepseek", session.toolTurn("Read a file.", 8_192))
			require.Equal(t, "deepseek", session.toolTurn("Read the next file.", 8_192))
			require.Equal(t, "deepseek", session.turn("Summarise the change.", 8_192))
		})
	}
}

// The opt-in session lock is unchanged: a locked session already stays on
// its model, and the tier adds nothing to it.
func TestSessionLockKeepsItsModel(t *testing.T) {
	resetSessionMemory(t)
	g := newMixedTierGateway(t, looperAdapters["sessions"], withSessionLock)
	session := newAgentSession(t, g, "locked-wide")
	require.Equal(t, "deepseek", session.turn(codingTask(t, reportedInputTokens), reportedOutputTokens))
	require.Equal(t, "deepseek", session.turn("Keep going.", 8_192))
	require.Equal(t, "deepseek", session.toolTurn("Read the next file.", 8_192))
}

// A session the lock holds on the 135,168-token model through a tool loop
// cannot move mid-loop, and no tier moves it. An output limit that model
// cannot hold is lowered; a prompt it cannot hold is refused without a backend
// call, with the 400 that tells an agent to compact. The session's next turn
// the model can hold is served by it.
func TestSessionLockKeepsALoopOnTheSmallWindow(t *testing.T) {
	resetSessionMemory(t)
	g := newMixedTierGateway(t, looperAdapters["sessions"], withSessionLock)
	session := newAgentSession(t, g, "locked-small")
	require.Equal(t, "kimi", session.toolTurn("Open the project.", 8_192))
	served, resp := session.send(codingTask(t, 200_000), 8_192, true)
	require.Empty(t, served)
	require.Equal(t, http.StatusBadRequest, resp.Code, resp.Body.String())
	require.Contains(t, resp.Body.String(), "context_length_exceeded")
	require.Equal(t, "kimi", session.toolTurn(codingTask(t, reportedInputTokens), reportedOutputTokens))
	require.Equal(t, "kimi", session.toolTurn("Read the next file.", 8_192))
}

// A session id names a session within its recipe: the same id sent to
// another entrypoint's recipe is another session, with no tier of its own.
func TestSessionContextTierStaysInItsRecipe(t *testing.T) {
	resetSessionMemory(t)
	g := newMixedTierGateway(t, looperAdapters["sessions"], func(document string) string {
		other := document[strings.Index(document, "  - name: default\n"):strings.Index(document, "entrypoints:")]
		document = strings.Replace(document, "entrypoints:", strings.Replace(other, "name: default", "name: other", 1)+"entrypoints:", 1)
		return strings.Replace(document, "entrypoints: [{model_names: [vllm-sr/auto], recipe: default, default: true}]",
			"entrypoints:\n  - {model_names: [vllm-sr/auto], recipe: default, default: true}\n  - {model_names: [vllm-sr/other], recipe: other}", 1)
	})
	wide := newAgentSession(t, g, "shared-id")
	other := newAgentSession(t, g, "shared-id")
	other.model = "vllm-sr/other"
	require.Equal(t, "deepseek", wide.turn(codingTask(t, reportedInputTokens), reportedOutputTokens))
	require.Equal(t, "kimi", other.turn("Start a small task.", 8_192))
	require.Equal(t, "deepseek", wide.turn("Keep going.", 8_192))
	require.Equal(t, "kimi", other.turn("Keep going.", 8_192))
}

// A session id names a session of the user who sends it: the same id from
// another authenticated user is another session, with no tier of its own.
func TestSessionContextTierStaysWithItsUser(t *testing.T) {
	resetSessionMemory(t)
	g := newMixedTierGateway(t, looperAdapters["sessions"], nil)
	wide := newAgentSession(t, g, "shared-id")
	wide.headers = map[string]string{headers.AuthzUserID: "alice"}
	other := newAgentSession(t, g, "shared-id")
	other.headers = map[string]string{headers.AuthzUserID: "bob"}
	require.Equal(t, "deepseek", wide.turn(codingTask(t, reportedInputTokens), reportedOutputTokens))
	require.Equal(t, "kimi", other.turn("Start a small task.", 8_192))
	require.Equal(t, "deepseek", wide.turn("Keep going.", 8_192))
	require.Equal(t, "kimi", other.turn("Keep going.", 8_192))
}

// The tier keeps to the models that read what the turn sends: an image goes to
// the small window's model when the session's wide one reads none, and the turn
// after it is back on the tier.
func TestSessionContextTierLeavesAnImageToAModelThatReadsIt(t *testing.T) {
	resetSessionMemory(t)
	g := newMixedTierGateway(t, looperAdapters["sessions"], func(document string) string {
		document = strings.Replace(document, "    - name: kimi\n", "    - name: kimi\n      capabilities: [chat, tools, vision]\n", 1)
		return strings.Replace(document, "    - name: deepseek\n", "    - name: deepseek\n      capabilities: [chat, tools]\n", 1)
	})
	session := newAgentSession(t, g, "images")
	require.Equal(t, "deepseek", session.turn(codingTask(t, reportedInputTokens), reportedOutputTokens))
	body := `{"model":"vllm-sr/auto","max_tokens":8192,"messages":[{"role":"user","content":[{"type":"text","text":"What is this?"},` +
		`{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}]}]}`
	resp := g.post("/v1/chat/completions", body, map[string]string{headers.VSRSessionID: "images"})
	require.Equal(t, http.StatusOK, resp.Code, resp.Body.String())
	require.Equal(t, "kimi", g.served(t))
	require.Equal(t, "deepseek", session.turn("Now fix it.", 8_192))
}

// Context compression refuses an output limit above a model's own
// max_output_tokens, and a tool loop cannot leave a model that refuses it. The
// tier does not move a turn there: the model that selection chose serves it with
// its limit whole, and the session's next turn is back on the tier.
func TestSessionContextTierLeavesALimitItsModelDoesNotTake(t *testing.T) {
	resetSessionMemory(t)
	g := newMixedTierGateway(t, looperAdapters["sessions"], func(document string) string {
		document = strings.Replace(document, "context_window_size: 135168\n", "context_window_size: 135168\n      max_output_tokens: 131072\n", 1)
		document = strings.Replace(document, "context_window_size: 1048576\n", "context_window_size: 1048576\n      max_output_tokens: 32000\n", 1)
		document = strings.Replace(document, "        algorithm: {type: static}\n", `        algorithm: {type: static}
        plugins: [{type: context, configuration: {enabled: true, compress: {match: {recall: {method: bm25, top_k: 3}}, targets: {current_user: {mode: truncate}}}}}]
`, 1)
		return strings.Replace(document, "    decisions:\n", `    signals:
      keywords:
        - {name: wide, operator: OR, keywords: ["WIDE"], case_sensitive: true}
    decisions:
      - name: wide
        priority: 10
        rules: {operator: AND, conditions: [{type: keyword, name: wide}]}
        modelRefs: [{model: deepseek}]
`, 1)
	})
	session := newAgentSession(t, g, "capped")
	require.Equal(t, "deepseek", session.turn("WIDE: open the project.", 8_192))
	session.history = nil
	require.Equal(t, "deepseek", session.toolTurn("Read a file.", 32_000))
	served, resp := session.send("Read the next file.", 64_000, true)
	require.Equal(t, http.StatusOK, resp.Code, resp.Body.String())
	require.Equal(t, "kimi", served)
	require.Equal(t, "deepseek", session.turn("Now fix it.", 8_192))
}

// Turns of one session that complete out of order leave its tier in place:
// a turn on the 1M tier still waiting on its backend while a later turn of a
// narrower decision completes on the small window does not lower the tier
// for the turn after both.
func TestSessionContextTierHoldsAcrossOutOfOrderCompletion(t *testing.T) {
	resetSessionMemory(t)
	g := newMixedTierGateway(t, looperAdapters["sessions"], func(document string) string {
		return strings.Replace(document, "    decisions:\n", `    signals:
      keywords:
        - {name: quick, operator: OR, keywords: ["QUICK"], case_sensitive: true}
    decisions:
      - name: quick
        priority: 10
        rules: {operator: AND, conditions: [{type: keyword, name: quick}]}
        modelRefs: [{model: kimi}]
`, 1)
	})
	session := newAgentSession(t, g, "out-of-order")
	require.Equal(t, "deepseek", session.turn(codingTask(t, reportedInputTokens), reportedOutputTokens))
	history := session.history

	arrived, release := make(chan struct{}), make(chan struct{})
	var releaseOnce sync.Once
	unblock := func() { releaseOnce.Do(func() { close(release) }) }
	t.Cleanup(unblock)
	g.holdDeepseek(func() {
		close(arrived)
		<-release
	})
	slow := make(chan int, 1)
	go func() {
		messages := append(append([]map[string]any(nil), history...), map[string]any{"role": "user", "content": "Run the slow migration."})
		body, err := json.Marshal(map[string]any{"model": "vllm-sr/auto", "max_tokens": 8_192, "messages": messages})
		if err != nil {
			slow <- 0
			return
		}
		slow <- g.post("/v1/chat/completions", string(body), map[string]string{headers.VSRSessionID: "out-of-order"}).Code
	}()
	select {
	case <-arrived:
	case code := <-slow:
		t.Fatalf("the slow turn ended with %d before it reached the tier's model", code)
	case <-time.After(30 * time.Second):
		t.Fatal("the slow turn never reached the tier's model")
	}
	g.holdDeepseek(nil)
	require.Equal(t, "kimi", session.turn("QUICK: rename the variable.", 8_192))
	unblock()
	require.Equal(t, http.StatusOK, <-slow)
	require.Len(t, g.deepseek.ownCalls(), 1, "the slow turn stayed on the tier")
	require.Equal(t, "deepseek", session.turn("Continue.", 8_192))
}

// A client that releases its session asks for a fresh decision, and the
// tier releases with it: a released turn of a locked session on the 1M tier
// is routed afresh, to the decision's first candidate, while the same turn
// without the release stays on its tier.
func TestReleasedSessionLeavesItsContextTier(t *testing.T) {
	resetSessionMemory(t)
	g := newMixedTierGateway(t, looperAdapters["sessions"], withSessionLock)
	session := newAgentSession(t, g, "released")
	require.Equal(t, "deepseek", session.turn(codingTask(t, reportedInputTokens), reportedOutputTokens))
	require.Equal(t, "deepseek", session.turn("Keep going.", 8_192))
	session.headers = map[string]string{headers.VSRProtectionRelease: "true"}
	require.Equal(t, "kimi", session.turn("Start the next task.", 8_192))
}

// A turn the tier moves says so: its trace names session_context_tier as the
// algorithm that chose, and the log names the tier, the model that set it,
// the model selection chose and the model the turn moved to.
func TestSessionContextTierIsObservable(t *testing.T) {
	resetSessionMemory(t)
	logs := observeRouterEvents(t)
	g := newMixedTierGateway(t, looperAdapters["sessions"], withDebugTrace)
	session := newAgentSession(t, g, "observable")
	session.headers = map[string]string{headers.VSRDebug: "true"}
	require.Equal(t, "deepseek", session.turn(codingTask(t, reportedInputTokens), reportedOutputTokens))
	require.Empty(t, logs.FilterMessage("session_context_tier_held").All(), "a first turn has no tier")
	served, resp := session.send("Keep going.", 8_192, false)
	require.Equal(t, "deepseek", served)
	require.Equal(t, http.StatusOK, resp.Code)
	require.Equal(t, "session_context_tier", traceMembersOf(t, resp.Header().Get(headers.VSRTrace))[headers.TraceAlgorithm])
	held := logs.FilterMessage("session_context_tier_held").All()
	require.Len(t, held, 1)
	fields := held[0].ContextMap()
	require.Equal(t, "system2", fields["decision"])
	require.Equal(t, "deepseek", fields["tier_model"])
	require.EqualValues(t, 1_048_576, fields["context_tier"])
	require.Equal(t, "kimi", fields["selected_model"])
	require.Equal(t, "deepseek", fields["held_model"])
	require.Equal(t, true, fields["applied"])
}

// A selector that ranks the candidates keeps the tier as the static one
// does. Ranked on cost alone, the cheaper 135,168-token model comes first on
// every turn, so the tier moves each later turn of the session: each stays on
// the 1M tier, and its trace says the tier chose. The ranking draws nothing,
// so no turn's outcome depends on chance.
func TestContextTierHoldsUnderARankingSelector(t *testing.T) {
	resetSessionMemory(t)
	g := newMixedTierGateway(t, looperAdapters["sessions"], func(document string) string {
		document = strings.Replace(document, "algorithm: {type: static}",
			"algorithm: {type: multi_factor, multi_factor: {weights: {quality: 0, latency: 0, cost: 1, load: 0}}}", 1)
		for window, price := range map[string]string{"135168": "1", "1048576": "3"} {
			document = strings.Replace(document, "context_window_size: "+window+"\n", "context_window_size: "+window+
				"\n      pricing: {currency: USD, prompt_per_1m: "+price+", completion_per_1m: "+price+"}\n", 1)
		}
		return withDebugTrace(document)
	})
	session := newAgentSession(t, g, "ranked")
	session.headers = map[string]string{headers.VSRDebug: "true"}
	require.Equal(t, "deepseek", session.turn(codingTask(t, reportedInputTokens), reportedOutputTokens))
	for turn := 2; turn <= 12; turn++ {
		served, resp := session.send(fmt.Sprintf("Step %d.", turn), 8_192, false)
		require.Equal(t, "deepseek", served, "turn %d", turn)
		require.Equal(t, "session_context_tier",
			traceMembersOf(t, resp.Header().Get(headers.VSRTrace))[headers.TraceAlgorithm], "turn %d", turn)
	}
}
