package extproc

import (
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/sjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/agentmatrix"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// boundSession is a Claude Code session with a Claude that refuses a request
// whose thinking is bound to another prefix.
type boundSession struct {
	*matrixCell
	h *servedModelHarness
}

func newBoundSession(t *testing.T, stream bool) *boundSession {
	t.Helper()
	return newStrictSession(t, matrixHarnesses[0], matrixBackends[0], stream)
}

// newStrictSession is a harness's session with a provider that refuses what the
// real one does, on the matrix's document with edits.
func newStrictSession(t *testing.T, harness matrixHarness, backend matrixBackend, stream bool, edits ...func(string) string) *boundSession {
	t.Helper()
	providers, server := matrixProviders(t)
	resetReasoningSigners(t)
	resetToolCallIDsForTesting()
	h := newServedModelHarness(t, append([]func(string) string{func(string) string { return matrixDocument(strings.TrimPrefix(server.URL, "http://")) }}, edits...)...)
	cell := newMatrixCell(t, matrixPlace{harness: harness, backend: backend, from: backend, stream: stream}, 1, loadHarnessRecordings(t), providers)
	cell.session.Strict()
	return &boundSession{matrixCell: cell, h: h}
}

// behindEnvoy has the Router see a failed reply only once its headers are gone.
func (s *boundSession) behindEnvoy() {
	s.h.engine = routing.NewEngine(s.h.router, routing.DefaultOptions)
}

func (s *boundSession) messages() []map[string]any {
	return s.agent.history.(*claudeCodeConversation).messages
}

// change edits a recorded member of the client's requests, such as its tools.
func (s *boundSession) change(t *testing.T, member, old, new string) {
	t.Helper()
	require.Contains(t, string(s.agent.settings[member]), old)
	s.agent.settings[member] = json.RawMessage(strings.Replace(string(s.agent.settings[member]), old, new, 1))
}

// thoughtsIn is how many blocks of thinking a prompt holds.
func thoughtsIn(prompt agentmatrix.Prompt) (count int) {
	for _, piece := range prompt {
		if piece.Kind == agentmatrix.PieceThinking {
			count++
		}
	}
	return count
}

func (s *boundSession) instruct() {
	s.agent.history.instruct(s.mark + " ON " + s.backend.model + ": go on.")
}

// send sends the client's history for the model to think, say a word and make
// so many calls, and keeps the answer. It returns what reached the provider, and
// how much thinking the client sent.
func (s *boundSession) send(t *testing.T, calls int) (servedCall, []agentmatrix.Request, int) {
	t.Helper()
	s.session.Script(s.does(calls))
	body := s.agent.body()
	sent := agentmatrix.Render(s.agent.family, body)
	call := s.h.exchange(t, s.agent.path, string(body), s.agent.headers...)
	requests := s.session.Take()
	if call.status == http.StatusOK {
		require.Empty(t, agentmatrix.Differences(sent, requests[len(requests)-1].Prompt), "the model misses more than its thinking")
		reply := s.agent.read(call.body, s.stream)
		require.Empty(t, reply.Faults)
		s.agent.history.keep(reply)
	}
	return call, requests, thoughtsIn(sent)
}

// goesOn sends the results of the last reply's calls and requires that the
// provider takes them at once, with this much of the history's thinking.
func (s *boundSession) goesOn(t *testing.T, calls, thoughts int) {
	t.Helper()
	s.agent.history.answer([]string{"alpha\n", "beta\n"})
	s.accepted(t, calls, thoughts)
}

func (s *boundSession) accepted(t *testing.T, calls, thoughts int) {
	t.Helper()
	call, requests, sent := s.send(t, calls)
	require.Equal(t, http.StatusOK, call.status, string(call.body))
	require.Len(t, requests, 1, "a request more than the client's")
	require.Equal(t, thoughts, thoughtsIn(requests[0].Prompt))
	if warnings := call.header.Get("x-vsr-warnings"); sent == thoughts {
		require.NotContains(t, warnings, "thinking_left_out")
	} else {
		require.Contains(t, warnings, fmt.Sprintf("thinking_left_out;blocks=%d;remembered", sent-thoughts))
	}
}

// recovers sends the client's history and requires that the provider refuses
// it, and takes it from the Router without so many blocks of thinking.
func (s *boundSession) recovers(t *testing.T, calls, blocks, thoughts int, changed string) {
	t.Helper()
	counted := testutil.ToFloat64(metrics.ThinkingLeftOut.WithLabelValues("claude", changed))
	call, requests, _ := s.send(t, calls)
	require.Equal(t, http.StatusOK, call.status, string(call.body))
	require.Len(t, requests, 2)
	require.Contains(t, requests[0].Refusals[0], boundElsewhere)
	require.Equal(t, thoughts, thoughtsIn(requests[1].Prompt))
	require.Contains(t, call.header.Get("x-vsr-warnings"), fmt.Sprintf("thinking_left_out;blocks=%d;changed=%q", blocks, changed))
	require.Equal(t, counted+1, testutil.ToFloat64(metrics.ThinkingLeftOut.WithLabelValues("claude", changed)))
}

// loop is one instruction with its tool loop: three replies, each with a block
// of thinking.
func (s *boundSession) loop(t *testing.T) {
	t.Helper()
	s.instruct()
	s.accepted(t, 1, 0)
	s.goesOn(t, 1, 1)
	s.goesOn(t, 0, 2)
}

// addTool gives the client one more tool, as an MCP server that connects late
// does.
func addTool(t *testing.T, s *boundSession) {
	s.change(t, "tools", "[{", `[{"name":"late","description":"Came late.","input_schema":{"type":"object","properties":{}}},{`)
}

// A client changes what its session's thinking was written after, and sends
// the history again with every request. The provider refuses the first such
// request. The Router sends it again without the thinking that no longer fits,
// and keeps that out of every later one, while new thinking comes back.
func TestASessionOutlivesThinkingThatIsBoundElsewhere(t *testing.T) {
	for name, tc := range map[string]struct {
		change   func(t *testing.T, s *boundSession)
		blocks   int
		thoughts int
		changed  string
	}{
		"another system prompt": {change: func(t *testing.T, s *boundSession) {
			s.change(t, "system", "Read a file before you change it", "Read each file before you change it")
		}, blocks: 3, changed: "system"},
		"another tool": {change: addTool, blocks: 3, changed: "tools"},
		// The thinking before the result still fits.
		"an old result pruned": {change: func(_ *testing.T, s *boundSession) {
			messages := s.messages()
			s.agent.history.(*claudeCodeConversation).messages[len(messages)-2] = map[string]any{"role": "user", "content": []any{
				map[string]any{"type": "tool_result", "tool_use_id": resultOf(messages[len(messages)-2]), "content": "[cleared]"},
			}}
		}, blocks: 1, thoughts: 2, changed: "messages"},
		"a compaction that keeps the last turn": {change: func(_ *testing.T, s *boundSession) {
			messages := s.messages()
			summary := map[string]any{"role": "user", "content": s.mark + " Summary: the notes were read."}
			s.agent.history.(*claudeCodeConversation).messages = append([]map[string]any{summary}, messages[len(messages)-3:]...)
		}, blocks: 2, changed: "messages"},
	} {
		for _, stream := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s, streamed %t", name, stream), func(t *testing.T) {
				s := newBoundSession(t, stream)
				s.loop(t)
				tc.change(t, s)
				s.instruct()
				s.recovers(t, 1, tc.blocks, tc.thoughts, tc.changed)
				s.goesOn(t, 1, tc.thoughts+1)
				s.goesOn(t, 0, tc.thoughts+2)
				s.instruct()
				s.accepted(t, 0, tc.thoughts+3)
			})
		}
	}
}

func resultOf(message map[string]any) string {
	return message["content"].([]any)[0].(map[string]any)["tool_use_id"].(string)
}

// The change can come while a call is open. The call stays, with its result.
func TestAnOpenCallStaysWithoutItsThinking(t *testing.T) {
	s := newBoundSession(t, true)
	s.instruct()
	s.accepted(t, 2, 0)
	addTool(t, s)
	s.agent.history.answer([]string{"alpha\n", "beta\n"})
	s.recovers(t, 1, 1, 0, "tools")
	s.goesOn(t, 0, 1)
}

// A session that comes back after the Router forgot it is recovered like any
// other, and what was refused is remembered again. A session that is changed
// twice is recovered twice.
func TestARefusalIsRememberedAnew(t *testing.T) {
	s := newBoundSession(t, true)
	s.loop(t)
	addTool(t, s)
	s.instruct()
	s.recovers(t, 0, 3, 0, "tools")
	s.instruct()
	s.accepted(t, 0, 1)

	resetReasoningSignersForTesting()
	s.instruct()
	s.recovers(t, 0, 5, 0, "tools")
	s.instruct()
	s.accepted(t, 0, 1)

	s.change(t, "system", "Read a file before you change it", "Read each file before you change it")
	s.instruct()
	s.recovers(t, 0, 2, 0, "system")
	s.instruct()
	s.accepted(t, 0, 1)
}

// Another Router that has served the session, and has copies of its own of what
// the record says, leaves the same thinking out.
func TestTheOtherRoutersLeaveRefusedThinkingOutToo(t *testing.T) {
	publishSharedMemoStore(t)
	s := newBoundSession(t, true)
	one, other := routerReasoningSigners, newSessionMemo("reasoning-signers", sessionMemoLimit, sessionMemoBytes)
	s.loop(t)
	routerReasoningSigners = other
	s.instruct()
	s.accepted(t, 0, 3)
	routerReasoningSigners = one
	addTool(t, s)
	s.instruct()
	s.recovers(t, 1, 4, 0, "tools")
	routerReasoningSigners = other
	s.goesOn(t, 0, 1)
}

// The thinking of another model stays out of a request as well, but nothing
// has changed for it.
func TestAnotherModelsThinkingIsNotSaidToBeBound(t *testing.T) {
	s := newBoundSession(t, true)
	s.agent.history.instruct(s.mark + " ON other-claude: go on.")
	s.accepted(t, 0, 0)
	s.instruct()
	call, requests, sent := s.send(t, 0)
	require.Equal(t, 1, sent)
	require.Equal(t, "claude", requests[0].Model)
	require.Zero(t, thoughtsIn(requests[0].Prompt))
	require.NotContains(t, call.header.Get("x-vsr-warnings"), "thinking_left_out")
}

// Without a session there is nothing to remember, and each request recovers.
func TestARequestWithoutASessionRecovers(t *testing.T) {
	s := newBoundSession(t, true)
	s.agent.headers = slices.DeleteFunc(s.agent.headers, func(field routing.HeaderField) bool { return strings.Contains(field.Name, "session") })
	delete(s.agent.settings, "metadata")
	s.loop(t)
	addTool(t, s)
	s.instruct()
	s.recovers(t, 0, 3, 0, "tools")
}

// Behind Envoy the refusal reaches the client before the Router can read it.
// The session's next request goes through.
func TestBehindEnvoyTheNextRequestGoesThrough(t *testing.T) {
	s := newBoundSession(t, true)
	s.behindEnvoy()
	s.loop(t)
	addTool(t, s)
	s.instruct()
	call, requests, _ := s.send(t, 1)
	require.Equal(t, http.StatusBadRequest, call.status)
	require.Contains(t, string(call.body), boundElsewhere)
	require.Len(t, requests, 1)
	s.accepted(t, 1, 0)
	s.goesOn(t, 0, 1)
}

// thinkingIn is the places of the blocks of thinking in a body.
func thinkingIn(body map[string]any) (places [][2]int) {
	messages, _ := body["messages"].([]any)
	for message := range messages {
		blocks, _ := messages[message].(map[string]any)["content"].([]any)
		for block := range blocks {
			if blocks[block].(map[string]any)["type"] == "thinking" {
				places = append(places, [2]int{message, block})
			}
		}
	}
	return places
}

func refuseThinking(w http.ResponseWriter, place [2]int, call int) bool {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusBadRequest)
	_, _ = fmt.Fprintf(w, "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"messages.%d.content.%d: Invalid `signature` in `thinking` block. The block is bound to a different conversation. Call %d.\"}}", place[0], place[1], call)
	return true
}

// refusesThinking has these models refuse a request that holds thinking, and
// answers any other.
func refusesThinking(answer func(http.ResponseWriter, *http.Request, map[string]any) bool, models ...string) func(http.ResponseWriter, *http.Request, map[string]any) bool {
	return func(w http.ResponseWriter, r *http.Request, body map[string]any) bool {
		if places := thinkingIn(body); len(places) > 0 && slices.Contains(models, body["model"].(string)) {
			return refuseThinking(w, places[0], 1)
		}
		return answer(w, r, body)
	}
}

func withFallback(t *testing.T) func(string) string {
	return replacing(t, "  - name: agent\n", "  - name: agent\n    fallback: {enabled: true, max_attempts: 2, retryable_status_codes: [400, 500]}\n")
}

// The one more try is not a failover: the session stays with its model, and
// none of the failover's attempts is spent, even where it would act on a 400.
func TestLeavingThinkingOutIsNoFailover(t *testing.T) {
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"), withFallback(t))
	agent.instruct(t, "WORK through the files")
	answers := agent.h.backend.answer
	agent.h.backend.answer = refusesThinking(answers, "claude-a")
	recovered := agent.toolTurn(t, "package a")
	require.Equal(t, http.StatusOK, recovered.status, string(recovered.body))
	require.Equal(t, []string{"claude-a", "claude-a"}, recovered.called)
	require.NotContains(t, fmt.Sprint(recovered.record.Outcomes), "fallback")
	require.NotContains(t, recovered.header.Get("x-vsr-warnings"), "fallback")
	agent.h.backend.answer = answers
	requireHeld(t, agent.toolTurn(t, "package b"), "claude-a")
}

// When the second try fails, the failover goes on as after any failure. Its
// candidate gets the loop's thinking, which some models insist on, and a second
// try of its own.
func TestACandidateIsAskedWithoutRefusedThinkingToo(t *testing.T) {
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"), withFallback(t))
	agent.instruct(t, "WORK through the files")
	answers := agent.h.backend.answer
	agent.h.backend.answer = refusesThinking(func(w http.ResponseWriter, r *http.Request, body map[string]any) bool {
		if body["model"] == "claude-a" {
			w.WriteHeader(http.StatusInternalServerError)
			return true
		}
		return answers(w, r, body)
	}, "claude-a", "claude-b")
	answered := agent.toolTurn(t, "package a")
	require.Equal(t, http.StatusOK, answered.status, string(answered.body))
	require.Equal(t, []string{"claude-a", "claude-a", "claude-b", "claude-b"}, answered.called)
	require.Contains(t, answered.header.Get("x-vsr-warnings"), "thinking_left_out;blocks=1;changed=\"unknown\"")

	agent.h.backend.answer = answers
	next := agent.toolTurn(t, "package b")
	require.Equal(t, []string{"claude-b"}, next.called)
	require.Equal(t, [][2]int{{3, 0}}, thinkingIn(next.bodies[0]), "only what claude-b thought itself")
}

// A call is sent again once. The client hears how that ended, so it can wait
// out an overload. A client that asked for the refusal gets it at once, and
// keeps its thinking.
func TestTheClientHearsHowTheSecondTryEnded(t *testing.T) {
	for name, tc := range map[string]struct {
		mismatch string
		second   int // the status of the second try
		calls    int
		later    [][2]int // the thinking in the client's next request
	}{
		"refused again":              {second: http.StatusBadRequest, calls: 2},
		"overloaded":                 {second: 529, calls: 2, later: [][2]int{{1, 0}}},
		"the client asks for errors": {mismatch: "error", second: http.StatusBadRequest, calls: 1, later: [][2]int{{1, 0}, {3, 0}}},
		"the client asks for less":   {mismatch: "drop_block", second: http.StatusBadRequest, calls: 2},
	} {
		t.Run(name, func(t *testing.T) {
			agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a"))
			agent.instruct(t, "WORK through the files")
			agent.toolTurn(t, "package a")
			agent.answer("package b")
			agent.h.backend.answer = func(w http.ResponseWriter, _ *http.Request, _ map[string]any) bool {
				call := len(agent.h.backend.calls)
				if call == 2 && tc.second != http.StatusBadRequest {
					w.WriteHeader(tc.second)
					return true
				}
				return refuseThinking(w, [2]int{5 - 2*call, 0}, call)
			}
			path, body := agent.request(t)
			if tc.mismatch != "" {
				var err error
				body, err = sjson.SetRaw(body, "thinking", fmt.Sprintf(`{"type":"adaptive","block_binding":{"prefix_mismatch_behavior":%q}}`, tc.mismatch))
				require.NoError(t, err)
			}
			headers := append(agent.headers(), routing.HeaderField{Name: "anthropic-beta", Value: "thinking-binding-controls-2026-08-01"})
			refused := agent.h.send(t, path, body, headers...)
			require.Equal(t, tc.second, refused.status)
			require.Len(t, refused.called, tc.calls)
			require.Equal(t, [][2]int{{1, 0}, {3, 0}}, thinkingIn(refused.bodies[0]))
			if tc.second == http.StatusBadRequest {
				require.Contains(t, string(refused.body), fmt.Sprintf("Call %d.", tc.calls))
			}
			require.Equal(t, tc.later, thinkingIn(agent.h.send(t, path, body, headers...).bodies[0]))
		})
	}
}

// While the client's tools run, the Router reads the prompt again that the
// provider took.
func TestThePromptKeptWarmIsWithoutRefusedThinking(t *testing.T) {
	h, provider := newWarmHarness(t, keepWarm("{enabled: true, max_reads: 1}"))
	provider.bound = true
	request, err := sjson.SetRaw(warmRequest(t, "PLAINMSG build it", true, nil), "messages.1.content.-1", `{"type":"thinking","thinking":"","signature":"s"}`)
	require.NoError(t, err)
	answer := h.send(t, "/v1/messages", request, warmSession(t)...)
	require.Equal(t, http.StatusOK, answer.status, string(answer.body))
	require.Eventually(t, func() bool { return len(warmOutcomes(t, h, answer.record.ID)) == 1 }, 5*time.Second, 5*time.Millisecond)
	require.Equal(t, "kept", warmOutcomes(t, h, answer.record.ID)[0].Verdict)
	require.Empty(t, thinkingIn(provider.reads()[0].body))
}

// The words are those of Anthropic's API, as a gateway passed them on.
func TestTheRefusalSaysWhatItRefuses(t *testing.T) {
	const bound = "Invalid `signature` in `thinking` block. The block is bound to a different conversation. "
	for message, want := range map[string]thinkingRefusal{
		"messages.1.content.0: " + bound + "The `system` prompt differs from the one this block was created with.":                                    {1, 0, "system"},
		"messages.12.content.3: " + bound + "The `tools` list differs from the one this block was created with.":                                      {12, 3, "tools"},
		"messages.5.content.0: " + bound + "Content before this block differs from when it was created, first at `messages.0.content.0`.":             {5, 0, "messages"},
		"upstream: messages.5.content.1: " + bound + "Content before this block was rewritten since it was created, first at `messages.2.content.0`.": {5, 1, "messages"},
		"A block of thinking is bound to a different conversation.":                                                                                   {0, 0, "unknown"},
	} {
		reply, err := json.Marshal(map[string]any{"error": map[string]any{"type": "invalid_request_error", "message": message}})
		require.NoError(t, err)
		got, refused := readThinkingRefusal(http.StatusBadRequest, reply)
		require.True(t, refused, message)
		require.Equal(t, want, got, message)
		_, refused = readThinkingRefusal(http.StatusInternalServerError, reply)
		require.False(t, refused)
	}
	_, refused := readThinkingRefusal(http.StatusBadRequest, []byte("{\"error\":{\"message\":\"messages.1.content.0: Invalid `signature` in `thinking` block\"}}"))
	require.False(t, refused, "a signature that is no signature")
}

// What stays is the client's, byte for byte.
func TestLeavingThinkingOutOfABody(t *testing.T) {
	const (
		first  = "{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"a\"}"
		second = "{\"type\":\"redacted_thinking\",\"data\":\"b\"}"
		third  = "{\"signature\":\"c\",\"thinking\":\"hm\",\"type\":\"thinking\"}"
		call   = "{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"run\",\"input\":{\"z\": 1, \"a\":\"<&>\"}}"
		user   = "{\"role\":\"user\",\"content\":\"go on\"}"
	)
	reply := func(blocks ...string) string {
		return "{\"role\":\"assistant\",\"content\":[" + strings.Join(blocks, ",") + "]}"
	}
	body := func(messages ...string) string {
		return "{\"model\":\"m\", \"messages\":[" + strings.Join(messages, ",") + "],\"system\":\"<s>\"}"
	}
	whole := body(user, reply(first, call), user, reply(second), user, reply(third, call), user)
	for name, tc := range map[string]struct {
		refusal thinkingRefusal
		body    string
		want    string
		left    []string
	}{
		"from the first":                 {thinkingRefusal{message: 1}, whole, body(user, reply(call), user, user, reply(call), user), []string{"a", "b", "c"}},
		"a reply that was only thinking": {thinkingRefusal{message: 3}, whole, body(user, reply(first, call), user, user, reply(call), user), []string{"b", "c"}},
		"the second of two together":     {thinkingRefusal{message: 1, block: 2}, body(user, reply(call, first, third, call), user), body(user, reply(call, call), user), []string{"a", "c"}},
		"two replies that are one turn":  {thinkingRefusal{message: 2}, body(user, reply(call, first), reply(third, call), user), body(user, reply(call), reply(call), user), []string{"a", "c"}},
		"the second of two apart":        {thinkingRefusal{message: 1, block: 2}, body(user, reply(first, call, third), user), body(user, reply(first, call), user), []string{"c"}},
		"the last":                       {thinkingRefusal{message: 5}, whole, body(user, reply(first, call), user, reply(second), user, reply(call), user), []string{"c"}},
		"a place that is no thinking":    {thinkingRefusal{message: 5, block: 1}, whole, body(user, reply(call), user, user, reply(call), user), []string{"a", "b", "c"}},
		"a place that is not there":      {thinkingRefusal{message: 50}, whole, body(user, reply(call), user, user, reply(call), user), []string{"a", "b", "c"}},
		"no thinking at all":             {thinkingRefusal{}, body(user, reply(call), user), "", nil},
	} {
		t.Run(name, func(t *testing.T) {
			got, left := tc.refusal.leaveOut([]byte(tc.body))
			require.Equal(t, tc.want, string(got))
			require.Equal(t, tc.left, left)
		})
	}
}
