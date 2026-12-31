package extproc

import (
	"fmt"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/agentmatrix"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// gptSession is a Codex session with a GPT that refuses encrypted reasoning it
// can't read.
type gptSession struct{ *boundSession }

func newGPTSession(t *testing.T, stream bool) gptSession {
	t.Helper()
	saved := routerRefusedReasoning
	routerRefusedReasoning = newSessionMemo("refused-reasoning", sessionMemoLimit, sessionMemoBytes)
	t.Cleanup(func() { routerRefusedReasoning = saved })
	return gptSession{newStrictSession(t, matrixHarnesses[1], matrixBackends[1], stream)}
}

// step sends the client's history for the model to make so many calls. It
// requires an answer after so many tries, that the model reads so much of its
// reasoning, and what the reply says of the rest.
func (s gptSession) step(t *testing.T, calls, tries, read int, left string) {
	t.Helper()
	call, requests, _ := s.send(t, calls)
	require.Equal(t, http.StatusOK, call.status, string(call.body))
	require.Len(t, requests, tries)
	got := requests[tries-1]
	require.Equal(t, read, thoughtsIn(got.Prompt))
	require.Empty(t, got.Lost)
	if warnings := call.header.Get("x-vsr-warnings"); left == "" {
		require.NotContains(t, warnings, "thinking_left_out")
	} else {
		require.Contains(t, warnings, "thinking_left_out;"+left)
	}
	if tries == 2 {
		delete(s.before, got.Model) // It has no cache of this prompt.
	}
	s.checkCache(got)
	require.Empty(t, s.faults)
	if calls > 0 {
		s.agent.history.answer([]string{"alpha\n", "beta\n"})
	}
}

// loop is one instruction with its tool loop: three replies, each with an item of
// encrypted reasoning.
func (s gptSession) loop(t *testing.T) {
	t.Helper()
	s.instruct()
	s.step(t, 1, 1, 0, "")
	s.step(t, 1, 1, 1, "")
	s.step(t, 0, 1, 2, "")
}

// A gateway goes on with another account, which can read none of the encrypted
// reasoning so far. The Router asks once more without it, and keeps it out of the
// later requests, while the model gets what it has thought since. The prompt is
// the same from there on, so the provider finds it in its cache.
func TestASessionOutlivesReasoningItsProviderCannotRead(t *testing.T) {
	for _, stream := range []bool{true, false} {
		t.Run(fmt.Sprintf("streamed %t", stream), func(t *testing.T) {
			s := newGPTSession(t, stream)
			s.loop(t)
			s.session.Forget()
			counted := testutil.ToFloat64(metrics.ThinkingLeftOut.WithLabelValues("gpt", "provider"))
			s.instruct()
			s.step(t, 1, 2, 0, `blocks=3;changed="provider"`)
			s.step(t, 1, 1, 1, "blocks=3;remembered")
			s.step(t, 0, 1, 2, "blocks=3;remembered")
			require.Equal(t, counted+1, testutil.ToFloat64(metrics.ThinkingLeftOut.WithLabelValues("gpt", "provider")))

			// Once more, while two calls are open.
			s.instruct()
			s.step(t, 2, 1, 3, "blocks=3;remembered")
			s.session.Forget()
			s.step(t, 1, 2, 0, `blocks=4;changed="provider"`)
			s.step(t, 0, 1, 1, "blocks=7;remembered")
		})
	}
}

// Behind Envoy the refusal reaches the client before the Router can read it. The
// session's next request goes through.
func TestBehindEnvoyTheNextRequestIsReadable(t *testing.T) {
	s := newGPTSession(t, true)
	s.behindEnvoy()
	s.loop(t)
	s.session.Forget()
	s.instruct()
	call, requests, _ := s.send(t, 1)
	require.Equal(t, http.StatusBadRequest, call.status)
	require.Contains(t, string(call.body), "could not be verified")
	require.Len(t, requests, 1)
	delete(s.before, "gpt")
	s.step(t, 1, 1, 0, "blocks=3;remembered")
	s.step(t, 0, 1, 1, "blocks=3;remembered")
}

// Another Router that serves the session keeps the same reasoning out.
func TestTheOtherRoutersLeaveUnreadableReasoningOutToo(t *testing.T) {
	publishSharedMemoStore(t)
	s := newGPTSession(t, true)
	s.loop(t)
	s.session.Forget()
	s.instruct()
	s.step(t, 1, 2, 0, `blocks=3;changed="provider"`)
	routerRefusedReasoning = newSessionMemo("refused-reasoning", sessionMemoLimit, sessionMemoBytes)
	s.step(t, 0, 1, 1, "blocks=3;remembered")
}

// Each conversation of a session has reasoning of its own, and its own refusal.
func TestAConversationRemembersItsOwnRefusal(t *testing.T) {
	s := newGPTSession(t, true)
	s.loop(t)
	cell, agent := *s.matrixCell, *s.agent
	agent.headers = append(slices.DeleteFunc(slices.Clone(agent.headers), func(field routing.HeaderField) bool { return field.Name == "thread-id" }),
		routing.HeaderField{Name: "thread-id", Value: "00000000-0000-4000-8000-000000000005"})
	agent.history, cell.agent, cell.before = agent.conversation(&agent), &agent, map[string]agentmatrix.Request{}
	other := gptSession{&boundSession{matrixCell: &cell, h: s.h}}
	other.agent.history.instruct(other.mark + " ON gpt: look through the tests, as a second agent.")
	other.step(t, 1, 1, 0, "")
	s.session.Forget()
	s.instruct()
	s.step(t, 1, 2, 0, `blocks=3;changed="provider"`)
	other.step(t, 1, 2, 0, `blocks=1;changed="provider"`)
	s.step(t, 0, 1, 1, "blocks=3;remembered")
	other.step(t, 0, 1, 1, "blocks=1;remembered")
}

// What OpenAI says, and a gateway that has no deployment to read it.
const (
	unverifiedReasoning = `{"error":{"message":"The encrypted content for item rs_1 could not be verified. Reason: Encrypted content could not be decrypted or parsed.","type":"invalid_request_error","param":null,"code":"invalid_encrypted_content"}}`
	unpinnedReasoning   = `{"message":"The conversation's pinned deployment is temporarily unavailable. Retry the request.","retryable":true}`
)

func reasoningIn(body map[string]any) (items int) {
	input, _ := body["input"].([]any)
	for _, item := range input {
		if item.(map[string]any)["type"] == "reasoning" {
			items++
		}
	}
	return items
}

// When the second try fails, the failover goes on as after any failure, and its
// candidate has a second try of its own. None of that is a failover while the
// second try is answered, even after a status that would be one.
func TestACandidateIsAskedWithoutUnreadableReasoningToo(t *testing.T) {
	for name, tc := range map[string]struct {
		refusal int
		says    string
		second  int // what gpt-a answers to its second try
		stored  bool
		called  []string
	}{
		"answered":            {http.StatusBadRequest, unverifiedReasoning, http.StatusOK, false, []string{"gpt-a", "gpt-a"}},
		"failed":              {http.StatusBadRequest, unverifiedReasoning, http.StatusInternalServerError, false, []string{"gpt-a", "gpt-a", "gpt-b", "gpt-b"}},
		"no deployment there": {http.StatusServiceUnavailable, unpinnedReasoning, http.StatusOK, false, []string{"gpt-a", "gpt-a"}},
		// The ids of the items go first.
		"nor for a stored one": {http.StatusServiceUnavailable, unpinnedReasoning, http.StatusOK, true, []string{"gpt-a", "gpt-a", "gpt-a"}},
	} {
		t.Run(name, func(t *testing.T) {
			agent := newLoopAgent(t, llmprotocol.OpenAIResponsesV1, withLoopModels("gpt-a", "gpt-b"),
				replacing(t, "  - name: agent\n", "  - name: agent\n    fallback: {enabled: true, max_attempts: 2, retryable_status_codes: [400, 500, 503]}\n"))
			agent.stores = tc.stored
			agent.instruct(t, "WORK through the files")
			answers := agent.h.backend.answer
			agent.h.backend.answer = func(w http.ResponseWriter, r *http.Request, body map[string]any) bool {
				switch {
				case reasoningIn(body) > 0:
					w.Header().Set("Content-Type", "application/json")
					w.WriteHeader(tc.refusal)
					_, _ = w.Write([]byte(tc.says))
					return true
				case body["model"] == "gpt-a" && tc.second != http.StatusOK:
					w.WriteHeader(tc.second)
					return true
				}
				return answers(w, r, body)
			}
			answered := agent.toolTurn(t, "package a")
			require.Equal(t, http.StatusOK, answered.status, string(answered.body))
			require.Equal(t, tc.called, answered.called)
			require.Contains(t, answered.header.Get("x-vsr-warnings"), `thinking_left_out;blocks=1;changed="provider"`)
			agent.h.backend.answer = answers
			next := agent.toolTurn(t, "package b")
			require.Equal(t, tc.called[len(tc.called)-1:], next.called)
			require.Equal(t, 1, reasoningIn(next.bodies[0]), "only what the model thought since")
		})
	}
}

// Any other failure says nothing of the reasoning, and one that names it when
// there is none, or none is left, is final.
func TestAnotherFailureLeavesTheReasoningAlone(t *testing.T) {
	for name, tc := range map[string]struct {
		says     string
		without  bool // the request has no reasoning
		called   int
		remained int
	}{
		"another refusal":           {`{"error":{"message":"Invalid value.","type":"invalid_request_error"}}`, false, 1, 1},
		"nothing to leave out":      {unverifiedReasoning, true, 1, 0},
		"nothing left to leave out": {unverifiedReasoning, false, 2, 0},
	} {
		t.Run(name, func(t *testing.T) {
			agent := newLoopAgent(t, llmprotocol.OpenAIResponsesV1, withLoopModels("gpt-a"))
			agent.instruct(t, "WORK through the files")
			if tc.without {
				agent.history = slices.DeleteFunc(agent.history, func(item any) bool {
					kept, _ := item.(map[string]any)
					return kept["type"] == "reasoning"
				})
			}
			agent.answer("package a")
			answers := agent.h.backend.answer
			agent.h.backend.answer = func(w http.ResponseWriter, _ *http.Request, _ map[string]any) bool {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusBadRequest)
				_, _ = w.Write([]byte(tc.says))
				return true
			}
			refused := agent.exchange(t)
			require.Equal(t, http.StatusBadRequest, refused.status)
			require.Len(t, refused.called, tc.called)
			agent.h.backend.answer = answers
			require.Equal(t, tc.remained, reasoningIn(agent.exchange(t).bodies[0]))
		})
	}
}

// Whoever is asked once more is asked for the same thing as in every later
// request: an item that a provider refuses without its reasoning goes with it.
func TestABodyLosesWhatItsRequestLoses(t *testing.T) {
	const body = `{"model":"m","store":false,"include":["reasoning.encrypted_content"],"input":[
		{"type":"message","id":"msg_u","role":"user","content":[{"type":"input_text","text":"Look it up & draw it."}]},
		{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"I look."}],"encrypted_content":"one"},
		{"type":"web_search_call","id":"ws_1","status":"completed","action":{"type":"search","query":"q"}},
		{"type":"reasoning","id":"rs_2","summary":[],"encrypted_content":"two"},
		{"type":"message","id":"msg_1","role":"assistant","status":"completed","phase":"commentary","content":[{"type":"output_text","text":"Found it.","annotations":[]}]},
		{"type":"function_call","id":"fc_1","call_id":"call_1","name":"draw","arguments":"{\"what\":\"<it>\"}"},
		{"type":"function_call_output","call_id":"call_1","output":"Drawn."}]}`
	engine := protocolcodec.NewBuiltinEngine()
	request, envelope, _, err := engine.DecodeRequestForMutation(llmprotocol.OpenAIResponsesV1, []byte(body))
	require.NoError(t, err)
	encode := func(request llmprotocol.Request) []byte {
		encoded, err := engine.EncodeRequest(llmprotocol.OpenAIResponsesV1, request, envelope)
		require.NoError(t, err)
		return encoded.Body
	}
	left := encode(llmprotocol.WithoutEncryptedReasoning(request, len(request.Messages)))
	require.JSONEq(t, gjson.GetBytes(left, "input").Raw, gjson.GetBytes(withoutReasoningItems(encode(request)), "input").Raw)
	kinds := func(body []byte) (kinds []string) {
		for _, item := range gjson.GetBytes(body, "input").Array() {
			kinds = append(kinds, strings.TrimSpace(item.Get("type").Str+" "+item.Get("id").Str))
		}
		return kinds
	}
	require.Equal(t, []string{"message", "message", "function_call", "function_call_output"}, kinds(left))

	_, places := encryptedItems(request.Messages)
	first := kinds(encode(llmprotocol.WithoutEncryptedReasoning(request, places[0])))
	require.True(t, slices.Contains(first, "reasoning rs_2") && !slices.Contains(first, "reasoning rs_1"), first)
}

func TestWhatSaysThatReasoningIsUnreadable(t *testing.T) {
	const bad, away = http.StatusBadRequest, http.StatusServiceUnavailable
	for reply, status := range map[string]int{
		unverifiedReasoning: bad,
		unpinnedReasoning:   away,
		`{"error":{"message":"The request is invalid.","code":"invalid_encrypted_content"}}`:                                                                        bad,
		`{"error":{"message":"Generate predicted (responses) by OpenAI returned BadRequest. Reason: The encrypted content for item rs_1 could not be verified."}}`:  bad,
		`{"error":{"code":"validation_error","message":"invalid encrypted reasoning","param":null,"type":"invalid_request_error"}}`:                                 bad,
		`{"error":{"message":"Item 'rs_1' of type 'reasoning' was provided without its required following item.","type":"invalid_request_error"}}`:                  0,
		`{"error":{"message":"Encrypted content isn't supported here.","type":"invalid_request_error"},"note":"The account's email address could not be verified"}`: 0,
		`{"error":{"message":"The model is overloaded. Try again later.","type":"server_error"}}`:                                                                   0,
	} {
		for _, answered := range []int{bad, away, http.StatusInternalServerError} {
			require.Equal(t, answered == status, refusesReasoning(answered, []byte(reply)), "%d %s", answered, reply)
		}
	}
}
