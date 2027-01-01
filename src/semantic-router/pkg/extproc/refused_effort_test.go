package extproc

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/agentmatrix"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// pacedSession is a session whose instructions differ in effort, with a provider that
// may take one effort for the whole conversation (agentmatrix.Session.Steady).
type pacedSession struct{ *boundSession }

func newPacedSession(t *testing.T, harness, backend int, stream bool) pacedSession {
	t.Helper()
	saved := routerPlacedEfforts
	forgetPlacedEfforts()
	t.Cleanup(func() { routerPlacedEfforts = saved })
	t.Cleanup(messageEffortRefusals.Clear) // the next test's backend may listen on the same port
	return pacedSession{newStrictSession(t, matrixHarnesses[harness], matrixBackends[backend], stream)}
}

func forgetPlacedEfforts() {
	routerPlacedEfforts = newSessionMemo("placed-efforts", sessionMemoLimit, sessionMemoBytes)
}

// says is a new instruction, which the model is to follow with much effort or little.
func (s pacedSession) says(harder bool) {
	name := s.backend.model
	if harder {
		name += "-harder"
	}
	s.agent.history.instruct(s.mark + " ON " + name + ": go on.")
}

// gives sends the client's history and requires an answer after so many tries, at
// this effort, in a request that has so many efforts in its conversation and this one
// of its own.
func (s pacedSession) gives(t *testing.T, calls, tries int, effort, own string, placed int) servedCall {
	t.Helper()
	call, requests, _ := s.send(t, calls)
	require.Equal(t, http.StatusOK, call.status, string(call.body))
	require.Len(t, requests, tries)
	got := requests[tries-1]
	require.Equal(t, []any{effort, own, placed}, []any{got.Effort, ownEffort(got.Body), effortsIn(got.Body)})
	record, ok := s.h.router.findRouterReplayRecord(call.header.Get("x-vsr-replay-id"))
	require.True(t, ok)
	require.Equal(t, effort, record.ReasoningEffort)
	if calls > 0 {
		s.agent.history.answer([]string{"alpha\n", "beta\n"})
	}
	return call
}

func ownEffort(body []byte) string {
	return gjson.GetBytes(body, "output_config.effort").Str + gjson.GetBytes(body, "reasoning.effort").Str
}

func effortsIn(body []byte) (count int) {
	for _, item := range append(gjson.GetBytes(body, "messages").Array(), gjson.GetBytes(body, "input").Array()...) {
		if item.Get("output_config").Exists() || item.Get("type").Str == "configuration_update" {
			count++
		}
	}
	return count
}

// The provider refuses the first change of the effort. The Router sends the request
// once more with the effort as its own, and every later one so at once.
func TestASessionOutlivesARefusedEffort(t *testing.T) {
	for name, harness := range map[string]int{"Claude Code on a Claude": 0, "Codex on a GPT": 1} {
		for _, stream := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s, streamed %t", name, stream), func(t *testing.T) {
				s := newPacedSession(t, harness, harness, stream)
				s.session.Steady()
				s.says(false)
				s.gives(t, 1, 1, "low", "low", 0)
				s.gives(t, 0, 1, "low", "low", 0)
				s.says(true)
				s.gives(t, 1, 2, "high", "high", 0)
				s.gives(t, 0, 1, "high", "high", 0)
				s.says(false)
				s.gives(t, 1, 1, "low", "low", 0)
				s.gives(t, 0, 1, "low", "low", 0)
			})
		}
	}
}

// A gateway can change its mind in a session that has an effort in place. The thinking
// behind that effort is bound to it, so it goes in a third try.
func TestAGatewayStopsTakingEfforts(t *testing.T) {
	s := newPacedSession(t, 0, 0, true)
	s.says(false)
	s.gives(t, 0, 1, "low", "low", 0)
	s.says(true)
	s.gives(t, 1, 1, "high", "low", 1)
	s.gives(t, 0, 1, "high", "low", 1)
	s.session.Steady()
	s.says(false)
	call := s.gives(t, 1, 3, "low", "low", 0)
	require.Contains(t, call.header.Get("x-vsr-warnings"), `thinking_left_out;blocks=2;changed="messages"`)
	s.gives(t, 0, 1, "low", "low", 0)
}

// The places are forgotten for all Routers, so one that hasn't met the refusal sends
// none of them. It meets its own at the next change.
func TestAnotherRouterDoesNotRepeatARefusedEffort(t *testing.T) {
	publishSharedMemoStore(t)
	s := newPacedSession(t, 0, 0, true)
	s.session.Steady()
	s.says(false)
	s.gives(t, 0, 1, "low", "low", 0)
	s.says(true)
	s.gives(t, 1, 2, "high", "high", 0)
	forgetPlacedEfforts()
	messageEffortRefusals.Clear()
	s.gives(t, 0, 1, "high", "high", 0)
	s.says(false)
	s.gives(t, 0, 2, "low", "low", 0)
}

// Behind Envoy the refusal reaches the client, which sends its request again.
func TestBehindEnvoyTheNextRequestHasItsOwnEffort(t *testing.T) {
	s := newPacedSession(t, 0, 0, true)
	s.behindEnvoy()
	s.session.Steady()
	s.says(false)
	s.gives(t, 0, 1, "low", "low", 0)
	s.says(true)
	call, requests, _ := s.send(t, 1)
	require.Equal(t, http.StatusBadRequest, call.status)
	require.Contains(t, string(call.body), "Extra inputs are not permitted")
	require.Len(t, requests, 1)
	s.gives(t, 0, 1, "high", "high", 0)
}

// A client can set efforts in its conversation itself, which a gateway may not take
// either.
func TestAClientsOwnEffortsOutliveARefusal(t *testing.T) {
	s := newPacedSession(t, 0, 0, false)
	s.session.Steady()
	for _, tries := range []int{2, 1} {
		s.session.Script(agentmatrix.Step{Text: "Built."})
		call := s.h.exchange(t, "/v1/messages", `{"model":"claude","max_tokens":4096,"thinking":{"type":"adaptive"},"output_config":{"effort":"low"},"messages":[
			{"role":"user","content":"`+s.mark+` Plan it."},{"role":"assistant","content":"Planned."},{"role":"system","content":[],"output_config":{"effort":"high"}},
			{"role":"user","content":"Now build it."}]}`, routing.HeaderField{Name: "anthropic-beta", Value: messageEffortBeta})
		require.Equal(t, http.StatusOK, call.status, string(call.body))
		requests := s.session.Take()
		require.Len(t, requests, tries)
		require.Equal(t, []any{"high", 0}, []any{ownEffort(requests[tries-1].Body), effortsIn(requests[tries-1].Body)})
	}
}

// Any other refusal is the client's to read, and none without an effort in place is
// for that.
func TestWhatRefusesAnEffort(t *testing.T) {
	const claude, gpt = llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIResponsesV1
	r := pacedRouter(t, "claude")
	t.Cleanup(messageEffortRefusals.Clear)
	for reply, format := range map[string]llmprotocol.WireFormat{
		"messages.7.output_config: Extra inputs are not permitted":                                                                   claude,
		"output_config.effort requires a model that supports per-turn effort; this model does not":                                   claude,
		"Reason: The 'configuration_update' item type is not supported with this model.":                                             gpt,
		"messages.7.content.0: Extra inputs are not permitted":                                                                       "",
		"output_config.effort: Input should be 'low', 'medium', 'high', 'xhigh' or 'max'":                                            "",
		"messages.8.content.0: Invalid `signature` in `thinking` block. The block is bound to a different conversation.":             "",
		"Invalid value: 'none'. Supported values are: 'low', 'medium', 'high', 'xhigh', and 'max'. param: input[4].reasoning.effort": "",
	} {
		for _, backend := range []llmprotocol.WireFormat{claude, gpt, llmprotocol.OpenAIChatV1} {
			for _, status := range []int{http.StatusBadRequest, http.StatusUnprocessableEntity, http.StatusInternalServerError} {
				for _, inPlace := range []bool{true, false} {
					messageEffortRefusals.Clear()
					ctx := &RequestContext{placedEffort: &placedEffort{inPlace: inPlace}}
					want := inPlace && backend == format && status != http.StatusInternalServerError
					require.Equal(t, want, r.noteEffortRefusal(ctx, "claude", backend, status, []byte(reply)), "%s %d %s", backend, status, reply)
					require.Equal(t, want, r.refusesMessageEfforts("claude"))
				}
			}
		}
	}
	require.False(t, r.noteEffortRefusal(&RequestContext{}, "claude", claude, http.StatusBadRequest, []byte("messages.7.output_config: no")))
}

// Whoever is asked once more is asked for the same thing as when the efforts are the
// request's own from the start.
func TestABodyTakesTheEffortsItsRequestTakes(t *testing.T) {
	for format, body := range map[llmprotocol.WireFormat]string{
		llmprotocol.AnthropicMessagesV1: `{"model":"m","max_tokens":9,"output_config":{"effort":"low"},"messages":[{"role":"user","content":[{"type":"text","text":"One & two."}]},
			{"role":"assistant","content":[{"type":"text","text":"Done."}]},{"role":"system","content":[],"output_config":{"effort":"max"}},
			{"role":"user","content":[{"type":"text","text":"<three>"}]},{"role":"system","content":[{"type":"text","text":"Be brief."}],"output_config":{"effort":"high"}}]}`,
		llmprotocol.OpenAIResponsesV1: `{"model":"m","reasoning":{"effort":"low","summary":"auto"},"input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"One & two."}]},
			{"type":"configuration_update","reasoning":{"effort":"high"}},{"type":"message","role":"user","content":[{"type":"input_text","text":"<three>"}]}]}`,
	} {
		left := withOwnEffort([]byte(body), format, "high")
		require.Equal(t, []any{"high", 0}, []any{ownEffort(left), effortsIn(left)}, string(left))
		for _, kept := range []string{`"One & two."`, `"<three>"`} {
			require.Contains(t, string(left), kept)
		}
		require.Equal(t, strings.Contains(body, "Be brief."), strings.Contains(string(left), "Be brief."))
		require.Equal(t, strings.Contains(body, `"summary":"auto"`), strings.Contains(string(left), `"summary":"auto"`))
	}
}

// The read that keeps a Claude's prompt warm repeats the request that the provider
// took: with an effort in its place, and the header that it needs, or without.
func TestAReadRepeatsTheEffortTheProviderTook(t *testing.T) {
	for name, tc := range map[string]struct {
		steady bool
		placed int
		betas  string
	}{
		"in its place":         {false, 1, "some-feature-2026-01-01," + messageEffortBeta},
		"as the request's own": {true, 0, "some-feature-2026-01-01"},
	} {
		t.Run(name, func(t *testing.T) {
			saved := routerPlacedEfforts
			forgetPlacedEfforts()
			t.Cleanup(func() { routerPlacedEfforts = saved })
			t.Cleanup(messageEffortRefusals.Clear)
			h, provider := newWarmHarness(t, keepWarm("{enabled: true, max_reads: 1}"))
			provider.set(func(p *warmProvider) { p.steady = tc.steady })
			params := h.router.Config.ModelConfig["plain-msg"]
			params.MidConversationEffort = true
			h.router.Config.ModelConfig["plain-msg"] = params
			extra := func(effort string) map[string]any {
				return map[string]any{"thinking": map[string]any{"type": "adaptive"}, "output_config": map[string]any{"effort": effort}}
			}
			opening := warmRequest(t, "PLAINMSG build it", false, extra("low"))
			require.Equal(t, http.StatusOK, h.send(t, "/v1/messages", opening, warmSession(t)...).status)
			next := extra("high")
			next["messages"] = []any{
				map[string]any{"role": "user", "content": "PLAINMSG build it"},
				map[string]any{"role": "assistant", "content": "Built."},
				map[string]any{"role": "user", "content": "PLAINMSG now fix the tests"},
			}
			require.Equal(t, http.StatusOK, h.send(t, "/v1/messages", warmRequest(t, "", false, next), warmSession(t)...).status)
			last := func() warmCall {
				reads := provider.reads()
				if len(reads) == 0 {
					return warmCall{}
				}
				return reads[len(reads)-1]
			}
			require.Eventually(t, func() bool { return len(thingsSaid(last().body)) == 3+tc.placed }, 5*time.Second, 5*time.Millisecond)
			read, err := json.Marshal(last().body)
			require.NoError(t, err)
			require.Equal(t, tc.placed, effortsIn(read))
			require.Equal(t, tc.betas, last().header.Get("anthropic-beta"))
		})
	}
}

func thingsSaid(body map[string]any) []any {
	messages, _ := body["messages"].([]any)
	return messages
}
