package extproc

import (
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/agentmatrix"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// itemsIn are the model's items in a Responses request: how many have an id, how
// many have none, and how many hold encrypted reasoning.
func itemsIn(body []byte) (named, unnamed, encrypted int) {
	for _, item := range gjson.GetBytes(body, "input").Array() {
		kind := item.Get("type").Str
		if kind != "reasoning" && kind != "function_call" && item.Get("role").Str != "assistant" {
			continue
		}
		if item.Get("id").Str != "" {
			named++
		} else {
			unnamed++
		}
		if item.Get("encrypted_content").Str != "" {
			encrypted++
		}
	}
	return named, unnamed, encrypted
}

// gives sends the client's history and requires an answer after so many tries. It
// returns the request that was answered.
func (s gptSession) gives(t *testing.T, calls, tries int) agentmatrix.Request {
	t.Helper()
	call, requests, _ := s.send(t, calls)
	require.Equal(t, http.StatusOK, call.status, string(call.body))
	require.Len(t, requests, tries)
	require.Equal(t, s.backend.model, requests[tries-1].Model)
	require.NotContains(t, call.header.Get("x-vsr-warnings"), "thinking_left_out", "nothing is lost with an id")
	if calls > 0 {
		s.agent.history.answer([]string{"alpha\n", "beta\n"})
	}
	return requests[tries-1]
}

func (s gptSession) turnTo(model string) {
	s.backend.model = model
	s.instruct()
}

// A gateway takes a conversation to the deployment that the ids of its items come
// from, and refuses it there for another model. So a GPT gets the ids of its own
// items, and all of another's but the ids.
func TestAnItemsIDGoesToTheModelThatGaveIt(t *testing.T) {
	for _, stream := range []bool{true, false} {
		t.Run(fmt.Sprintf("streamed %t", stream), func(t *testing.T) {
			s := newGPTSession(t, stream)
			check := func(got agentmatrix.Request, own, others, encrypted int) {
				t.Helper()
				named, unnamed, blobs := itemsIn(got.Body)
				require.Equal(t, []int{own, others, encrypted}, []int{named, unnamed, blobs}, "with an id, without, encrypted: %s", got.Body)
			}
			s.turnTo("other-gpt")
			check(s.gives(t, 1, 1), 0, 0, 0)
			check(s.gives(t, 0, 1), 3, 0, 1) // its reasoning, its message and its call
			s.turnTo("gpt")
			check(s.gives(t, 1, 1), 0, 5, 2)
			check(s.gives(t, 0, 1), 3, 5, 3)
			s.turnTo("other-gpt")
			check(s.gives(t, 0, 1), 5, 5, 4)
		})
	}
}

// Where nothing says who gave an id, as in a session from elsewhere, the gateway's
// refusal does. The Router asks once more, and the later requests go without the
// ids so far at once, whichever Router serves them.
func TestASessionOutlivesIDsFromElsewhere(t *testing.T) {
	for name, reasons := range map[string]bool{"with encrypted reasoning": true, "without any": false} {
		t.Run(name, func(t *testing.T) {
			publishSharedMemoStore(t)
			s := newGPTSession(t, true)
			s.silent = !reasons
			s.turnTo("other-gpt")
			s.gives(t, 1, 1)
			s.gives(t, 0, 1)
			forget := func() {
				routerReasoningSigners = newSessionMemo("reasoning-signers", sessionMemoLimit, sessionMemoBytes)
			}
			publishSharedMemoStore(t) // which knows nothing
			forget()
			s.turnTo("gpt")
			got := s.gives(t, 1, 2)
			named, _, encrypted := itemsIn(got.Body)
			require.Zero(t, named)
			require.Equal(t, reasons, encrypted > 0, "the reasoning stays")
			forget()
			got = s.gives(t, 0, 1)
			named, _, _ = itemsIn(got.Body)
			require.Equal(t, map[bool]int{true: 3, false: 2}[reasons], named, "its own")
		})
	}
}

// Behind Envoy the refusal reaches the client, which sends its request again.
func TestBehindEnvoyTheNextRequestGoesWithoutTheIDs(t *testing.T) {
	s := newGPTSession(t, true)
	s.behindEnvoy()
	s.turnTo("other-gpt")
	s.gives(t, 1, 1)
	resetReasoningSigners(t)
	s.turnTo("gpt")
	call, requests, _ := s.send(t, 1)
	require.Equal(t, http.StatusServiceUnavailable, call.status)
	require.Len(t, requests, 1)
	named, _, encrypted := itemsIn(s.gives(t, 1, 1).Body)
	require.Equal(t, []int{0, 1}, []int{named, encrypted})
}

// Only a client that returns items has their ids on record.
func TestTheRecordHasTheIDsThatComeBack(t *testing.T) {
	for index, name := range []string{"Claude Code", "Codex"} {
		t.Run(name, func(t *testing.T) {
			s := newStrictSession(t, matrixHarnesses[index], matrixBackends[1], false)
			require.Equal(t, name, s.harness.name)
			s.instruct()
			call, _, _ := s.send(t, 1)
			require.Equal(t, http.StatusOK, call.status, string(call.body))
			recorded := 0
			for key := range routerReasoningSigners.entries {
				if strings.HasPrefix(key.id, itemIDKey("")) {
					recorded++
				}
			}
			require.Equal(t, name == "Codex", recorded > 0, "%d ids", recorded)
		})
	}
}

// A client can leave its conversation with the Router. What it holds of another
// GPT's goes out without the ids too.
func TestAStoredConversationGoesOnWithAnotherGPT(t *testing.T) {
	providers, server := matrixProviders(t)
	resetReasoningSigners(t)
	h := newServedModelHarness(t, func(string) string { return matrixDocument(strings.TrimPrefix(server.URL, "http://")) })
	session, mark := providers.Session("stored")
	session.Strict()
	ask := func(model, previous string) string {
		t.Helper()
		session.Script(agentmatrix.Step{Thinking: "I think.", Text: "Said."})
		body, err := json.Marshal(map[string]any{
			"model": "vllm-sr/auto", "input": mark + " ON " + model + ": go on.", "previous_response_id": previous,
			"include": []string{"reasoning.encrypted_content"}, "store": true,
		})
		require.NoError(t, err)
		call := h.exchange(t, "/v1/responses", string(body))
		require.Equal(t, http.StatusOK, call.status, string(call.body))
		requests := session.Take()
		require.Len(t, requests, 1)
		require.Equal(t, model, requests[0].Model)
		return gjson.GetBytes(call.body, "id").Str
	}
	last := ask("other-gpt", "")
	last = ask("gpt", last)
	last = ask("gpt", last)
	ask("other-gpt", last)
}

// A Chat client that keeps the whole message sends its id back. That is no item's.
func TestAChatMessagesIDGoesToNoResponsesBackend(t *testing.T) {
	r := &OpenAIRouter{}
	request := llmprotocol.Request{
		Trusted: llmprotocol.TrustedMetadata{SourceFormat: llmprotocol.OpenAIChatV1},
		Messages: []llmprotocol.Message{
			{ID: "msg_u", Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Go on."}}},
			{ID: "msg_1", Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Done."}}},
		},
	}
	projected := r.projectItemIDs(nil, request, "gpt", llmprotocol.OpenAIResponsesV1)
	require.Equal(t, []string{"msg_u", ""}, []string{projected.Messages[0].ID, projected.Messages[1].ID})
	require.Equal(t, "msg_1", request.Messages[1].ID, "the caller's request")
	require.Greater(t, projected.Generation, request.Generation)
	require.Equal(t, request, r.projectItemIDs(nil, request, "claude", llmprotocol.AnthropicMessagesV1))
}

// The gateway's refusal is no overload: the model itself is asked once more before
// another one is. Whoever comes next gets no ids at once, and a candidate that is
// refused is asked once more as well.
func TestARefusalOfIDsIsNoOverload(t *testing.T) {
	for name, tc := range map[string]struct {
		first, second int // what gpt-a answers with the ids, and without
		called        []string
	}{
		"answered":  {http.StatusServiceUnavailable, http.StatusOK, []string{"gpt-a", "gpt-a"}},
		"failed":    {http.StatusServiceUnavailable, http.StatusInternalServerError, []string{"gpt-a", "gpt-a", "gpt-b"}},
		"candidate": {http.StatusInternalServerError, http.StatusOK, []string{"gpt-a", "gpt-b", "gpt-b"}},
	} {
		t.Run(name, func(t *testing.T) {
			agent := newLoopAgent(t, llmprotocol.OpenAIResponsesV1, withLoopModels("gpt-a", "gpt-b"),
				replacing(t, "  - name: agent\n", "  - name: agent\n    fallback: {enabled: true, max_attempts: 2, retryable_status_codes: [500, 503]}\n"))
			agent.instruct(t, "WORK through the files")
			agent.history = slices.DeleteFunc(agent.history, func(item any) bool {
				kept, _ := item.(map[string]any)
				return kept["type"] == "reasoning"
			})
			resetReasoningSigners(t)
			answers := agent.h.backend.answer
			agent.h.backend.answer = func(w http.ResponseWriter, r *http.Request, body map[string]any) bool {
				sent, _ := json.Marshal(body)
				named, _, _ := itemsIn(sent)
				status := http.StatusOK
				switch {
				case body["model"] == "gpt-a" && named > 0:
					status = tc.first
				case body["model"] == "gpt-a":
					status = tc.second
				case named > 0:
					status = http.StatusServiceUnavailable
				}
				if status == http.StatusOK {
					return answers(w, r, body)
				}
				w.WriteHeader(status)
				if status == http.StatusServiceUnavailable {
					_, _ = w.Write([]byte(unpinnedReasoning))
				}
				return true
			}
			answered := agent.toolTurn(t, "package a")
			require.Equal(t, http.StatusOK, answered.status, string(answered.body))
			require.Equal(t, tc.called, answered.called)
		})
	}
}

// Another 503 says nothing of the ids.
func TestAnotherOverloadKeepsTheIDs(t *testing.T) {
	agent := newLoopAgent(t, llmprotocol.OpenAIResponsesV1, withLoopModels("gpt-a"))
	agent.instruct(t, "WORK through the files")
	agent.answer("package a")
	answers := agent.h.backend.answer
	agent.h.backend.answer = func(w http.ResponseWriter, _ *http.Request, _ map[string]any) bool {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = w.Write([]byte(`{"error":{"message":"Overloaded"}}`))
		return true
	}
	agent.exchange(t)
	agent.h.backend.answer = answers
	sent, err := json.Marshal(agent.exchange(t).bodies[0])
	require.NoError(t, err)
	named, unnamed, _ := itemsIn(sent)
	require.NotZero(t, named)
	require.Zero(t, unnamed)
}

// Whoever is asked once more is asked for the same thing as in every later request.
func TestABodyLosesTheIDsItsRequestLoses(t *testing.T) {
	const body = `{"model":"m","store":false,"input":[
		{"type":"message","id":"msg_u","role":"user","content":[{"type":"input_text","text":"Look it up & draw it."}]},
		{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"I look."}],"encrypted_content":"one"},
		{"type":"web_search_call","id":"ws_1","status":"completed","action":{"type":"search","query":"q"}},
		{"type":"message","id":"msg_1","role":"assistant","status":"completed","phase":"commentary","content":[{"type":"output_text","text":"Found it.","annotations":[]}]},
		{"type":"function_call","id":"fc_1","call_id":"call_1","name":"draw","arguments":"{\"what\":\"<it>\"}"},
		{"type":"function_call_output","id":"fco_1","call_id":"call_1","output":"Drawn."},
		{"type":"custom_tool_call","id":"ctc_1","call_id":"call_2","name":"patch","input":"*** Begin"},
		{"type":"custom_tool_call_output","call_id":"call_2","output":"Done."},
		{"type":"image_generation_call","id":"ig_1","status":"completed","result":"aGk="}]}`
	engine := protocolcodec.NewBuiltinEngine()
	request, envelope, _, err := engine.DecodeRequestForMutation(llmprotocol.OpenAIResponsesV1, []byte(body))
	require.NoError(t, err)
	left, ids := llmprotocol.WithoutItemIDs(request, everyID)
	require.Equal(t, []string{"rs_1", "msg_1", "fc_1", "ctc_1"}, ids)
	encoded, err := engine.EncodeRequest(llmprotocol.OpenAIResponsesV1, left, envelope)
	require.NoError(t, err)
	var of []string
	for _, sent := range [][]byte{withoutItemIDs([]byte(body)), encoded.Body} {
		var kept []string
		for _, item := range gjson.GetBytes(sent, "input").Array() {
			kept = append(kept, item.Get("type").Str+" "+item.Get("id").Str)
		}
		of = append(of, strings.Join(kept, "|"))
	}
	require.Equal(t, "message msg_u|reasoning |web_search_call ws_1|message |function_call |function_call_output fco_1|custom_tool_call |custom_tool_call_output |image_generation_call ig_1", of[0])
	require.Equal(t, of[0], of[1])
}
