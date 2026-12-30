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
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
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

// stored is the session of a client that has the provider keep its conversation.
func (s gptSession) stored() gptSession {
	s.agent.settings["store"] = json.RawMessage("true")
	return s
}

func requireItems(t *testing.T, got agentmatrix.Request, named, unnamed, encrypted int) {
	t.Helper()
	own, others, blobs := itemsIn(got.Body)
	require.Equal(t, []int{named, unnamed, encrypted}, []int{own, others, blobs}, "with an id, without, encrypted: %s", got.Body)
}

// Codex has its provider keep nothing, and sends every item with its id. Nothing is
// lost without them, and any deployment can answer. The other clients of the matrix
// have the same (checkRequest).
func TestAnUnstoredRequestNamesNoItem(t *testing.T) {
	for _, stream := range []bool{true, false} {
		t.Run(fmt.Sprintf("streamed %t", stream), func(t *testing.T) {
			s := newGPTSession(t, stream)
			s.turnTo("other-gpt")
			requireItems(t, s.gives(t, 1, 1), 0, 0, 0)
			requireItems(t, s.gives(t, 0, 1), 0, 3, 1) // its reasoning, its message and its call
			s.turnTo("gpt")
			requireItems(t, s.gives(t, 1, 1), 0, 5, 2)
			resetReasoningSigners(t)
			requireItems(t, s.gives(t, 0, 1), 0, 8, 3)
		})
	}
}

func TestWhoseItemsAreStored(t *testing.T) {
	yes, no := llmprotocol.Bool(true), llmprotocol.Bool(false)
	recorded := func(store *bool) *ResponseObjectState {
		return &ResponseObjectState{StoreSet: store != nil, ShouldStore: store == nil || *store}
	}
	login := &config.RouterConfig{}
	login.ProviderProfiles = map[string]config.ProviderProfile{"chatgpt": {AuthCredential: config.CredentialCaller}}
	for name, tc := range map[string]struct {
		client llmprotocol.WireFormat
		store  *bool
		state  *ResponseObjectState
		config *config.RouterConfig
		want   bool
	}{
		"a Responses client says nothing": {client: llmprotocol.OpenAIResponsesV1, want: true},
		"it stores":                       {client: llmprotocol.OpenAIResponsesV1, store: yes, want: true},
		"it doesn't":                      {client: llmprotocol.OpenAIResponsesV1, store: no},
		"it said nothing":                 {client: llmprotocol.OpenAIResponsesV1, state: recorded(nil), want: true},
		"it said that it stores":          {client: llmprotocol.OpenAIResponsesV1, state: recorded(yes), want: true},
		"it said that it doesn't":         {client: llmprotocol.OpenAIResponsesV1, state: recorded(no)},
		"its shadow":                      {client: llmprotocol.OpenAIResponsesV1, store: no, state: recorded(yes)},
		"on a person's login":             {client: llmprotocol.OpenAIResponsesV1, store: yes, config: login},
		"a Chat client":                   {client: llmprotocol.OpenAIChatV1, store: yes},
		"a Messages client":               {client: llmprotocol.AnthropicMessagesV1},
	} {
		request := &llmprotocol.Request{Trusted: llmprotocol.TrustedMetadata{SourceFormat: tc.client}, Store: tc.store}
		require.Equal(t, tc.want, (&OpenAIRouter{Config: tc.config}).storesItems(&RequestContext{ResponseObjectState: tc.state}, request), name)
	}
}

// A gateway takes a conversation to the deployment that the ids of its items come
// from, and refuses it there for another model. So where the provider keeps the
// conversation, a GPT gets the ids of its own items, and all of another's but the ids.
func TestAnItemsIDGoesToTheModelThatGaveIt(t *testing.T) {
	for _, stream := range []bool{true, false} {
		t.Run(fmt.Sprintf("streamed %t", stream), func(t *testing.T) {
			s := newGPTSession(t, stream).stored()
			s.turnTo("other-gpt")
			requireItems(t, s.gives(t, 1, 1), 0, 0, 0)
			requireItems(t, s.gives(t, 0, 1), 3, 0, 1)
			s.turnTo("gpt")
			requireItems(t, s.gives(t, 1, 1), 0, 5, 2)
			requireItems(t, s.gives(t, 0, 1), 3, 5, 3)
			s.turnTo("other-gpt")
			requireItems(t, s.gives(t, 0, 1), 5, 5, 4)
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
			s := newGPTSession(t, true).stored()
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
	s := newGPTSession(t, true).stored()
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

// Only a conversation that the provider keeps has the ids of its items on record.
func TestTheRecordHasTheIDsThatGoOutAgain(t *testing.T) {
	for _, store := range []string{"true", "false"} {
		t.Run("store "+store, func(t *testing.T) {
			s := newGPTSession(t, false)
			s.agent.settings["store"] = json.RawMessage(store)
			s.instruct()
			call, _, _ := s.send(t, 1)
			require.Equal(t, http.StatusOK, call.status, string(call.body))
			recorded := 0
			for key := range routerReasoningSigners.entries {
				if strings.HasPrefix(key.id, itemIDKey("")) {
					recorded++
				}
			}
			require.Equal(t, store == "true", recorded > 0, "%d ids", recorded)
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
			{ID: "msg_1", Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentReasoning, Text: "I think."}, {Kind: llmprotocol.ContentText, Text: "Done."}}},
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
			agent.stores = true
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
	agent.stores = true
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
		{"type":"reasoning","id":"rs_0","summary":[],"content":[{"type":"reasoning_text","text":"An open model's."}]},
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
	require.Equal(t, "message msg_u|reasoning rs_0|reasoning |web_search_call ws_1|message |function_call |function_call_output fco_1|custom_tool_call |custom_tool_call_output |image_generation_call ig_1", of[0])
	require.Equal(t, of[0], of[1])
}
