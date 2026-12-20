package extproc

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

// withResponseStore keeps Responses objects in the Router's own memory store,
// and adds failgpt: fail-search-gpt, then search-gpt.
func withResponseStore(cfg string) string {
	cfg = strings.Replace(cfg, "    router_replay: {store_backend: memory}\n",
		"    router_replay: {store_backend: memory}\n    response_api: {enabled: true, store_backend: memory}\n", 1)
	return strings.Replace(cfg, "    decisions:\n", `        - {name: failgpt, operator: OR, keywords: ["FAILGPT"], case_sensitive: true}
    decisions:
      - name: failgpt
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: failgpt}]}
        modelRefs: [{model: fail-search-gpt}, {model: search-gpt}]
        fallback: {enabled: true, max_attempts: 2}
`, 1)
}

// storeCases are the store a client can send: none, true or false, as the
// field a request body carries and the value a backend must get.
var storeCases = []struct {
	name, field string
	want        any
}{
	{"store unset", "", nil},
	{"store true", `"store":true,`, true},
	{"store false", `"store":false,`, false},
}

// responseID is the id of the Responses object a client got, buffered or
// streamed.
func responseID(t *testing.T, body []byte) string {
	t.Helper()
	var object struct {
		ID string `json:"id"`
	}
	if json.Unmarshal(body, &object) == nil && object.ID != "" {
		return object.ID
	}
	for _, line := range strings.Split(string(body), "\n") {
		var event struct {
			Type     string `json:"type"`
			Response struct {
				ID string `json:"id"`
			} `json:"response"`
		}
		if json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &event) == nil && event.Type == "response.completed" {
			return event.Response.ID
		}
	}
	t.Fatalf("no response id in %s", body)
	return ""
}

// A Responses backend gets the store its client sent, as sent, and none when
// it sent none, on the decision's choice and on a fallback candidate alike. A
// Chat client's store reaches a Responses backend the same way.
func TestAResponsesBackendGetsTheClientsStoreAsSent(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			h := newServedModelHarness(t, withSearchModels, withResponseStore)
			for _, test := range storeCases {
				answer := h.send(t, "/v1/responses", fmt.Sprintf(`{"model":"vllm-sr/auto","stream":%t,%s"input":"SEARCHGPT hi"}`, stream, test.field))
				require.Equal(t, http.StatusOK, answer.status, "%s: %s", test.name, answer.body)
				require.Equal(t, []string{"search-gpt"}, answer.called, test.name)
				require.Equal(t, test.want, answer.bodies[0]["store"], test.name)

				chat := h.send(t, "/v1/chat/completions", fmt.Sprintf(`{"model":"vllm-sr/auto","stream":%t,%s"messages":[{"role":"user","content":"SEARCHGPT hi"}]}`, stream, test.field))
				require.Equal(t, http.StatusOK, chat.status, "chat %s: %s", test.name, chat.body)
				require.Equal(t, test.want, chat.bodies[0]["store"], "chat %s", test.name)

				failover := h.send(t, "/v1/responses", fmt.Sprintf(`{"model":"vllm-sr/auto","stream":%t,%s"input":"FAILGPT hi"}`, stream, test.field))
				require.Equal(t, http.StatusOK, failover.status, "failover %s: %s", test.name, failover.body)
				require.Equal(t, []string{"fail-model", "search-gpt"}, failover.called)
				for _, call := range failover.bodies {
					require.Equal(t, test.want, call["store"], "failover %s", test.name)
				}
			}
		})
	}
}

// A turn that names the previous response gets its conversation from the
// Router's own store whatever store it sends, and the backend gets that
// store as sent and no previous_response_id.
func TestAPreviousResponseChainsThroughTheRoutersOwnStore(t *testing.T) {
	for _, stream := range []bool{false, true} {
		for _, test := range storeCases {
			t.Run(fmt.Sprintf("stream=%t/%s", stream, test.name), func(t *testing.T) {
				h := newServedModelHarness(t, withSearchModels, withResponseStore)
				first := h.send(t, "/v1/responses", fmt.Sprintf(`{"model":"vllm-sr/auto","stream":%t,"input":"SEARCHGPT Which kernel is current?"}`, stream))
				require.Equal(t, http.StatusOK, first.status, string(first.body))
				require.Nil(t, first.bodies[0]["store"])

				second := h.send(t, "/v1/responses", fmt.Sprintf(`{"model":"vllm-sr/auto","stream":%t,%s"previous_response_id":%q,"input":"SEARCHGPT And the one before it?"}`,
					stream, test.field, responseID(t, first.body)))
				require.Equal(t, http.StatusOK, second.status, string(second.body))
				require.Equal(t, test.want, second.bodies[0]["store"])
				require.Nil(t, second.bodies[0]["previous_response_id"])
				sent, err := json.Marshal(second.bodies[0]["input"])
				require.NoError(t, err)
				for _, part := range []string{"Which kernel is current?", "ok from search-gpt", "And the one before it?"} {
					require.Contains(t, string(sent), part)
				}
			})
		}
	}
}

// A replayed search never reaches a backend without its reasoning, whatever
// store the client sends: a model that takes its encrypted reasoning back
// gets both, and another gets the history without the search.
func TestASearchReplayHoldsWhateverTheStore(t *testing.T) {
	for _, stream := range []bool{false, true} {
		for _, test := range storeCases {
			t.Run(fmt.Sprintf("stream=%t/%s", stream, test.name), func(t *testing.T) {
				h := newServedModelHarness(t, withSearchModels, withReasoningModels, withResponseStore)
				turn := func(text string) string {
					return strings.Replace(codexSearchTurn(text, stream, searchTurnHistory), `"store":false,`, test.field, 1)
				}

				continued := h.send(t, "/v1/responses", turn("CONTINUITYGPT And the release before it?"))
				require.Equal(t, http.StatusOK, continued.status, string(continued.body))
				require.Equal(t, test.want, continued.bodies[0]["store"])
				require.Equal(t, []any{"reasoning.encrypted_content"}, continued.bodies[0]["include"])
				require.Equal(t, []string{"user", "reasoning", "web_search_call", "assistant", "user"}, responsesItemTypes(t, continued.bodies[0]))

				left := h.send(t, "/v1/responses", turn("REASONGPT And the release before it?"))
				require.Equal(t, http.StatusOK, left.status, string(left.body))
				require.Equal(t, test.want, left.bodies[0]["store"])
				require.Equal(t, []string{"user", "assistant", "user"}, responsesItemTypes(t, left.bodies[0]))
			})
		}
	}
}
