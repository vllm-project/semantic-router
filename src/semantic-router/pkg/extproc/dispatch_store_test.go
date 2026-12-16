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

// A Responses backend keeps no copy of a call: the Router keeps the
// conversation itself. A client that sets store: true itself gets it
// through, and so does a Chat client that asks for it.
func TestAResponsesBackendKeepsNoCopyOfTheCall(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			h := newServedModelHarness(t, withSearchModels, withResponseStore)
			for _, test := range []struct {
				name, path, body string
				want             bool
			}{
				{"responses store false", "/v1/responses", `{"model":"vllm-sr/auto","stream":%t,"store":false,"input":"SEARCHGPT hi"}`, false},
				{"responses store unset", "/v1/responses", `{"model":"vllm-sr/auto","stream":%t,"input":"SEARCHGPT hi"}`, false},
				{"responses store true", "/v1/responses", `{"model":"vllm-sr/auto","stream":%t,"store":true,"input":"SEARCHGPT hi"}`, true},
				{"chat", "/v1/chat/completions", `{"model":"vllm-sr/auto","stream":%t,"messages":[{"role":"user","content":"SEARCHGPT hi"}]}`, false},
				{"chat store true", "/v1/chat/completions", `{"model":"vllm-sr/auto","stream":%t,"store":true,"messages":[{"role":"user","content":"SEARCHGPT hi"}]}`, true},
			} {
				answer := h.send(t, test.path, fmt.Sprintf(test.body, stream))
				require.Equal(t, http.StatusOK, answer.status, "%s: %s", test.name, answer.body)
				require.Equal(t, []string{"search-gpt"}, answer.called, test.name)
				require.Equal(t, test.want, answer.bodies[0]["store"], test.name)
			}

			failover := h.send(t, "/v1/responses", fmt.Sprintf(`{"model":"vllm-sr/auto","stream":%t,"input":"FAILGPT hi"}`, stream))
			require.Equal(t, http.StatusOK, failover.status, string(failover.body))
			require.Equal(t, []string{"fail-model", "search-gpt"}, failover.called)
			for _, call := range failover.bodies {
				require.Equal(t, false, call["store"], "a fallback candidate keeps no copy either")
			}
		})
	}
}

// A turn that names the previous response gets its conversation from the
// Router's own store, so the backend, which keeps no copy, still gets the
// whole conversation.
func TestAPreviousResponseChainsThroughTheRoutersOwnStore(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			h := newServedModelHarness(t, withSearchModels, withResponseStore)
			first := h.send(t, "/v1/responses", fmt.Sprintf(`{"model":"vllm-sr/auto","stream":%t,"input":"SEARCHGPT Which kernel is current?"}`, stream))
			require.Equal(t, http.StatusOK, first.status, string(first.body))
			require.Equal(t, false, first.bodies[0]["store"])

			second := h.send(t, "/v1/responses", fmt.Sprintf(`{"model":"vllm-sr/auto","stream":%t,"previous_response_id":%q,"input":"SEARCHGPT And the one before it?"}`,
				stream, responseID(t, first.body)))
			require.Equal(t, http.StatusOK, second.status, string(second.body))
			require.Equal(t, false, second.bodies[0]["store"])
			require.Nil(t, second.bodies[0]["previous_response_id"])
			sent, err := json.Marshal(second.bodies[0]["input"])
			require.NoError(t, err)
			for _, part := range []string{"Which kernel is current?", "ok from search-gpt", "And the one before it?"} {
				require.Contains(t, string(sent), part)
			}
		})
	}
}

// A model that takes its encrypted reasoning back gets it, and the search it
// produced, with store: false: the call carries all the reasoning it needs.
func TestEncryptedReasoningContinuesWithoutAProviderCopy(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			h := newServedModelHarness(t, withSearchModels, withReasoningModels, withResponseStore)
			answer := h.send(t, "/v1/responses", codexSearchTurn("CONTINUITYGPT And the release before it?", stream, searchTurnHistory))
			require.Equal(t, http.StatusOK, answer.status, string(answer.body))
			require.Equal(t, false, answer.bodies[0]["store"])
			require.Equal(t, []any{"reasoning.encrypted_content"}, answer.bodies[0]["include"])
			require.Equal(t, []string{"user", "reasoning", "web_search_call", "assistant", "user"}, responsesItemTypes(t, answer.bodies[0]))
		})
	}
}
