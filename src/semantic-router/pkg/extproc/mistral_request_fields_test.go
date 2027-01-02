//go:build !windows

package extproc

import (
	"encoding/json"
	"maps"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

// mistralMembers are the members that Mistral's API defines for a Chat request.
// It answers a request with any other with a 422, "Extra inputs are not
// permitted": https://docs.mistral.ai/api/endpoint/chat. It takes stream_options
// all the same.
var mistralMembers = strings.Fields(`model messages temperature top_p max_tokens min_tokens stream stream_options stop random_seed metadata
	response_format tools tool_choice presence_penalty frequency_penalty repetition_penalty top_k logprobs top_logprobs prompt_logprobs
	top_prompt_logprobs n prediction parallel_tool_calls reasoning_effort prompt_mode guardrails prompt_cache_key service_tier watermarking
	safe_prompt`)

// Whatever a client sets, Mistral gets no member that its API doesn't define.
// The fixture has a case for every member of the Router's Chat request
// (TestGoldenOfficialRequestFieldCasesAreClosed), so one that is new there has
// to be settled for Mistral here.
func TestMistralGetsOnlyWhatItsAPIDefines(t *testing.T) {
	fixture, err := os.ReadFile(filepath.Join("..", "protocolcodec", "testdata", "golden", "capability", "013-chat-official-request-fields-in.json"))
	require.NoError(t, err)
	var input struct {
		Base  map[string]json.RawMessage
		Cases []struct {
			Name  string
			Patch map[string]json.RawMessage
		}
	}
	require.NoError(t, json.Unmarshal(fixture, &input))
	left := map[string]string{}
	for _, member := range input.Cases {
		body := maps.Clone(input.Base)
		maps.Copy(body, member.Patch)
		body["model"] = json.RawMessage(`"chat-model"`)
		others, _ := sendToChatProvider(t, "vllm", body)
		sent, warnings := sendToChatProvider(t, "mistral", body)
		for name := range sent {
			require.Contains(t, mistralMembers, name, "%s goes out", member.Name)
		}
		for name := range member.Patch {
			if _, kept := sent[name]; !kept && others[name] != nil {
				left[name] = warnings
			}
		}
	}
	// What Mistral knows by another name is no loss. Any other is said.
	for _, name := range []string{"max_completion_tokens", "seed"} {
		require.Contains(t, left, name)
		require.Empty(t, left[name], name)
		delete(left, name)
	}
	for name, warnings := range left {
		require.Contains(t, warnings, "action=dropped", "%s goes without a word", name)
	}
	require.Equal(t, []string{"cache_salt", "chat_template_kwargs", "logit_bias", "min_p", "prompt_cache_retention", "store", "user", "verbosity"},
		slices.Sorted(maps.Keys(left)))
}

// sendToChatProvider sends a Chat request to a provider's model and returns
// what the provider gets, nothing if the Router refuses the request itself, and
// the reply's x-vsr-warnings.
func sendToChatProvider(t *testing.T, provider string, request map[string]json.RawMessage) (map[string]any, string) {
	t.Helper()
	encoded, err := json.Marshal(request)
	require.NoError(t, err)
	router := systemMessagesRouterFor(t, false, false, provider, "")
	response, ctx := sendThroughPlugins(t, router, "/v1/chat/completions", string(encoded))
	if refused := response.GetImmediateResponse(); refused != nil {
		require.Equal(t, http.StatusBadRequest, int(refused.GetStatus().GetCode()))
		return nil, ""
	}
	contentType := "application/json"
	if ctx.ExpectStreamingResponse {
		contentType = "text/event-stream"
	}
	headers, err := router.handleResponseHeaders(samplingResponseHeaders(contentType), ctx)
	require.NoError(t, err)
	return forwardedJSON(t, response), protocolDiagnosticsHeader(headers.GetResponseHeaders().GetResponse().GetHeaderMutation())
}

// The output limit and the seed go to Mistral under its own names.
func TestMistralGetsTheLimitAndTheSeedByItsNames(t *testing.T) {
	sent, _ := sendToChatProvider(t, "mistral", map[string]json.RawMessage{
		"model": json.RawMessage(`"chat-model"`), "messages": json.RawMessage(`[{"role":"user","content":"Hi."}]`),
		"max_completion_tokens": json.RawMessage("64"), "seed": json.RawMessage("7"),
	})
	require.EqualValues(t, 64, sent["max_tokens"])
	require.EqualValues(t, 7, sent["random_seed"])
	require.NotContains(t, sent, "max_completion_tokens")
	require.NotContains(t, sent, "seed")
}

// Mistral refuses the name of who speaks. Nobody reads it there, so the reply
// says that it is lost.
func TestMistralGetsNoNames(t *testing.T) {
	sent, warnings := sendToChatProvider(t, "mistral", map[string]json.RawMessage{
		"model": json.RawMessage(`"chat-model"`),
		"messages": json.RawMessage(`[{"role":"system","name":"rules","content":"Be brief."},{"role":"user","name":"ana","content":"Hi."},
			{"role":"assistant","name":"bot","content":"Hello."},{"role":"user","name":"ben","content":"And I?"}]`),
	})
	for _, message := range sent["messages"].([]any) {
		require.NotContains(t, message, "name")
	}
	require.Contains(t, warnings, `field="messages[].name"`)
	require.Equal(t, 1, strings.Count(warnings, "action=dropped"))
}

// Most agents say that they want nothing stored. That is no loss on a backend
// that has no word for it, so nobody is warned.
func TestStoreFalseGoesWithoutAWarning(t *testing.T) {
	sent, warnings := sendToChatProvider(t, "mistral", map[string]json.RawMessage{
		"model": json.RawMessage(`"chat-model"`), "messages": json.RawMessage(`[{"role":"user","content":"Hi."}]`), "store": json.RawMessage("false"),
	})
	require.NotContains(t, sent, "store")
	require.Empty(t, warnings)
}
