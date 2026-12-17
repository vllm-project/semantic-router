package extproc

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

const namespacedResponsesRequest = `{"model":"vllm-sr/auto","store":false,"input":[
 {"type":"message","role":"user","content":[{"type":"input_text","text":"Echo hi."}]},
 {"type":"function_call","id":"fc_1","status":"completed","call_id":"call_1","namespace":"mcp__echo","name":"echo","arguments":"{\"text\":\"hi\"}"},
 {"type":"function_call_output","id":"fco_1","call_id":"call_1","output":"echo: hi"}],
 "tools":[{"type":"namespace","name":"mcp__echo","description":"d","tools":[{"type":"function","name":"echo","description":"Echo.","strict":false,"parameters":{"type":"object"}}]}]}`

func decodeNamespacedResponses(t *testing.T) (llmprotocol.Request, llmprotocol.Envelope) {
	t.Helper()
	request, envelope, _, err := protocolcodec.NewBuiltinEngine().DecodeRequestForMutation(llmprotocol.OpenAIResponsesV1, []byte(namespacedResponsesRequest))
	require.NoError(t, err)
	return request, envelope
}

func TestCloneSemanticRequestForReplayKeepsToolNameOrigins(t *testing.T) {
	request, _ := decodeNamespacedResponses(t)
	cloned, err := cloneSemanticRequestForReplay(&request)
	require.NoError(t, err)

	namespace, name := cloned.ToolNameOrigins.Origin("mcp__echo__echo")
	require.Equal(t, []string{"mcp__echo", "echo"}, []string{namespace, name})
}

func TestClonedNamespacedRequestEncodesLikeThePrimary(t *testing.T) {
	request, envelope := decodeNamespacedResponses(t)
	cloned, err := cloneSemanticRequestForReplay(&request)
	require.NoError(t, err)

	encode := func(r *llmprotocol.Request) []map[string]any {
		r.KeepToolNamespaces = true
		r.Generation++
		encoded, err := protocolcodec.NewBuiltinEngine().EncodeRequest(llmprotocol.OpenAIResponsesV1, *r, envelope)
		require.NoError(t, err)
		var body struct {
			Input []map[string]any `json:"input"`
		}
		require.NoError(t, json.Unmarshal(encoded.Body, &body))
		return body.Input
	}
	primary, fromClone := encode(&request), encode(cloned)
	require.Equal(t, "mcp__echo", primary[1]["namespace"])
	require.Equal(t, primary[1]["namespace"], fromClone[1]["namespace"])
	require.Equal(t, primary[1]["name"], fromClone[1]["name"])
}

func TestCloneSemanticRequestForReplayDetachesToolNameOrigins(t *testing.T) {
	request, _ := decodeNamespacedResponses(t)
	cloned, err := cloneSemanticRequestForReplay(&request)
	require.NoError(t, err)

	require.NoError(t, llmprotocol.ClaimToolName(cloned, "extra", "ns", "extra"))
	namespace, _ := request.ToolNameOrigins.Origin("extra")
	require.Empty(t, namespace)
}
