package extproc

import (
	"encoding/json"
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// reasoningToolCallReply is a reasoning model's answer to a Codex request
// that asks for encrypted reasoning with store false: its reasoning item with
// the ciphertext and no summary, a commentary message and a tool call.
const reasoningToolCallReply = `{"id":"resp_upstream","object":"response","created_at":0,"model":"worker","status":"completed","output":[` +
	`{"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"cipher_1"},` +
	`{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Running the tests.","annotations":[]}]},` +
	`{"type":"function_call","id":"fc_1","call_id":"call_1","name":"shell","arguments":"{\"command\":[\"make\",\"test\"]}","status":"completed"}` +
	`],"error":null,"incomplete_details":null}`

type dispatchedResponsesItem struct {
	Type             string `json:"type"`
	ID               string `json:"id"`
	Role             string `json:"role"`
	CallID           string `json:"call_id"`
	EncryptedContent string `json:"encrypted_content"`
}

// TestCodexReasoningToolLoopWireContract follows a Codex tool loop on a
// reasoning model served at the Responses API. Codex sends the reply's items
// back with their ids, next to the tool's output, as every turn's input. A
// backend that receives the reasoning item gets every id. A gateway the Router
// sends no encrypted reasoning gets the items without their ids, since it
// would refuse each one for the missing reasoning item.
func TestCodexReasoningToolLoopWireContract(t *testing.T) {
	for _, tc := range []struct {
		name    string
		profile config.ProviderProfile
		hosted  bool
	}{
		{"openai", config.ProviderProfile{Type: "openai", BaseURL: "https://api.openai.com/v1"}, true},
		{"gateway", config.ProviderProfile{Type: "openai-compatible", BaseURL: "https://gateway.example.org/v1"}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			router := routingTestRouter("worker")
			params := router.Config.ModelConfig["worker"]
			params.APIFormat = config.APIFormatResponses
			router.Config.ModelConfig["worker"] = params
			router.Config.ProviderProfiles["provider"] = tc.profile

			var turns []map[string]any
			readCodexCapture(t, "../protocolcodec/testdata/clients/codex-cli-0.156.1-tool-loop.json", &turns)
			first := turns[0]
			first["model"], first["reasoning"] = "worker", map[string]any{"summary": "auto"}
			firstItems := dispatchCodexResponsesTurn(t, router, first)

			reply := codexReceivesResponsesReply(t, reasoningToolCallReply)
			require.Len(t, reply, 3)
			require.Equal(t, []any{"rs_1", "cipher_1", "msg_1", "fc_1"}, []any{reply[0]["id"], reply[0]["encrypted_content"], reply[1]["id"], reply[2]["id"]})
			text := reply[1]["content"].([]any)[0].(map[string]any)["text"]
			second := map[string]any{}
			for key, value := range first {
				second[key] = value
			}
			second["input"] = append(append([]any(nil), first["input"].([]any)...),
				map[string]any{"type": "reasoning", "id": reply[0]["id"], "summary": []any{}, "content": nil, "encrypted_content": reply[0]["encrypted_content"]},
				map[string]any{"type": "message", "id": reply[1]["id"], "role": "assistant", "status": "completed", "content": []any{
					map[string]any{"type": "output_text", "annotations": []any{}, "text": text},
				}},
				map[string]any{"type": "function_call", "id": reply[2]["id"], "status": "completed", "call_id": reply[2]["call_id"], "name": reply[2]["name"], "arguments": reply[2]["arguments"]},
				map[string]any{"type": "function_call_output", "id": "fco_1", "call_id": "call_1", "output": "ok"},
			)
			items := dispatchCodexResponsesTurn(t, router, second)
			require.NoError(t, refuseUnlinkedResponsesItems(items, reasoningToolCallReply))

			want := []dispatchedResponsesItem{
				{Type: "reasoning", ID: "rs_1", EncryptedContent: "cipher_1"},
				{Type: "message", ID: "msg_1", Role: "assistant"},
				{Type: "function_call", ID: "fc_1", CallID: "call_1"},
				{Type: "function_call_output", ID: "fco_1", CallID: "call_1"},
			}
			if !tc.hosted {
				want = []dispatchedResponsesItem{
					{Type: "message", Role: "assistant"},
					{Type: "function_call", CallID: "call_1"},
					{Type: "function_call_output", CallID: "call_1"},
				}
			}
			require.Equal(t, want, items[len(items)-len(want):])
			kept := 0
			for _, item := range firstItems {
				if item.ID != "" {
					kept++
				}
			}
			require.Equal(t, tc.hosted, kept > 0, "first turn %+v", firstItems)
		})
	}
}

func dispatchCodexResponsesTurn(t *testing.T, router *OpenAIRouter, turn map[string]any) []dispatchedResponsesItem {
	t.Helper()
	raw, err := json.Marshal(turn)
	require.NoError(t, err)
	request, envelope, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.OpenAIResponsesV1, raw)
	require.NoError(t, err)
	ctx := routingTestContext(llmprotocol.OpenAIResponsesV1, &request)
	ctx.ProtocolEnvelope = envelope
	_, err = router.prepareProviderDispatch(&request, "worker", "", false, ctx)
	require.NoError(t, err)
	body, err := router.encodeDispatchRequest(ctx)
	require.NoError(t, err)
	var dispatched struct {
		Input []dispatchedResponsesItem `json:"input"`
	}
	require.NoError(t, json.Unmarshal(body, &dispatched), "%s", body)
	return dispatched.Input
}

func codexReceivesResponsesReply(t *testing.T, reply string) []map[string]any {
	t.Helper()
	ctx := &RequestContext{
		SourceFormat: llmprotocol.OpenAIResponsesV1, TargetFormat: llmprotocol.OpenAIResponsesV1,
		RequestModel: "worker", TraceContext: t.Context(),
		ResponseObjectState: &ResponseObjectState{GeneratedResponseID: "resp_public"},
	}
	result := (&OpenAIRouter{}).handleNonStreamingResponseBody([]byte(reply), ctx, 0, false)
	var client struct {
		Output []map[string]any `json:"output"`
	}
	require.NoError(t, json.Unmarshal(result.GetResponseBody().GetResponse().GetBodyMutation().GetBody(), &client))
	return client.Output
}

// refuseUnlinkedResponsesItems makes the check an OpenAI Responses backend
// makes on a store false request: an item of its reply that followed a
// reasoning item must come after that reasoning item and its ciphertext.
func refuseUnlinkedResponsesItems(input []dispatchedResponsesItem, reply string) error {
	var wire struct {
		Output []dispatchedResponsesItem `json:"output"`
	}
	if err := json.Unmarshal([]byte(reply), &wire); err != nil {
		return err
	}
	required := map[string]string{}
	reasoning := ""
	for _, item := range wire.Output {
		if item.Type == "reasoning" {
			reasoning = item.ID
		} else if reasoning != "" {
			required[item.ID] = reasoning
		}
	}
	present := map[string]bool{}
	for _, item := range input {
		if item.Type == "reasoning" && item.EncryptedContent != "" {
			present[item.ID] = true
		}
		if reasoning, linked := required[item.ID]; linked && !present[reasoning] {
			return fmt.Errorf("item %q of type %q was provided without its required reasoning item %q", item.ID, item.Type, reasoning)
		}
	}
	return nil
}
