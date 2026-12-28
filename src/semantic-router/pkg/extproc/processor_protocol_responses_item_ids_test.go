package extproc

import (
	"context"
	"encoding/json"
	"net/http"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing/parity"
)

// A Responses client continues a conversation with previous_response_id, or by
// sending the reply's items back in its input. Both histories hold item ids,
// which a Chat backend's messages have no field for.
func TestResponsesFollowUpSendsAChatBackendNoItemIDs(t *testing.T) {
	cfg, err := config.ParseYAMLBytes([]byte(noOpFieldsConfig))
	require.NoError(t, err)
	recorder := parity.NewRecorder(newParityRouter(t, cfg), routing.DefaultOptions)
	run := func(t *testing.T, body string) *parity.Record {
		t.Helper()
		record := recorder.Run(context.Background(), parity.Case{
			Name:    t.Name(),
			Request: parity.CaseRequest{Method: "POST", Path: "/v1/responses", Headers: [][]string{{"content-type", "application/json"}}, Body: body},
			Upstream: &parity.Upstream{
				Status: http.StatusOK, Headers: [][]string{{"content-type", "application/json"}},
				Body: string(extProcResponseFixture(llmprotocol.OpenAIChatV1)),
			},
		})
		require.Empty(t, record.Error)
		require.NotNil(t, record.Response)
		require.Equal(t, http.StatusOK, record.Response.Status, "%s", record.Response.Body)
		require.NotNil(t, record.Upstream)
		return record
	}

	var reply struct {
		ID     string            `json:"id"`
		Output []json.RawMessage `json:"output"`
	}
	first := run(t, `{"model":"chat-model","input":"My code word is kestrel."}`)
	require.NoError(t, json.Unmarshal(first.Response.Body, &reply))
	require.Len(t, reply.Output, 1)
	require.Contains(t, string(reply.Output[0]), `"id":"msg_`)

	for name, body := range map[string]string{
		"previous_response_id": `{"model":"chat-model","input":"What is my code word?","previous_response_id":"` + reply.ID + `"}`,
		"the reply's items": `{"model":"chat-model","input":[{"role":"user","content":"My code word is kestrel."},` +
			string(reply.Output[0]) + `,{"role":"user","content":"What is my code word?"}]}`,
	} {
		t.Run(name, func(t *testing.T) {
			next := run(t, body)
			var sent struct {
				Messages []map[string]json.RawMessage `json:"messages"`
			}
			require.NoError(t, json.Unmarshal(next.Upstream.Body, &sent))
			require.Len(t, sent.Messages, 3, "%s", next.Upstream.Body)
			require.Equal(t, `"hello"`, string(sent.Messages[1]["content"]), "the backend did not receive the first answer")
			for index, message := range sent.Messages {
				require.Empty(t, string(message["id"]), "messages[%d] carries an item id", index)
			}
		})
	}
}
