package protocolcodec

import (
	"context"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

const (
	labelledReply = `{"id":"resp_1","object":"response","created_at":1,"status":"completed","model":"gpt","output":[
		{"type":"message","id":"msg_1","role":"assistant","status":"completed","phase":"commentary","content":[{"type":"output_text","text":"I'll look.","annotations":[]}]},
		{"type":"function_call","id":"fc_1","call_id":"call_1","name":"read","namespace":"files","arguments":"{}","status":"completed"}
	],"usage":{"input_tokens":1,"output_tokens":2,"total_tokens":3}}`
	stoppedReply = `{"id":"msg_1","type":"message","role":"assistant","model":"claude","content":[{"type":"text","text":"One, two"}],
		"stop_reason":"stop_sequence","stop_sequence":"three","usage":{"input_tokens":1,"output_tokens":2}}`
)

// A reply leaves the Router translated, or encoded from one the Router holds,
// such as a cached one, in one piece or as a stream. Each way leaves out what
// the client's format has no place for, says so, and leaves the reply the
// Router holds as it is.
func TestEveryWayOutLeavesOutTheSame(t *testing.T) {
	for _, test := range []struct {
		name, body     string
		source, target llmprotocol.WireFormat
		dropped        []string
	}{
		{"labels and namespaces for a Chat client", labelledReply, llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIChatV1, []string{"output.phase", "output.namespace"}},
		{"labels and namespaces for a Messages client", labelledReply, llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1, []string{"output.phase", "output.namespace"}},
		{"a stop sequence for a Chat client", stoppedReply, llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIChatV1, []string{"matched_stop_sequence"}},
		{"a stop sequence for a Responses client", stoppedReply, llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIResponsesV1, []string{"matched_stop_sequence"}},
	} {
		t.Run(test.name, func(t *testing.T) {
			engine := NewBuiltinEngine()
			translated, err := engine.TranslateResponse(test.source, test.target, []byte(test.body), nil)
			require.NoError(t, err)
			requireDroppedFields(t, translated.Diagnostics, test.dropped)

			held, envelope, _, err := engine.DecodeResponse(test.source, []byte(test.body))
			require.NoError(t, err)
			again, _, _, err := engine.DecodeResponse(test.source, []byte(test.body))
			require.NoError(t, err)

			envelope.ResponseReencodeRequired = true
			encoded, err := engine.EncodeResponse(test.target, held, envelope)
			require.NoError(t, err)
			requireDroppedFields(t, encoded.Diagnostics, test.dropped)
			require.Equal(t, again, held, "encoding a reply changed the one the Router holds")

			_, diagnostics, err := engine.EncodeResponseStream(test.target, held, llmprotocol.StreamContext{
				Context: context.Background(), Source: test.source, Target: test.target, PublicModel: held.Model, ResponseID: held.ID,
			})
			require.NoError(t, err)
			requireDroppedFields(t, diagnostics, test.dropped)
			require.Equal(t, again, held, "streaming a reply changed the one the Router holds")
		})
	}
}

func requireDroppedFields(t *testing.T, diagnostics llmprotocol.Diagnostics, fields []string) {
	t.Helper()
	for _, field := range fields {
		requireDroppedField(t, diagnostics, field)
	}
}
