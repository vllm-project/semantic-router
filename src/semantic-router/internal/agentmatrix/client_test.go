package agentmatrix

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

// Each reader takes a provider's own stream and names what an SDK would fail
// on once the stream is changed.
func TestReadersNameWhatAnSDKFailsOn(t *testing.T) {
	type change struct{ name, from, to, says string }
	for name, api := range map[string]struct {
		talk    *talk
		read    func([]byte, bool) *Reply
		changes []change
	}{
		"Messages": {startClaudeTalk(t), ReadMessages, []change{
			{"no end", "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n", "", "ends without message_stop"},
			{"a cut event", "data: {\"type\":\"message_stop\"}\n\n", "data: {\"type\":\"mess", "breaks off inside an event"},
			{"a delta for a closed block", `"index":1,"type":"content_block_delta"`, `"index":0,"type":"content_block_delta"`, "a delta for block 0, which is not open"},
			{"a delta of another kind", `"type":"signature_delta"`, `"type":"text_delta"`, "a text_delta in a block of type thinking"},
			{"a signature at the start", `"signature":"","thinking":"","type":"thinking"`, `"signature":"s","thinking":"","type":"thinking"`, "doesn't start empty"},
			{"broken arguments", `"partial_json":"{\"cmd\"`, `"partial_json":"\"cmd\"`, "are no JSON object"},
			{"another stop reason", `"stop_reason":"tool_use"`, `"stop_reason":"end_turn"`, `stop_reason "end_turn" with 2 tool calls`},
			{"no usage", `"cache_read_input_tokens"`, `"cache_read"`, "usage has no cache_read_input_tokens"},
			{"an event with another name", "event: content_block_stop", "event: content_block_end", `event "content_block_end" holds data of type "content_block_stop"`},
		}},
		"Responses": {startResponsesTalk(t), ReadResponses, []change{
			{"no end", "event: response.completed", "event: response.done", `event "response.done" holds data of type "response.completed"`},
			{"a missing item", "event: response.output_item.added", "event: response.output_item.new", `event "response.output_item.new"`},
			{"a number out of turn", `"sequence_number":3,`, `"sequence_number":1,`, "has the sequence number 1 after 2"},
			{"another text at the end", `"text":"Reply 1.","type":"response.output_text.done"`, `"text":"Reply.","type":"response.output_text.done"`, `says "Reply." after "Reply 1."`},
			{"no usage", `"cached_tokens"`, `"cached"`, "usage has no cached_tokens"},
		}},
		"Chat": {startTalk(t, OpenModel(), chatOpening, ReadChat, keepChat), ReadChat, []change{
			{"no end", "data: [DONE]\n\n", "", "ends without a finish reason and [DONE]"},
			{"no finish reason", `"finish_reason":"tool_calls"`, `"finish_reason":null`, "ends without a finish reason and [DONE]"},
			{"a call that skips one", `"index":1,"type":"function"`, `"index":2,"type":"function"`, "a tool call delta for call 2 of 1"},
			{"a call without a name", `"name":"run"`, `"name":""`, "missing id or name"},
			{"no usage", `"total_tokens"`, `"total"`, "usage has no total_tokens"},
		}},
	} {
		t.Run(name, func(t *testing.T) {
			api.talk.good["stream"] = true
			api.talk.good["stream_options"] = map[string]any{"include_usage": true}
			if name != "Chat" {
				delete(api.talk.good, "stream_options")
			}
			require.Empty(t, api.talk.send(t, api.talk.good, thinks(1)).Refusals)
			stream := string(api.talk.reply)
			reply := api.read([]byte(stream), true)
			require.Empty(t, reply.Faults)
			require.Equal(t, "Reply 1.", reply.Text)
			require.Len(t, reply.Calls, 2)
			require.JSONEq(t, thinks(1).Calls[1].Arguments, reply.Calls[1].Arguments)
			for _, change := range api.changes {
				t.Run(change.name, func(t *testing.T) {
					require.Contains(t, stream, change.from)
					faults := api.read([]byte(strings.ReplaceAll(stream, change.from, change.to)), true).Faults
					require.Contains(t, strings.Join(faults, "\n"), change.says)
				})
			}
		})
	}
}
