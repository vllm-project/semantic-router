package protocolcodec

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// phasedResponsesReply is an OpenAI reply that labels its messages: text
// between tool calls is commentary, the answer is final_answer.
const phasedResponsesReply = `{"id":"resp_1","object":"response","created_at":1,"status":"completed","model":"gpt","output":[
	{"type":"message","id":"msg_1","role":"assistant","status":"completed","phase":"commentary","content":[{"type":"output_text","text":"I'll check.","annotations":[]}]},
	{"type":"message","id":"msg_2","role":"assistant","status":"completed","phase":"final_answer","content":[{"type":"output_text","text":"Four.","annotations":[]}]}
],"usage":{"input_tokens":1,"output_tokens":2,"total_tokens":3}}`

const phasedResponsesStream = `event: response.created
data: {"type":"response.created","sequence_number":0,"response":{"id":"resp_1","object":"response","created_at":1,"model":"gpt","status":"in_progress","output":[]}}

event: response.output_item.added
data: {"type":"response.output_item.added","sequence_number":1,"output_index":0,"item":{"type":"message","id":"msg_1","role":"assistant","status":"in_progress","phase":"commentary","content":[]}}

event: response.content_part.added
data: {"type":"response.content_part.added","sequence_number":2,"output_index":0,"item_id":"msg_1","content_index":0,"part":{"type":"output_text","text":"","annotations":[]}}

event: response.output_text.delta
data: {"type":"response.output_text.delta","sequence_number":3,"output_index":0,"item_id":"msg_1","content_index":0,"delta":"I'll check."}

event: response.output_text.done
data: {"type":"response.output_text.done","sequence_number":4,"output_index":0,"item_id":"msg_1","content_index":0,"text":"I'll check."}

event: response.content_part.done
data: {"type":"response.content_part.done","sequence_number":5,"output_index":0,"item_id":"msg_1","content_index":0,"part":{"type":"output_text","text":"I'll check.","annotations":[]}}

event: response.output_item.done
data: {"type":"response.output_item.done","sequence_number":6,"output_index":0,"item":{"type":"message","id":"msg_1","role":"assistant","status":"completed","phase":"commentary","content":[{"type":"output_text","text":"I'll check.","annotations":[]}]}}

event: response.completed
data: {"type":"response.completed","sequence_number":7,"response":{"id":"resp_1","object":"response","created_at":1,"model":"gpt","status":"completed","output":[{"type":"message","id":"msg_1","role":"assistant","status":"completed","phase":"commentary","content":[{"type":"output_text","text":"I'll check.","annotations":[]}]}],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}}

`

// phasedResponsesHistory sends back the labels of an earlier reply, as Codex does.
const phasedResponsesHistory = `{"model":"gpt","input":[
	{"type":"message","role":"user","content":"2+2?"},
	{"type":"message","role":"assistant","phase":"commentary","content":"I'll check."},
	{"type":"message","role":"assistant","phase":"final_answer","content":"Four."},
	{"type":"message","role":"user","content":"Sure?"}
]}`

func outputPhases(t *testing.T, body []byte) []string {
	t.Helper()
	var response struct {
		Output []struct {
			Type  string `json:"type"`
			Phase string `json:"phase"`
		} `json:"output"`
	}
	require.NoError(t, json.Unmarshal(body, &response), string(body))
	phases := make([]string, 0, len(response.Output))
	for _, item := range response.Output {
		if item.Type == "message" {
			phases = append(phases, item.Phase)
		}
	}
	return phases
}

func inputPhases(t *testing.T, body []byte) []string {
	t.Helper()
	var request struct {
		Input []struct {
			Role  string `json:"role"`
			Phase string `json:"phase"`
		} `json:"input"`
	}
	require.NoError(t, json.Unmarshal(body, &request), string(body))
	phases := make([]string, 0, len(request.Input))
	for _, item := range request.Input {
		if item.Role == "assistant" {
			phases = append(phases, item.Phase)
		}
	}
	return phases
}

func requireDroppedField(t *testing.T, diagnostics llmprotocol.Diagnostics, field string) {
	t.Helper()
	for _, diagnostic := range diagnostics {
		if diagnostic.Field == field && diagnostic.Action == llmprotocol.DiagnosticDropped {
			return
		}
	}
	t.Fatalf("no dropped diagnostic for %s in %+v", field, diagnostics)
}

func requireNoDiagnosticField(t *testing.T, diagnostics llmprotocol.Diagnostics, field string) {
	t.Helper()
	for _, diagnostic := range diagnostics {
		require.NotEqual(t, field, diagnostic.Field, "unexpected diagnostic %+v", diagnostic)
	}
}

func TestResponsesReplyKeepsMessagePhaseBuffered(t *testing.T) {
	translated, err := NewBuiltinEngine().TranslateResponse(llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIResponsesV1, []byte(phasedResponsesReply), nil)
	require.NoError(t, err)
	require.Equal(t, []string{"commentary", "final_answer"}, outputPhases(t, translated.Body))
	requireNoDiagnosticField(t, translated.Diagnostics, "output.phase")
}

// A mutation forces the reply to be encoded again rather than replayed.
func TestResponsesReplyKeepsMessagePhaseWhenReencoded(t *testing.T) {
	engine := NewBuiltinEngine()
	decoded, envelope, _, err := engine.DecodeResponse(llmprotocol.OpenAIResponsesV1, []byte(phasedResponsesReply))
	require.NoError(t, err)
	decoded.Generation++
	encoded, err := engine.EncodeResponse(llmprotocol.OpenAIResponsesV1, decoded, envelope)
	require.NoError(t, err)
	require.Equal(t, []string{"commentary", "final_answer"}, outputPhases(t, encoded.Body))

	frames, _, err := engine.EncodeResponseStream(llmprotocol.OpenAIResponsesV1, decoded, llmprotocol.StreamContext{PublicModel: "gpt"})
	require.NoError(t, err)
	require.Contains(t, string(frames), `"phase":"commentary"`)
	require.Contains(t, string(frames), `"phase":"final_answer"`)
}

func TestResponsesReplyKeepsMessagePhaseStreamed(t *testing.T) {
	stream, err := NewBuiltinEngine().NewStream(llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIResponsesV1, llmprotocol.StreamContext{PublicModel: "gpt"})
	require.NoError(t, err)
	frames, _, diagnostics, err := stream.Push([]byte(phasedResponsesStream))
	require.NoError(t, err)
	final, _, finalDiagnostics, err := stream.Finalize(nil)
	require.NoError(t, err)
	requireNoDiagnosticField(t, append(diagnostics, finalDiagnostics...), "output.phase")

	var added, done, completed int
	for _, frame := range append(frames, final...) {
		data := frame[strings.Index(string(frame), "data: ")+len("data: "):]
		var event struct {
			Type string `json:"type"`
			Item struct {
				Type  string `json:"type"`
				Phase string `json:"phase"`
			} `json:"item"`
			Response json.RawMessage `json:"response"`
		}
		require.NoError(t, json.Unmarshal(data, &event), string(frame))
		switch event.Type {
		case "response.output_item.added":
			require.Equal(t, "commentary", event.Item.Phase, string(frame))
			added++
		case "response.output_item.done":
			require.Equal(t, "commentary", event.Item.Phase, string(frame))
			done++
		case "response.completed":
			require.Equal(t, []string{"commentary"}, outputPhases(t, event.Response))
			completed++
		}
	}
	require.Equal(t, []int{1, 1, 1}, []int{added, done, completed})
}

// Nobody is told: the Router sets the label again when the history comes back.
func TestResponsesReplyPhaseIsDroppedForOtherClients(t *testing.T) {
	for _, target := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1} {
		t.Run(string(target), func(t *testing.T) {
			translated, err := NewBuiltinEngine().TranslateResponse(llmprotocol.OpenAIResponsesV1, target, []byte(phasedResponsesReply), nil)
			require.NoError(t, err)
			require.NotContains(t, string(translated.Body), "phase")
			requireNoDiagnosticField(t, translated.Diagnostics, "output.phase")
		})
	}
}

// A label the Router doesn't know can't be set again, so its loss is reported.
func TestAnUnknownPhaseOfAReplyIsReported(t *testing.T) {
	unknown := strings.NewReplacer(`"phase":"commentary"`, `"phase":"musing"`)
	for _, target := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1} {
		t.Run(string(target), func(t *testing.T) {
			translated, err := NewBuiltinEngine().TranslateResponse(llmprotocol.OpenAIResponsesV1, target, []byte(unknown.Replace(phasedResponsesReply)), nil)
			require.NoError(t, err)
			requireDroppedField(t, translated.Diagnostics, "output.phase")
			_, diagnostics, err := pushPhasedStream(t, target, unknown.Replace(phasedResponsesStream))
			require.NoError(t, err)
			requireDroppedField(t, diagnostics, "output.phase")
		})
	}
}

func TestResponsesHistoryPhaseReachesAResponsesBackend(t *testing.T) {
	engine := NewBuiltinEngine()
	translated, err := engine.TranslateRequest(llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIResponsesV1, []byte(phasedResponsesHistory), nil)
	require.NoError(t, err)
	require.Equal(t, []string{"commentary", "final_answer"}, inputPhases(t, translated.Body))

	// A mutation makes the codec encode the request instead of replaying it.
	reencoded, err := engine.TranslateRequest(llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIResponsesV1, []byte(phasedResponsesHistory),
		func(request *llmprotocol.Request) error {
			request.Generation++
			return nil
		})
	require.NoError(t, err)
	require.Equal(t, []string{"commentary", "final_answer"}, inputPhases(t, reencoded.Body))
	requireNoDiagnosticField(t, reencoded.Diagnostics, "input.phase")
}

// Only a GPT reads the label. Another model lacks nothing without it, and the client
// brings it back to the GPT.
func TestResponsesHistoryPhaseIsLeftOutForOtherBackends(t *testing.T) {
	for _, target := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1} {
		t.Run(string(target), func(t *testing.T) {
			translated, err := NewBuiltinEngine().TranslateRequest(llmprotocol.OpenAIResponsesV1, target, []byte(phasedResponsesHistory), nil)
			require.NoError(t, err)
			require.NotContains(t, string(translated.Body), "phase")
			require.Contains(t, string(translated.Body), "Four.")
			requireNoDiagnosticField(t, translated.Diagnostics, "input.phase")
		})
	}
}

func TestResponsesPhaseRejectsInvalidUse(t *testing.T) {
	cases := map[string]struct {
		item string
		code string
	}{
		"unknown value": {`{"type":"message","role":"assistant","phase":"thinking","content":"Four."}`, "invalid_input_phase"},
		"not a string":  {`{"type":"message","role":"assistant","phase":1,"content":"Four."}`, "invalid_input_phase"},
		"user message":  {`{"type":"message","role":"user","phase":"commentary","content":"Sure?"}`, "unsupported_input_phase"},
	}
	for name, test := range cases {
		t.Run(name, func(t *testing.T) {
			_, _, _, err := NewBuiltinEngine().DecodeRequest(llmprotocol.OpenAIResponsesV1, []byte(`{"model":"gpt","input":[`+test.item+`]}`))
			var protocolError *llmprotocol.ProtocolError
			require.ErrorAs(t, err, &protocolError)
			require.Equal(t, test.code, protocolError.Code)
		})
	}
}

// A null phase is how an SDK writes an unset label.
func TestResponsesNullPhaseIsUnset(t *testing.T) {
	request, _, _, err := NewBuiltinEngine().DecodeRequest(llmprotocol.OpenAIResponsesV1,
		[]byte(`{"model":"gpt","input":[{"type":"message","role":"assistant","phase":null,"content":"Four."}]}`))
	require.NoError(t, err)
	require.Len(t, request.Messages, 1)
	require.Empty(t, request.Messages[0].Phase)
}

// phasedResponsesStreamWith is phasedResponsesStream with the added event's
// label replaced, removed when added is empty.
func phasedResponsesStreamWith(added string) string {
	label := `"phase":"commentary",`
	stream := strings.Replace(phasedResponsesStream, `"status":"in_progress",`+label, `"status":"in_progress",`+added, 1)
	return stream
}

func pushPhasedStream(t *testing.T, target llmprotocol.WireFormat, wire string) ([][]byte, llmprotocol.Diagnostics, error) {
	t.Helper()
	stream, err := NewBuiltinEngine().NewStream(llmprotocol.OpenAIResponsesV1, target, llmprotocol.StreamContext{PublicModel: "gpt"})
	require.NoError(t, err)
	frames, _, diagnostics, err := stream.Push([]byte(wire))
	if err != nil {
		return nil, diagnostics, err
	}
	final, _, finalDiagnostics, err := stream.Finalize(nil)
	return append(frames, final...), append(diagnostics, finalDiagnostics...), err
}

// A backend may label a message only when it completes, or change the label
// there. The client gets the completed label, and a stream for a client format
// without labels is still served.
func TestResponsesStreamKeepsTheCompletedPhase(t *testing.T) {
	for name, added := range map[string]string{
		"sent only on done": "",
		"changed on done":   `"phase":"final_answer",`,
	} {
		t.Run(name, func(t *testing.T) {
			wire := phasedResponsesStreamWith(added)
			start, _, _ := strings.Cut(wire, "response.content_part.added")
			require.NotContains(t, start, `"phase":"commentary"`)

			frames, diagnostics, err := pushPhasedStream(t, llmprotocol.OpenAIResponsesV1, wire)
			require.NoError(t, err)
			requireNoDiagnosticField(t, diagnostics, "output.phase")
			var done, completed []string
			for _, frame := range frames {
				data := frame[strings.Index(string(frame), "data: ")+len("data: "):]
				var event struct {
					Type string `json:"type"`
					Item struct {
						Phase string `json:"phase"`
					} `json:"item"`
					Response json.RawMessage `json:"response"`
				}
				require.NoError(t, json.Unmarshal(data, &event), string(frame))
				switch event.Type {
				case "response.output_item.done":
					done = append(done, event.Item.Phase)
				case "response.completed":
					completed = outputPhases(t, event.Response)
				}
			}
			require.Equal(t, []string{"commentary"}, done)
			require.Equal(t, []string{"commentary"}, completed)

			for _, target := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1} {
				t.Run(string(target), func(t *testing.T) {
					frames, diagnostics, err := pushPhasedStream(t, target, wire)
					require.NoError(t, err)
					require.NotContains(t, string(joinFrames(frames)), "phase")
					requireNoDiagnosticField(t, diagnostics, "output.phase")
				})
			}
		})
	}
}

// The response a stream accumulates, as the Router stores it, keeps the label
// the message completed with.
func TestResponsesAccumulatedStreamKeepsTheCompletedPhase(t *testing.T) {
	for _, added := range []string{"", `"phase":"final_answer",`} {
		response, _, err := NewBuiltinEngine().DecodeResponseStream(llmprotocol.OpenAIResponsesV1, []byte(phasedResponsesStreamWith(added)), llmprotocol.StreamContext{PublicModel: "gpt"})
		require.NoError(t, err)
		require.Len(t, response.Output, 1)
		require.Equal(t, llmprotocol.PhaseCommentary, response.Output[0].Phase, "added label %q", added)
	}
}
