package extproc

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing/parity"
)

// An OpenAI Responses backend labels its messages with phase: commentary for
// text between tool calls, final_answer for the answer. Codex keeps the labels
// and sends them back with its history.
const phasedResponsesBackendReply = `{"id":"resp_1","object":"response","created_at":1,"status":"completed","model":"responses-model","output":[
	{"type":"message","id":"msg_1","role":"assistant","status":"completed","phase":"commentary","content":[{"type":"output_text","text":"I'll check.","annotations":[]}]},
	{"type":"message","id":"msg_2","role":"assistant","status":"completed","phase":"final_answer","content":[{"type":"output_text","text":"Four.","annotations":[]}]}
],"usage":{"input_tokens":1,"output_tokens":2,"total_tokens":3}}`

var phasedResponsesBackendStream = []string{
	"event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"created_at\":1,\"model\":\"responses-model\",\"status\":\"in_progress\",\"output\":[]}}\n\n",
	"event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"sequence_number\":1,\"output_index\":0,\"item\":{\"type\":\"message\",\"id\":\"msg_1\",\"role\":\"assistant\",\"status\":\"in_progress\",\"phase\":\"final_answer\",\"content\":[]}}\n\n",
	"event: response.content_part.added\ndata: {\"type\":\"response.content_part.added\",\"sequence_number\":2,\"output_index\":0,\"item_id\":\"msg_1\",\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}}\n\n",
	"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"sequence_number\":3,\"output_index\":0,\"item_id\":\"msg_1\",\"content_index\":0,\"delta\":\"Four.\"}\n\n",
	"event: response.output_text.done\ndata: {\"type\":\"response.output_text.done\",\"sequence_number\":4,\"output_index\":0,\"item_id\":\"msg_1\",\"content_index\":0,\"text\":\"Four.\"}\n\n",
	"event: response.content_part.done\ndata: {\"type\":\"response.content_part.done\",\"sequence_number\":5,\"output_index\":0,\"item_id\":\"msg_1\",\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"Four.\",\"annotations\":[]}}\n\n",
	"event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"sequence_number\":6,\"output_index\":0,\"item\":{\"type\":\"message\",\"id\":\"msg_1\",\"role\":\"assistant\",\"status\":\"completed\",\"phase\":\"final_answer\",\"content\":[{\"type\":\"output_text\",\"text\":\"Four.\",\"annotations\":[]}]}}\n\n",
	"event: response.completed\ndata: {\"type\":\"response.completed\",\"sequence_number\":7,\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"created_at\":1,\"model\":\"responses-model\",\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"id\":\"msg_1\",\"role\":\"assistant\",\"status\":\"completed\",\"phase\":\"final_answer\",\"content\":[{\"type\":\"output_text\",\"text\":\"Four.\",\"annotations\":[]}]}],\"usage\":{\"input_tokens\":1,\"output_tokens\":1,\"total_tokens\":2}}}\n\n",
}

const phasedResponsesClientHistory = `[
	{"type":"message","role":"user","content":"2+2?"},
	{"type":"message","role":"assistant","phase":"commentary","content":"I'll check."},
	{"type":"message","role":"assistant","phase":"final_answer","content":"Four."},
	{"type":"message","role":"user","content":"Sure?"}
]`

func runPhaseCase(t *testing.T, recorder *parity.Recorder, body string, upstream *parity.Upstream, stream bool) *parity.Record {
	t.Helper()
	requestHeaders := [][]string{{"content-type", "application/json"}}
	if stream {
		requestHeaders = append(requestHeaders, []string{"accept", "text/event-stream"})
	}
	record := recorder.Run(context.Background(), parity.Case{
		Name:     t.Name(),
		Request:  parity.CaseRequest{Method: "POST", Path: "/v1/responses", Headers: requestHeaders, Body: body},
		Upstream: upstream,
	})
	require.Empty(t, record.Error)
	require.NotNil(t, record.Response)
	require.Equal(t, http.StatusOK, record.Response.Status, "%s", record.Response.Body)
	require.NotNil(t, record.Upstream)
	return record
}

func newPhaseRecorder(t *testing.T) *parity.Recorder {
	t.Helper()
	cfg, err := config.ParseYAMLBytes([]byte(noOpFieldsConfig))
	require.NoError(t, err)
	return parity.NewRecorder(newParityRouter(t, cfg), routing.DefaultOptions)
}

func jsonUpstream(body string) *parity.Upstream {
	return &parity.Upstream{Status: http.StatusOK, Headers: [][]string{{"content-type", "application/json"}}, Body: body}
}

// itemPhases lists the phase of each assistant message item in items.
func itemPhases(t *testing.T, items json.RawMessage) []string {
	t.Helper()
	var decoded []struct {
		Type  string `json:"type"`
		Role  string `json:"role"`
		Phase string `json:"phase"`
	}
	require.NoError(t, json.Unmarshal(items, &decoded), "%s", items)
	phases := []string{}
	for _, item := range decoded {
		if (item.Type == "" || item.Type == "message") && item.Role == "assistant" {
			phases = append(phases, item.Phase)
		}
	}
	return phases
}

func TestResponsesPhaseRoundTripsThroughAResponsesBackend(t *testing.T) {
	recorder := newPhaseRecorder(t)

	first := runPhaseCase(t, recorder, `{"model":"responses-model","input":"2+2?"}`, jsonUpstream(phasedResponsesBackendReply), false)
	var reply struct {
		ID     string          `json:"id"`
		Output json.RawMessage `json:"output"`
	}
	require.NoError(t, json.Unmarshal(first.Response.Body, &reply))
	require.Equal(t, []string{"commentary", "final_answer"}, itemPhases(t, reply.Output), "the client lost the reply's labels")
	require.NotContains(t, first.Response.Header.Get(headers.VSRWarnings), `field="output.phase"`)

	for name, body := range map[string]string{
		"the client's history": `{"model":"responses-model","store":false,"input":` + phasedResponsesClientHistory + `}`,
		"previous_response_id": `{"model":"responses-model","input":"Sure?","previous_response_id":"` + reply.ID + `"}`,
	} {
		t.Run(name, func(t *testing.T) {
			next := runPhaseCase(t, recorder, body, jsonUpstream(phasedResponsesBackendReply), false)
			var sent struct {
				Input json.RawMessage `json:"input"`
			}
			require.NoError(t, json.Unmarshal(next.Upstream.Body, &sent))
			require.Equal(t, []string{"commentary", "final_answer"}, itemPhases(t, sent.Input), "the backend lost the history's labels: %s", next.Upstream.Body)
		})
	}
}

// The stored streamed reply keeps its label for a previous_response_id turn.
func TestResponsesPhaseReachesAStreamingClient(t *testing.T) {
	recorder := newPhaseRecorder(t)
	record := runPhaseCase(t, recorder, `{"model":"responses-model","stream":true,"input":"2+2?"}`,
		&parity.Upstream{Status: http.StatusOK, Headers: [][]string{{"content-type", "text/event-stream"}}, Chunks: phasedResponsesBackendStream}, true)
	var body strings.Builder
	for _, chunk := range record.Response.Chunks {
		body.Write(chunk)
	}
	phases := map[string][]string{}
	var responseID string
	for _, frame := range strings.Split(body.String(), "\n\n") {
		_, data, found := strings.Cut(frame, "data: ")
		if !found || data == "[DONE]" {
			continue
		}
		var event struct {
			Type     string          `json:"type"`
			Item     json.RawMessage `json:"item"`
			Response struct {
				ID     string          `json:"id"`
				Output json.RawMessage `json:"output"`
			} `json:"response"`
		}
		require.NoError(t, json.Unmarshal([]byte(data), &event), "%s", data)
		switch event.Type {
		case "response.output_item.added", "response.output_item.done":
			phases[event.Type] = append(phases[event.Type], itemPhases(t, json.RawMessage("["+string(event.Item)+"]"))...)
		case "response.completed":
			phases[event.Type] = itemPhases(t, event.Response.Output)
			responseID = event.Response.ID
		}
	}
	require.Equal(t, map[string][]string{
		"response.output_item.added": {"final_answer"},
		"response.output_item.done":  {"final_answer"},
		"response.completed":         {"final_answer"},
	}, phases, "%s", body.String())

	next := runPhaseCase(t, recorder, `{"model":"responses-model","input":"Sure?","previous_response_id":"`+responseID+`"}`,
		jsonUpstream(phasedResponsesBackendReply), false)
	var sent struct {
		Input json.RawMessage `json:"input"`
	}
	require.NoError(t, json.Unmarshal(next.Upstream.Body, &sent))
	require.Equal(t, []string{"final_answer"}, itemPhases(t, sent.Input), "the stored stream lost its label: %s", next.Upstream.Body)
}

// A Chat backend has no field for the label, and its model misses nothing: the Router
// serves the history without it and without a warning.
func TestResponsesPhaseIsLeftOutForAChatBackend(t *testing.T) {
	record := runPhaseCase(t, newPhaseRecorder(t), `{"model":"chat-model","store":false,"input":`+phasedResponsesClientHistory+`}`,
		jsonUpstream(string(extProcResponseFixture(llmprotocol.OpenAIChatV1))), false)
	require.NotContains(t, string(record.Upstream.Body), "phase")
	require.Contains(t, string(record.Upstream.Body), "Four.")
	require.NotContains(t, record.Response.Header.Get(headers.VSRWarnings), "phase")
}

// A backend may label a message only on output_item.done, or change the label
// there. The client and the stored reply get the label the message completed
// with.
func TestResponsesPhaseCompletedOnDoneIsKept(t *testing.T) {
	for name, added := range map[string]string{
		"sent only on done": "",
		"changed on done":   `"phase":"commentary",`,
	} {
		t.Run(name, func(t *testing.T) {
			chunks := append([]string(nil), phasedResponsesBackendStream...)
			chunks[1] = strings.Replace(chunks[1], `"phase":"final_answer",`, added, 1)
			require.NotContains(t, chunks[1], `"phase":"final_answer"`)

			recorder := newPhaseRecorder(t)
			record := runPhaseCase(t, recorder, `{"model":"responses-model","stream":true,"input":"2+2?"}`,
				&parity.Upstream{Status: http.StatusOK, Headers: [][]string{{"content-type", "text/event-stream"}}, Chunks: chunks}, true)
			var body strings.Builder
			for _, chunk := range record.Response.Chunks {
				body.Write(chunk)
			}
			require.Contains(t, body.String(), `"type":"response.output_item.done"`)
			var responseID string
			for _, frame := range strings.Split(body.String(), "\n\n") {
				_, data, found := strings.Cut(frame, "data: ")
				if !found || !strings.Contains(data, `"type":"response.completed"`) {
					continue
				}
				var event struct {
					Response struct {
						ID     string          `json:"id"`
						Output json.RawMessage `json:"output"`
					} `json:"response"`
				}
				require.NoError(t, json.Unmarshal([]byte(data), &event))
				require.Equal(t, []string{"final_answer"}, itemPhases(t, event.Response.Output), "%s", body.String())
				responseID = event.Response.ID
			}
			require.NotEmpty(t, responseID)
			require.NotContains(t, record.Response.Header.Get(headers.VSRWarnings), `field="output.phase"`)

			next := runPhaseCase(t, recorder, `{"model":"responses-model","input":"Sure?","previous_response_id":"`+responseID+`"}`,
				jsonUpstream(phasedResponsesBackendReply), false)
			var sent struct {
				Input json.RawMessage `json:"input"`
			}
			require.NoError(t, json.Unmarshal(next.Upstream.Body, &sent))
			require.Equal(t, []string{"final_answer"}, itemPhases(t, sent.Input), "the stored stream lost its label: %s", next.Upstream.Body)
		})
	}
}
