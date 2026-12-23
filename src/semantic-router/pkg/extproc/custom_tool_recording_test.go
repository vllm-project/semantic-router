package extproc

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

// recordedCustomCall is a custom call as Codex sent it or got it back.
type recordedCustomCall struct {
	CallID    string `json:"call_id"`
	Namespace string `json:"namespace"`
	Name      string `json:"name"`
	Input     string `json:"input"`
}

// flatName is the name a backend that has no namespaces knows the tool by.
func (call recordedCustomCall) flatName() string {
	if call.Namespace == "" {
		return call.Name
	}
	return call.Namespace + "__" + call.Name
}

// codexMessagesSession is a Codex CLI session that ran through a Router in
// front of a Messages backend; see testdata/custom_tool_sessions/README.md.
type codexMessagesSession struct {
	Path  string `json:"path"`
	Turns []struct {
		Body       json.RawMessage     `json:"body"`
		Reply      string              `json:"reply"`
		CustomCall *recordedCustomCall `json:"custom_call"`
	} `json:"turns"`
}

// recordedCustomTools are the flat names of a Responses request's custom
// tools, at the top level and in additional_tools items, its custom calls,
// and the calls whose output it carries.
func recordedCustomTools(t *testing.T, body json.RawMessage) ([]string, []recordedCustomCall, []string) {
	t.Helper()
	type tool struct {
		Type  string `json:"type"`
		Name  string `json:"name"`
		Tools []struct {
			Type string `json:"type"`
			Name string `json:"name"`
		} `json:"tools"`
	}
	var request struct {
		Tools []tool `json:"tools"`
		Input []struct {
			Type  string `json:"type"`
			Tools []tool `json:"tools"`
			recordedCustomCall
		} `json:"input"`
	}
	require.NoError(t, json.Unmarshal(body, &request))
	var names []string
	collect := func(tools []tool) {
		for _, declared := range tools {
			if declared.Type == "custom" {
				names = append(names, declared.Name)
			}
			for _, inner := range declared.Tools {
				if declared.Type == "namespace" && inner.Type == "custom" {
					names = append(names, declared.Name+"__"+inner.Name)
				}
			}
		}
	}
	collect(request.Tools)
	var calls []recordedCustomCall
	var outputs []string
	for _, item := range request.Input {
		switch item.Type {
		case "additional_tools":
			collect(item.Tools)
		case "custom_tool_call":
			calls = append(calls, item.recordedCustomCall)
		case "custom_tool_call_output":
			outputs = append(outputs, item.CallID)
		}
	}
	return names, calls, outputs
}

// clientCustomCalls reads the custom calls a Responses stream completes, and
// the text each call's input deltas add up to.
func clientCustomCalls(t *testing.T, stream string) ([]recordedCustomCall, map[string]string) {
	t.Helper()
	var calls []recordedCustomCall
	streamed := map[string]string{}
	for _, frame := range strings.Split(strings.TrimSpace(stream), "\n\n") {
		_, data, found := strings.Cut(frame, "data: ")
		require.True(t, found, "frame %q", frame)
		var event struct {
			Type   string `json:"type"`
			ItemID string `json:"item_id"`
			Delta  string `json:"delta"`
			Item   struct {
				ID   string `json:"id"`
				Type string `json:"type"`
				recordedCustomCall
			} `json:"item"`
		}
		require.NoError(t, json.Unmarshal([]byte(data), &event), data)
		switch {
		case event.Type == "response.custom_tool_call_input.delta":
			streamed[event.ItemID] += event.Delta
		case event.Type == "response.output_item.done" && event.Item.Type == "custom_tool_call":
			calls = append(calls, event.Item.recordedCustomCall)
			streamed[event.Item.CallID] = streamed[event.Item.ID]
		}
	}
	return calls, streamed
}

// A real Codex CLI 0.179.0 session, recorded through a Router in front of a
// scripted Messages backend, replays turn by turn. Each request reaches the
// backend with its custom tools as functions and its earlier custom calls as
// tool_use of {"input": …}, and each streamed reply reaches Codex with the
// custom call it got: the main agent's freeform apply_patch, and code mode's
// exec from a subagent in Responses lite mode. Codex ran both: a later
// request carries each call with its output.
func TestARecordedCodexSessionRunsOnAMessagesBackend(t *testing.T) {
	data, err := os.ReadFile("testdata/custom_tool_sessions/codex-cli-0.179.0-messages-backend.json")
	require.NoError(t, err)
	var session codexMessagesSession
	require.NoError(t, json.Unmarshal(data, &session))
	require.NotEmpty(t, session.Turns)
	router := customToolRouter(t)

	var got []recordedCustomCall
	ran, answered := map[string]string{}, map[string]bool{}
	for index, turn := range session.Turns {
		ctx := &RequestContext{Headers: map[string]string{}}
		sent := readSentMessages(t, dispatchedBody(t, sendRequest(t, router, session.Path, string(turn.Body), ctx)))
		schemas := map[string]string{}
		for _, tool := range sent.Tools {
			schemas[tool.Name] = string(tool.InputSchema)
		}
		names, calls, outputs := recordedCustomTools(t, turn.Body)
		for _, callID := range outputs {
			answered[callID] = true
		}
		for _, name := range names {
			require.Contains(t, schemas[name], `"input":{"description":"The tool's input, as free-form text`, "turn %d: custom tool %s", index, name)
		}
		uses := map[string]any{}
		for _, message := range sent.Messages {
			for _, block := range message.Content {
				if block["type"] == "tool_use" {
					uses[block["id"].(string)] = block["input"]
				}
			}
		}
		for _, call := range calls {
			require.Equal(t, map[string]any{"input": call.Input}, uses[call.CallID], "turn %d: call %s", index, call.CallID)
			ran[call.CallID] = call.Input
		}

		reads := strings.SplitAfter(turn.Reply, "\n\n")
		received := answerMessagesTurn(t, router, ctx, "text/event-stream", reads[:len(reads)-1]...)
		completed, streamed := clientCustomCalls(t, received)
		if turn.CustomCall == nil {
			require.Empty(t, completed, "turn %d", index)
			continue
		}
		require.Equal(t, []recordedCustomCall{*turn.CustomCall}, completed, "turn %d", index)
		require.Equal(t, turn.CustomCall.Input, streamed[turn.CustomCall.CallID], "turn %d: the streamed input", index)
		require.Contains(t, schemas, turn.CustomCall.flatName())
		got = append(got, *turn.CustomCall)
	}
	require.Len(t, got, 2)
	require.Equal(t, []string{"apply_patch", "functions__exec"}, []string{got[0].flatName(), got[1].flatName()})
	for _, call := range got {
		require.Equal(t, call.Input, ran[call.CallID], "Codex did not send %s back", call.CallID)
		require.True(t, answered[call.CallID], "Codex sent no output for %s", call.CallID)
	}
}
