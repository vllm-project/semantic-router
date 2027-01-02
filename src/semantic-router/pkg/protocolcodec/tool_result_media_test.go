package protocolcodec

import (
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// A one-pixel PNG, standing in for the picture a read tool returns.
const toolMediaPNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="

// opencode over Chat Completions moves the image a tool returned into a user
// message after the tool results, as the harness's image instruction recorded
// it: the user's instruction with the picture, two tool calls, their results,
// then "Attached media from tool result:" and the picture.
func TestChatDecodingMarksAToolResultsMediaMessage(t *testing.T) {
	body := `{"model":"auto","stream":true,"messages":[
		{"role":"system","content":"You are a coding agent."},
		{"role":"user","content":[
			{"type":"text","text":"Called the Read tool with the following input: {\"filePath\":\"docs/diagram.png\"}"},
			{"type":"text","text":"Image read successfully"},
			{"type":"image_url","image_url":{"url":"` + toolMediaPNG + `"}},
			{"type":"text","text":"Describe docs/diagram.png in answers/diagram.md."}]},
		{"role":"assistant","content":"","tool_calls":[
			{"id":"call_read","type":"function","function":{"name":"read","arguments":"{\"filePath\":\"docs/diagram.png\"}"}},
			{"id":"call_ls","type":"function","function":{"name":"bash","arguments":"{\"command\":\"ls answers\"}"}}]},
		{"role":"tool","tool_call_id":"call_read","content":"Image read successfully"},
		{"role":"tool","tool_call_id":"call_ls","content":"total 0"},
		{"role":"user","content":[
			{"type":"text","text":"Attached media from tool result:"},
			{"type":"image_url","image_url":{"url":"` + toolMediaPNG + `"}}]}]}`
	request, _, _, err := NewBuiltinEngine().DecodeRequest(llmprotocol.OpenAIChatV1, []byte(body))
	if err != nil {
		t.Fatal(err)
	}
	messages := request.Messages
	if len(messages) != 5 {
		t.Fatalf("decoded %d messages", len(messages))
	}
	if last := messages[4]; !last.ToolResultMedia || !last.WithToolResults {
		t.Fatalf("the tool result's media message is not marked: %+v", last)
	}
	if instruction := messages[0]; instruction.ToolResultMedia || instruction.WithToolResults {
		t.Fatalf("the user's instruction with its picture is marked: %+v", instruction)
	}
}

// The Router moves the images of a tool result behind it for a Chat backend. Where
// it reads such a request itself, they are still the tool's.
func TestTheRoutersOwnMediaMessageIsMarked(t *testing.T) {
	engine := NewBuiltinEngine()
	request, _, _, err := engine.DecodeRequest(llmprotocol.OpenAIResponsesV1, []byte(`{"model":"auto","store":false,"input":[
		{"type":"message","role":"user","content":"Look at docs/diagram.png."},
		{"type":"function_call","call_id":"call_view","name":"view_image","arguments":"{}"},
		{"type":"function_call_output","call_id":"call_view","output":[{"type":"input_image","image_url":"`+toolMediaPNG+`"}]}]}`))
	if err != nil {
		t.Fatal(err)
	}
	encoded, err := engine.EncodeRequest(llmprotocol.OpenAIChatV1, request, llmprotocol.Envelope{})
	if err != nil {
		t.Fatal(err)
	}
	again, _, _, err := engine.DecodeRequest(llmprotocol.OpenAIChatV1, encoded.Body)
	if err != nil {
		t.Fatal(err)
	}
	if last := again.Messages[len(again.Messages)-1]; last.Role != llmprotocol.RoleUser || !last.ToolResultMedia {
		t.Fatalf("the image the Router moved is not marked: %+v", last)
	}
}

// Codex over Responses: an image the client sends in a user item after
// function_call_output belongs to that tool result; an instruction with an
// image, the shape the harness recorded for the user's own picture, does not.
func TestResponsesDecodingMarksAToolResultsMediaItem(t *testing.T) {
	body := `{"model":"auto","store":false,"input":[
		{"type":"message","role":"user","content":[
			{"type":"input_text","text":"<image name=[Image #1] path=\"docs/diagram.png\">"},
			{"type":"input_image","image_url":"` + toolMediaPNG + `"},
			{"type":"input_text","text":"</image>"},
			{"type":"input_text","text":"Describe docs/diagram.png in answers/diagram.md."}]},
		{"type":"function_call","call_id":"call_view","name":"view_image","arguments":"{\"path\":\"docs/diagram.png\"}"},
		{"type":"function_call_output","call_id":"call_view","output":"attached the image"},
		{"type":"message","role":"user","content":[{"type":"input_image","image_url":"` + toolMediaPNG + `"}]}]}`
	request, _, _, err := NewBuiltinEngine().DecodeRequest(llmprotocol.OpenAIResponsesV1, []byte(body))
	if err != nil {
		t.Fatal(err)
	}
	messages := request.Messages
	if len(messages) != 4 {
		t.Fatalf("decoded %d messages", len(messages))
	}
	if last := messages[3]; !last.ToolResultMedia || !last.WithToolResults {
		t.Fatalf("the tool result's image item is not marked: %+v", last)
	}
	if instruction := messages[0]; instruction.ToolResultMedia || instruction.WithToolResults {
		t.Fatalf("the user's instruction with its picture is marked: %+v", instruction)
	}
}
