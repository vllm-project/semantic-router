package protocolcodec

import (
	"context"
	"encoding/json"
	"slices"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// A search that failed fails in the other vendor's form too.
func TestFailedSearchesCrossVendors(t *testing.T) {
	engine := NewBuiltinEngine()
	claude := `{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[` + webSearchCall + `,` +
		`{"type":"web_search_tool_result","tool_use_id":"srvtoolu_1","content":{"type":"web_search_tool_result_error","error_code":"max_uses_exceeded"}},` +
		`{"type":"text","text":"I could not search."}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":2,"output_tokens":3}}`
	result, err := engine.TranslateResponse(llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIResponsesV1, []byte(claude), nil)
	if err != nil {
		t.Fatal(err)
	}
	var responses struct {
		Output []json.RawMessage `json:"output"`
	}
	if err = json.Unmarshal(result.Body, &responses); err != nil || len(responses.Output) != 2 {
		t.Fatalf("Responses reply %s: %v", result.Body, err)
	}
	requireJSONEqual(t, "failed call", responses.Output[0], `{"id":"ws_srvtoolu_1","type":"web_search_call","status":"failed",`+
		`"action":{"type":"search","query":"current Go release","queries":["current Go release"]}}`)

	gpt := `{"id":"resp_1","object":"response","created_at":1,"model":"m","status":"completed","output":[` +
		`{"type":"web_search_call","id":"ws_1","status":"failed","action":{"type":"search","query":"go release"}},` +
		`{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"I could not search.","annotations":[]}]}],` +
		`"usage":{"input_tokens":2,"output_tokens":3,"total_tokens":5}}`
	result, err = engine.TranslateResponse(llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1, []byte(gpt), nil)
	if err != nil {
		t.Fatal(err)
	}
	var messages struct {
		Content []json.RawMessage `json:"content"`
	}
	if err = json.Unmarshal(result.Body, &messages); err != nil || len(messages.Content) != 3 {
		t.Fatalf("Messages reply %s: %v", result.Body, err)
	}
	requireJSONEqual(t, "failed result", messages.Content[1], `{"type":"web_search_tool_result","tool_use_id":"srvtoolu_ws_1",`+
		`"content":{"type":"web_search_tool_result_error","error_code":"unavailable"}}`)
}

// A streamed search whose result never comes still completes for a Responses
// client, under the Responses stream contract.
func TestAStreamedSearchWithoutItsResultCompletes(t *testing.T) {
	events := []string{
		`{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":2,"output_tokens":1}}}`,
		`{"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{}}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"query\":\"go release\"}"}}`,
		`{"type":"content_block_stop","index":0}`,
		`{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":3}}`,
		`{"type":"message_stop"}`,
	}
	var body strings.Builder
	for _, data := range events {
		var typed struct {
			Type string `json:"type"`
		}
		_ = json.Unmarshal([]byte(data), &typed)
		body.WriteString("event: " + typed.Type + "\ndata: " + data + "\n\n")
	}
	engine := NewBuiltinEngine()
	stream, err := engine.NewStream(llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIResponsesV1, llmprotocol.StreamContext{Context: context.Background(), PublicModel: "m"})
	if err != nil {
		t.Fatal(err)
	}
	frames, _, _, err := stream.Push([]byte(body.String()))
	if err == nil {
		var final [][]byte
		final, _, _, err = stream.Finalize(nil)
		frames = append(frames, final...)
	}
	if err != nil {
		t.Fatal(err)
	}
	client := slices.Concat(frames...)
	verify, err := engine.NewStream(llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIResponsesV1, llmprotocol.StreamContext{Context: context.Background(), PublicModel: "m"})
	if err != nil {
		t.Fatal(err)
	}
	if _, _, _, err := verify.Push(client); err != nil {
		t.Fatalf("client stream breaks the Responses contract: %v\n%s", err, client)
	}
	done := `"item":{"id":"ws_srvtoolu_1","type":"web_search_call","status":"completed","action":{"type":"search","query":"go release","queries":["go release"]}}`
	if !strings.Contains(string(client), "event: response.web_search_call.completed\n") || !strings.Contains(string(client), done) {
		t.Fatalf("the search never completed:\n%s", client)
	}
}

// A search the Router translated, sent back by the client, reaches no
// backend, even one of the client's own API: the source bytes still carry
// it, so they are not replayed.
func TestTranslatedSearchesSentBackAreDropped(t *testing.T) {
	engine := NewBuiltinEngine()
	claudeCode := `{"model":"m","max_tokens":64,"tools":[` + webSearchTool + `],"messages":[{"role":"user","content":"Which Go release is current?"},` +
		`{"role":"assistant","content":[{"type":"server_tool_use","id":"srvtoolu_ws_1","name":"web_search","input":{"query":"go release"}},` +
		`{"type":"web_search_tool_result","tool_use_id":"srvtoolu_ws_1","content":[{"type":"web_search_result","title":"Go","url":"https://go.dev/","encrypted_content":""}]},` +
		`{"type":"text","text":"Go 1.27.4 is current."}]},{"role":"user","content":"And before it?"}]}`
	codex := `{"model":"m","input":[{"role":"user","content":"Which Go release is current?"},` +
		`{"type":"web_search_call","id":"ws_srvtoolu_1","status":"completed","action":{"type":"search","query":"go release"}},` +
		`{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Go 1.27.4 is current.","annotations":[]}]},` +
		`{"role":"user","content":"And before it?"}],"tools":[{"type":"web_search"}]}`
	for body, format := range map[string]llmprotocol.WireFormat{claudeCode: llmprotocol.AnthropicMessagesV1, codex: llmprotocol.OpenAIResponsesV1} {
		result, err := engine.TranslateRequest(format, format, []byte(body), nil)
		if err != nil {
			t.Fatalf("%s: %v", format, err)
		}
		sent := string(result.Body)
		if strings.Contains(sent, "srvtoolu_ws_1") || strings.Contains(sent, "ws_srvtoolu_1") || !strings.Contains(sent, "Go 1.27.4 is current.") {
			t.Fatalf("%s: backend body %s", format, sent)
		}
		dropped := false
		for _, diagnostic := range result.Diagnostics {
			dropped = dropped || diagnostic.Field == "content.server_tool" && diagnostic.Action == llmprotocol.DiagnosticDropped
		}
		if !dropped {
			t.Fatalf("%s: the drop is not reported: %+v", format, result.Diagnostics)
		}
	}
}

// The citations the Router wrote for a translated search go with it when a
// Messages client sends the reply back. A Messages backend gets the answer
// without them, a Responses backend as before, and a Chat backend, which
// takes no server tool content, is no longer refused for what they left on
// the text.
func TestTranslatedSearchCitationsSentBackAreDropped(t *testing.T) {
	engine := NewBuiltinEngine()
	gpt := `{"id":"resp_1","object":"response","created_at":1,"model":"m","status":"completed","output":[` +
		`{"type":"web_search_call","id":"ws_1","status":"completed","action":{"type":"search","query":"go release"}},` +
		`{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Go 1.27.4 is current.",` +
		`"annotations":[{"type":"url_citation","url":"https://go.dev/","title":"Go","start_index":0,"end_index":9}]}]}],` +
		`"usage":{"input_tokens":2,"output_tokens":3,"total_tokens":5}}`
	reply, err := engine.TranslateResponse(llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1, []byte(gpt), nil)
	if err != nil {
		t.Fatal(err)
	}
	var message struct {
		Content json.RawMessage `json:"content"`
	}
	if err = json.Unmarshal(reply.Body, &message); err != nil {
		t.Fatal(err)
	}
	if blocks := string(message.Content); !strings.Contains(blocks, `"id":"`+llmprotocol.TranslatedAnthropicSearchPrefix) ||
		!strings.Contains(blocks, `"encrypted_index":""`) {
		t.Fatalf("the reply carries no translated search with a citation: %s", blocks)
	}
	sentBack := `{"model":"m","max_tokens":64,"messages":[{"role":"user","content":"Which Go release is current?"},` +
		`{"role":"assistant","content":` + string(message.Content) + `},{"role":"user","content":"And before it?"}]}`
	for _, backend := range []struct {
		format        llmprotocol.WireFormat
		turns, answer string
	}{
		{llmprotocol.AnthropicMessagesV1, "messages", `{"role":"assistant","content":[{"type":"text","text":"Go 1.27.4 is current."}]}`},
		{llmprotocol.OpenAIResponsesV1, "input", `{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Go 1.27.4 is current.","annotations":[]}]}`},
		{llmprotocol.OpenAIChatV1, "messages", `{"role":"assistant","content":"Go 1.27.4 is current."}`},
	} {
		result, err := engine.TranslateRequest(llmprotocol.AnthropicMessagesV1, backend.format, []byte(sentBack), nil)
		if err != nil {
			t.Fatalf("%s: %v", backend.format, err)
		}
		var body map[string]json.RawMessage
		var turns []json.RawMessage
		if err = json.Unmarshal(result.Body, &body); err == nil {
			err = json.Unmarshal(body[backend.turns], &turns)
		}
		if err != nil || len(turns) != 3 {
			t.Fatalf("%s: backend body %s: %v", backend.format, result.Body, err)
		}
		requireJSONEqual(t, string(backend.format)+" answer", turns[1], backend.answer)
		searches, citations := 0, 0
		for _, diagnostic := range result.Diagnostics {
			if diagnostic.Action != llmprotocol.DiagnosticDropped {
				continue
			}
			switch diagnostic.Field {
			case "content.server_tool":
				searches++
			case "content.citations":
				citations++
			}
		}
		if searches != 1 || citations != 1 {
			t.Fatalf("%s: %d search drops and %d citation drops reported, want one of each: %+v", backend.format, searches, citations, result.Diagnostics)
		}
	}
}
