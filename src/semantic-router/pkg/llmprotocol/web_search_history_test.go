package llmprotocol

import (
	"encoding/json"
	"reflect"
	"slices"
	"strings"
	"testing"
)

// A search the Router translated for a Messages client leaves out of the
// history the citations the Router wrote for it in the same message: search
// citations with an empty, null or missing encrypted_index, on every text
// block of that message. Every other citation stays, as do the citations of
// a message with no search translated into Anthropic's form, before or after
// one that has it, and the messages the caller still holds are not changed.
func TestDropTranslatedSearchesLeavesOutTheCitationsItWrote(t *testing.T) {
	const (
		use      = `{"type":"server_tool_use","id":"srvtoolu_ws_1","name":"web_search","input":{"query":"q"}}`
		result   = `{"type":"web_search_tool_result","tool_use_id":"srvtoolu_ws_1","content":[]}`
		native   = `{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{"query":"q"}}`
		written  = `{"type":"web_search_result_location","url":"https://www.kernel.org/","title":"Kernel","cited_text":"Linux","encrypted_index":""}`
		own      = `{"type":"web_search_result_location","url":"https://go.dev/","title":"Go","cited_text":"Go","encrypted_index":"Eo8B"}`
		absent   = `{"type":"web_search_result_location","url":"https://go.dev/","title":"Go","cited_text":"Go"}`
		null     = `{"type":"web_search_result_location","url":"https://go.dev/","title":"Go","cited_text":"Go","encrypted_index":null}`
		numbered = `{"type":"web_search_result_location","url":"https://go.dev/","title":"Go","cited_text":"Go","encrypted_index":7}`
		quoted   = `{"type":"char_location","cited_text":"Go","document_index":0,"document_title":"Notes","start_char_index":0,"end_char_index":2}`
		call     = `{"type":"web_search_call","id":"ws_srvtoolu_1","status":"completed"}`
	)
	block := func(raw string) Content { return Content{Kind: ContentServerTool, Raw: json.RawMessage(raw)} }
	text := func(citations ...string) Content {
		content := Content{Kind: ContentText, Text: "Linux 7.2."}
		if len(citations) > 0 {
			content.Raw = json.RawMessage("[" + strings.Join(citations, ",") + "]")
		}
		return content
	}
	turn := func(content ...Content) Message { return Message{Role: RoleAssistant, Content: content} }
	responsesCall := Content{Kind: ContentServerTool, Raw: json.RawMessage(call), RawFormat: OpenAIResponsesV1}
	responsesText := text(written)
	responsesText.RawFormat = OpenAIResponsesV1
	// held copies the turns down to the bytes of each block, to compare with
	// what the caller holds after the call.
	held := func(turns []Message) []Message {
		copied := slices.Clone(turns)
		for index, message := range turns {
			copied[index].Content = slices.Clone(message.Content)
			for at, content := range message.Content {
				copied[index].Content[at].Raw = slices.Clone(content.Raw)
			}
		}
		return copied
	}
	both, searchOnly := []string{"content.server_tool", "content.citations"}, []string{"content.server_tool"}
	cases := []struct {
		name   string
		turns  []Message
		want   [][]string // the citations left on each text block, in order; nil for none
		fields []string
	}{
		{"translated turn", []Message{turn(block(use), block(result), text(written))}, [][]string{nil}, both},
		{"text before the search", []Message{turn(text(written), block(use), block(result))}, [][]string{nil}, both},
		{"only the result sent back", []Message{turn(block(result), text(written))}, [][]string{nil}, both},
		{
			"text on both sides of the search",
			[]Message{turn(text(written), block(use), text(written, own), block(result), text(own))},
			[][]string{nil, {own}, {own}},
			both,
		},
		{"two other citations beside it", []Message{turn(block(use), block(result), text(own, written, quoted))}, [][]string{{own, quoted}}, both},
		{"a null or missing index", []Message{turn(block(use), block(result), text(absent, null))}, [][]string{nil}, both},
		{"an index that is not a string", []Message{turn(block(use), block(result), text(numbered, written))}, [][]string{{numbered}}, both},
		{"a citation of another kind beside it", []Message{turn(block(use), block(result), text(quoted, written))}, [][]string{{quoted}}, both},
		{
			"the turns before and after keep their citations",
			[]Message{turn(block(native), text(written)), turn(block(use), block(result), text(written)), turn(text(written))},
			[][]string{{written}, nil, {written}},
			both,
		},
		{"two translated turns report once", []Message{turn(block(use), text(written)), turn(block(result), text(written))}, [][]string{nil, nil}, both},
		{"a later translated turn loses none", []Message{turn(block(use), text(written)), turn(block(result), text(own))}, [][]string{nil, {own}}, both},
		{"nothing the Router wrote", []Message{turn(block(use), block(result), text(own), text())}, [][]string{{own}, nil}, searchOnly},
		{"text written in another format", []Message{turn(block(use), block(result), responsesText)}, [][]string{{written}}, searchOnly},
		{"a search translated for a Responses client", []Message{turn(responsesCall, text(written))}, [][]string{{written}}, searchOnly},
		{"both kinds of translated search in one turn", []Message{turn(block(use), block(result), responsesCall, text(written))}, [][]string{nil}, both},
		{"no translated search", []Message{turn(block(native), text(written, absent, null))}, [][]string{{written, absent, null}}, nil},
		{"text without its search", []Message{turn(text(written))}, [][]string{{written}}, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			before := held(tc.turns)
			request := Request{Messages: tc.turns, Trusted: TrustedMetadata{SourceFormat: AnthropicMessagesV1}}
			diagnostics := DropTranslatedSearches(&request)
			var fields []string
			for _, diagnostic := range diagnostics {
				if diagnostic.Action != DiagnosticDropped || diagnostic.Source != AnthropicMessagesV1 {
					t.Fatalf("diagnostic %+v is not a drop from a Messages request", diagnostic)
				}
				fields = append(fields, diagnostic.Field)
			}
			if !reflect.DeepEqual(fields, tc.fields) {
				t.Fatalf("diagnostics %v, want %v", fields, tc.fields)
			}
			if wantGeneration := min(len(tc.fields), 1); request.Generation != uint64(wantGeneration) {
				t.Fatalf("generation %d, want %d", request.Generation, wantGeneration)
			}
			if !reflect.DeepEqual(tc.turns, before) {
				t.Fatalf("the turns the caller holds changed to %+v, were %+v", tc.turns, before)
			}
			if len(request.Messages) != len(tc.turns) {
				t.Fatalf("%d turns left, want %d", len(request.Messages), len(tc.turns))
			}
			var got [][]string
			for index, message := range request.Messages {
				for _, content := range message.Content {
					if content.Kind == ContentServerTool && isTranslatedSearch(content) {
						t.Fatalf("turn %d keeps the translated search %s", index, content.Raw)
					}
					if content.Kind != ContentText {
						continue
					}
					if content.Text != "Linux 7.2." {
						t.Fatalf("turn %d lost its text: %+v", index, message.Content)
					}
					var left []string
					if content.Raw != nil {
						var raw []json.RawMessage
						if err := json.Unmarshal(content.Raw, &raw); err != nil {
							t.Fatal(err)
						}
						if len(raw) == 0 {
							t.Fatalf("turn %d keeps a citation list with nothing in it: %s", index, content.Raw)
						}
						for _, citation := range raw {
							left = append(left, string(citation))
						}
					}
					got = append(got, left)
				}
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("citations left %v, want %v", got, tc.want)
			}
		})
	}
}
