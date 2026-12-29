package llmprotocol

import (
	"encoding/json"
	"reflect"
	"testing"
)

func changedRequest() Request {
	text := func(said string) []Content { return []Content{{Kind: ContentText, Text: said}} }
	return Request{
		Generation: 1, Trusted: TrustedMetadata{SourceFormat: AnthropicMessagesV1},
		Tools: []Tool{{Name: "read"}, {Name: "clock", DeferLoading: true}, {Name: "docs", DeferLoading: true}},
		ToolChanges: &ToolChanges{
			Declared: []Tool{{Name: "read"}, {Name: "clock", DeferLoading: true}, {Name: "docs", DeferLoading: true}},
			Offered:  []string{"docs"}, Names: []string{"read", "clock", "docs"}, Blocks: 1,
		},
		Messages: []Message{
			{Role: RoleUser, Content: text("Hi."), ToolChanges: []ToolChange{{Raw: json.RawMessage(`{}`)}}},
			{Role: RoleSystem, Content: text("Be brief."), ClearAt: "next_user_message"},
			{Role: RoleSystem, Content: text("Be exact.")},
		},
	}
}

var wholeForms = ConversationForms{DeferredTools: true, Changes: true}

func waiting(tools []Tool) []string {
	var names []string
	for _, tool := range tools {
		if tool.DeferLoading {
			names = append(names, tool.Name)
		}
	}
	return names
}

// A backend that takes the changes gets the request as it is. One that doesn't
// gets no tool that waits, and the client's own request stays what it was.
func TestProjectConversationChangesByWhatTheBackendTakes(t *testing.T) {
	request, untouched := changedRequest(), changedRequest()
	kept, diagnostics, err := ProjectConversationChanges(request, AnthropicMessagesV1, wholeForms, nil)
	if err != nil || len(diagnostics) != 0 || kept.KeepConversationForms != wholeForms || kept.Generation != request.Generation || kept.ToolChanges == nil {
		t.Fatalf("kept = %+v, %v, %v", kept, diagnostics, err)
	}
	accepted := []string{LossyFieldToolDeferLoading}
	for _, target := range []WireFormat{AnthropicMessagesV1, OpenAIChatV1, OpenAIResponsesV1} {
		if _, _, err := ProjectConversationChanges(request, target, ConversationForms{}, nil); err == nil {
			t.Fatalf("%s: tools in full, though nobody accepted that", target)
		}
		takes := wholeForms // Only Messages has the forms, whatever is said of the model.
		if target == AnthropicMessagesV1 {
			takes = ConversationForms{}
		}
		projected, diagnostics, err := ProjectConversationChanges(request, target, takes, accepted)
		if err != nil || len(diagnostics) != 2 {
			t.Fatalf("%s: %+v, %v", target, diagnostics, err)
		}
		if waiting(projected.Tools) != nil || projected.ToolChanges != nil || projected.Messages[0].ToolChanges != nil || projected.Messages[1].ClearAt != "" ||
			projected.KeepConversationForms != (ConversationForms{}) || projected.Generation == request.Generation {
			t.Fatalf("%s: projected = %+v", target, projected)
		}
	}
	if !reflect.DeepEqual(request, untouched) {
		t.Fatalf("the client's request changed: %+v", request)
	}
	plain := Request{Generation: 1, Tools: []Tool{{Name: "read"}}}
	if projected, _, err := ProjectConversationChanges(plain, OpenAIChatV1, ConversationForms{}, nil); err != nil || projected.Generation != 1 {
		t.Fatalf("a request without changes: %+v, %v", projected, err)
	}
}

// A gateway that keeps the client's beta headers to itself still takes deferred
// tools. The changes become the tools of now, and docs, which a block had
// offered, waits no more.
func TestDeferredToolsStayWithoutTheOtherChanges(t *testing.T) {
	projected, diagnostics, err := ProjectConversationChanges(changedRequest(), AnthropicMessagesV1, ConversationForms{DeferredTools: true}, nil)
	if err != nil || len(diagnostics) != 1 || diagnostics[0].Field != "messages[].clear_at" {
		t.Fatalf("%+v, %v", diagnostics, err)
	}
	if !reflect.DeepEqual(waiting(projected.Tools), []string{"clock"}) || projected.ToolChanges != nil || projected.Messages[0].ToolChanges != nil ||
		projected.Messages[1].ClearAt != "" || projected.Generation == 1 {
		t.Fatalf("projected = %+v", projected)
	}
}

// Anthropic refuses a reference to a tool the request doesn't have, and a request
// whose tools all wait. A tool filter of the Router's can leave either behind.
func TestDeferredToolsAfterAFilter(t *testing.T) {
	found := func(name string) Message {
		return Message{Role: RoleTool, Content: []Content{{Kind: ContentToolResult, ToolResult: &ToolResult{
			CallID: "call", Content: []Content{{Kind: ContentText, Text: name, ToolReference: name}},
		}}}}
	}
	for name, test := range map[string]struct {
		tools   []Tool
		waiting []string
		named   string
		changed bool
	}{
		"nothing is lost":  {[]Tool{{Name: "search"}, {Name: "clock", DeferLoading: true}}, []string{"clock"}, "clock", false},
		"the tool is gone": {[]Tool{{Name: "search"}, {Name: "docs", DeferLoading: true}}, []string{"docs"}, "", true},
		"all of them wait": {[]Tool{{Name: "clock", DeferLoading: true}}, nil, "", true},
		"no tool is left":  {nil, nil, "", true},
		"it waits no more": {[]Tool{{Name: "clock"}}, nil, "clock", false},
	} {
		request := Request{Generation: 1, Tools: test.tools, Messages: []Message{found("clock")}}
		projected, diagnostics, err := ProjectConversationChanges(request, AnthropicMessagesV1, wholeForms, nil)
		content := projected.Messages[0].Content[0].ToolResult.Content[0]
		if err != nil || len(diagnostics) != 0 || !reflect.DeepEqual(waiting(projected.Tools), test.waiting) ||
			content.ToolReference != test.named || content.Text != "clock" || (projected.Generation != 1) != test.changed {
			t.Errorf("%s: %+v, %+v, %v", name, projected, diagnostics, err)
		}
		if request.Messages[0].Content[0].ToolResult.Content[0].ToolReference != "clock" {
			t.Errorf("%s: the client's request changed", name)
		}
	}
}

// A tool that a message takes back is still among those the client declared, so
// the reference that once found it stays.
func TestAReferenceToAToolTakenBackStays(t *testing.T) {
	declared := []Tool{{Name: "search"}, {Name: "clock", DeferLoading: true}}
	request := Request{
		Generation: 1, Tools: declared[:1],
		ToolChanges: &ToolChanges{Declared: declared, Names: []string{"search"}, Blocks: 1},
		Messages: []Message{
			{Role: RoleTool, Content: []Content{{Kind: ContentToolResult, ToolResult: &ToolResult{
				CallID: "call", Content: []Content{{Kind: ContentText, Text: "clock", ToolReference: "clock"}},
			}}}, ToolChanges: []ToolChange{{Raw: json.RawMessage(`{}`)}}},
		},
	}
	projected, _, err := ProjectConversationChanges(request, AnthropicMessagesV1, wholeForms, nil)
	if err != nil || projected.Generation != 1 || projected.Messages[0].Content[0].ToolResult.Content[0].ToolReference != "clock" {
		t.Fatalf("projected = %+v, %v", projected, err)
	}
}

// A block that went with its message, or a tool that a filter took out, leaves
// the client's form untrue. A tool that a block had offered then waits no more.
func TestWithoutBrokenToolChanges(t *testing.T) {
	if whole := WithoutBrokenToolChanges(changedRequest()); whole.ToolChanges == nil || whole.Generation != 1 {
		t.Fatalf("whole changes were given up: %+v", whole)
	}
	for name, breaks := range map[string]func(*Request){
		"a lost block":  func(request *Request) { request.Messages = request.Messages[1:] },
		"a lost tool":   func(request *Request) { request.Tools = request.Tools[1:] },
		"another order": func(request *Request) { request.Tools[0], request.Tools[1] = request.Tools[1], request.Tools[0] },
	} {
		request := changedRequest()
		breaks(&request)
		broken := WithoutBrokenToolChanges(request)
		if broken.ToolChanges != nil || broken.Generation == request.Generation || !reflect.DeepEqual(waiting(broken.Tools), []string{"clock"}) {
			t.Errorf("%s: %+v", name, broken)
		}
	}
}

// Where Anthropic takes instructions in a row, one that changes something about
// the conversation keeps to itself.
func TestMessagesThatChangeTheConversationAreNotJoined(t *testing.T) {
	projected, diagnostics := ProjectSystemMessages(changedRequest(), AnthropicMessagesV1)
	if len(projected.Messages) != 3 || projected.Messages[1].ClearAt == "" || projected.Messages[2].ClearAt != "" || len(diagnostics) != 0 {
		t.Fatalf("messages = %+v, %+v", projected.Messages, diagnostics)
	}
}
