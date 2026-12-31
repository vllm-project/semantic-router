package llmprotocol

import (
	"encoding/json"
	"reflect"
	"slices"
	"strings"
	"testing"
)

// joinTalk is a conversation in short: "u" for the user, "a" for a reply, "s" for
// a system message, "r" for a tool result; behind a colon, the tools it names.
func joinTalk(tools, talk string) Request {
	request := Request{Generation: 1, Trusted: TrustedMetadata{SourceFormat: AnthropicMessagesV1}}
	for _, name := range strings.Fields(tools) {
		plain := strings.TrimSuffix(name, "*") // a star has it wait
		request.Tools = append(request.Tools, Tool{Name: plain, DeferLoading: plain != name})
	}
	for _, said := range strings.Fields(talk) {
		role, named, _ := strings.Cut(said, ":")
		message := Message{Content: []Content{{Kind: ContentText, Text: "words"}}}
		switch role {
		case "u":
			message.Role = RoleUser
		case "a":
			message.Role = RoleAssistant
		case "s":
			message.Role = RoleSystem
			for _, name := range strings.FieldsFunc(named, func(r rune) bool { return r == ',' }) {
				change := ToolChange{Raw: json.RawMessage(`{}`), Name: strings.TrimPrefix(name, "-"), Removes: strings.HasPrefix(name, "-")}
				message.ToolChanges = append(message.ToolChanges, change)
			}
		case "r":
			message.Role = RoleTool
			result := &ToolResult{CallID: "call"}
			for _, name := range strings.FieldsFunc(named, func(r rune) bool { return r == ',' }) {
				result.Content = append(result.Content, Content{Kind: ContentText, Text: name, ToolReference: name})
			}
			message.Content = []Content{{Kind: ContentToolResult, ToolResult: result}}
		}
		request.Messages = append(request.Messages, message)
	}
	return request
}

// joined spells the tools a request declares and where the others join: the
// index of the message before each.
func joined(request Request) string {
	joins := map[string]bool{}
	var said []string
	for index, message := range request.Messages {
		for _, name := range message.JoiningTools {
			joins[name] = true
			said = append(said, name+"@"+string(rune('0'+index)))
		}
	}
	var declared []string
	for _, tool := range request.Tools {
		if !joins[tool.Name] {
			declared = append(declared, tool.Name)
		}
	}
	return strings.Join(append(append(declared, "|"), said...), " ")
}

func TestToolsJoinWhereTheConversationNamesThem(t *testing.T) {
	for name, test := range map[string]struct{ tools, talk, want string }{
		"nothing found yet":         {"run search clock*", "u a r", "run search |"},
		"found":                     {"run search clock*", "u a r:clock", "run search | clock@2"},
		"found long ago":            {"run search clock*", "u a r:clock a r a u", "run search | clock@2"},
		"found twice":               {"run search clock*", "u a r:clock a r:clock", "run search | clock@2"},
		"in the client's own order": {"clock* run docs* search", "u a r:docs a r:clock", "run search | docs@2 clock@4"},
		"beside another result":     {"run search clock* docs*", "u a r:clock r:docs a", "run search | clock@3 docs@3"},
		"offered by a message":      {"run clock*", "u s:clock a", "run | clock@1"},
		"taken back before that":    {"run clock*", "u s:-clock a u s:clock a", "run | clock@4"},
		"unknown":                   {"run", "u a r:clock", "run |"},
	} {
		request := joinTalk(test.tools, test.talk)
		for _, message := range request.Messages {
			if len(message.ToolChanges) > 0 {
				request.ToolChanges = &ToolChanges{Declared: request.Tools, Offered: []string{"clock"}, Names: []string{"run", "clock"}, Blocks: 1}
			}
		}
		projected, diagnostics, err := ProjectConversationChanges(request, OpenAIResponsesV1, ConversationForms{AdditionalTools: true}, nil)
		if err != nil || len(diagnostics) != 0 || joined(projected) != test.want {
			t.Errorf("%s: %q, %+v, %v", name, joined(projected), diagnostics, err)
		}
		_, referenced := defersTools(projected)
		blocks := slices.ContainsFunc(projected.Messages, func(message Message) bool { return message.ToolChanges != nil })
		if waiting(projected.Tools) != nil || referenced || blocks || projected.ToolChanges != nil {
			t.Errorf("%s: Anthropic's forms go out: %+v", name, projected)
		}
		if again, _, _ := ProjectConversationChanges(projected, OpenAIResponsesV1, projected.KeepConversationForms, nil); !reflect.DeepEqual(again, projected) {
			t.Errorf("%s: the codec's own projection changes it", name)
		}
	}
}

// Only the Responses API has the item, whatever is said of the model.
func TestToolsJoinOnTheResponsesAPIAlone(t *testing.T) {
	every := ConversationForms{DeferredTools: true, Changes: true, AdditionalTools: true}
	request := joinTalk("run clock*", "u a r:clock")
	kept, _, err := ProjectConversationChanges(request, AnthropicMessagesV1, every, nil)
	if err != nil || kept.KeepConversationForms != wholeForms || kept.Generation != 1 || joined(kept) != "run clock |" || !reflect.DeepEqual(waiting(kept.Tools), []string{"clock"}) {
		t.Errorf("Claude: %+v, %v", kept, err)
	}
	inFull, diagnostics, err := ProjectConversationChanges(request, OpenAIChatV1, every, []string{LossyFieldToolDeferLoading})
	if err != nil || len(diagnostics) != 1 || joined(inFull) != "run clock |" || waiting(inFull.Tools) != nil {
		t.Errorf("Chat: %+v, %+v, %v", inFull, diagnostics, err)
	}
}

// A tool that a message defines joins there. One that it defines anew stands in
// the list, as one that it takes back leaves it.
func TestToolsThatAMessageDefinesJoinThere(t *testing.T) {
	request := joinTalk("run clock read", "u s:clock,run,-old a")
	request.ToolChanges = &ToolChanges{
		Declared: []Tool{{Name: "run"}, {Name: "read"}, {Name: "old"}}, Offered: []string{"clock", "run"}, Names: []string{"run", "clock", "read"}, Blocks: 3,
	}
	projected, _, err := ProjectConversationChanges(request, OpenAIResponsesV1, ConversationForms{AdditionalTools: true}, nil)
	if err != nil || joined(projected) != "run read | clock@1" {
		t.Fatalf("%q, %v", joined(projected), err)
	}
	request.Messages = request.Messages[:1] // Something took the message out.
	projected, _, err = ProjectConversationChanges(request, OpenAIResponsesV1, ConversationForms{AdditionalTools: true}, nil)
	if err != nil || joined(projected) != "run clock read |" {
		t.Fatalf("without the message: %q, %v", joined(projected), err)
	}
}

// Where nothing could find a tool that waits, or the client asks for it by name,
// the backend gets it at once.
func TestToolsThatNothingCouldFindDoNotWait(t *testing.T) {
	forms := ConversationForms{AdditionalTools: true}
	searched := joinTalk("run clock*", "u")
	searched.Tools = append(searched.Tools, Tool{Kind: ToolKindServer, Name: "tool_search_tool_regex"})
	if _, _, err := ProjectConversationChanges(searched, OpenAIResponsesV1, forms, nil); err == nil {
		t.Error("tools in full, though nobody accepted that")
	}
	projected, diagnostics, err := ProjectConversationChanges(searched, OpenAIResponsesV1, forms, []string{LossyFieldToolDeferLoading})
	if err != nil || len(diagnostics) != 1 || joined(projected) != "run clock tool_search_tool_regex |" {
		t.Errorf("Anthropic searches: %q, %+v, %v", joined(projected), diagnostics, err)
	}
	asked := joinTalk("run clock* docs*", "u")
	asked.ToolChoice.Name = "clock"
	if projected, _, err := ProjectConversationChanges(asked, OpenAIResponsesV1, forms, nil); err != nil || joined(projected) != "run clock |" {
		t.Errorf("the client asks for it: %q, %v", joined(projected), err)
	}
}
