package llmprotocol

import (
	"reflect"
	"slices"
	"strings"
	"testing"
)

// effortsTalk is a conversation in which the client sets two efforts.
func effortsTalk(second, last string) []Message {
	text := func(said string) []Content { return []Content{{Kind: ContentText, Text: said}} }
	return []Message{
		{Role: RoleUser, Content: text("One.")},
		{Role: RoleAssistant, Content: text("Done.")},
		{Role: RoleSystem, ReasoningEffort: second},
		{Role: RoleUser, Content: text("Two.")},
		{Role: RoleSystem, Content: text("Be brief."), ReasoningEffort: last},
	}
}

func TestProjectMessageEffortsByWhatTheBackendTakes(t *testing.T) {
	without := slices.Delete(effortsTalk("", ""), 2, 3)
	for name, test := range map[string]struct {
		target   WireFormat
		takes    bool
		own      string
		messages []Message
	}{
		"OpenAI takes them":         {OpenAIResponsesV1, true, "medium", effortsTalk("low", "high")},
		"Anthropic takes them":      {AnthropicMessagesV1, true, "medium", effortsTalk("low", "high")},
		"another Responses backend": {OpenAIResponsesV1, false, "high", without},
		"Chat has no place for one": {OpenAIChatV1, true, "high", without},
	} {
		request := Request{Generation: 1, ReasoningEffort: "medium", Messages: effortsTalk("low", "high")}
		projected, stay := ProjectMessageEfforts(request, test.target, test.takes), test.own == "medium"
		if projected.ReasoningEffort != test.own || !reflect.DeepEqual(projected.Messages, test.messages) ||
			projected.KeepMessageEfforts != stay || (projected.Generation == 1) != stay {
			t.Errorf("%s: %+v", name, projected)
		}
		if !reflect.DeepEqual(request.Messages, effortsTalk("low", "high")) {
			t.Errorf("%s: the client's messages changed", name)
		}
	}
	plain := Request{Generation: 1, ReasoningEffort: "medium", Messages: without}
	if projected := ProjectMessageEfforts(plain, OpenAIChatV1, false); !reflect.DeepEqual(projected, plain) {
		t.Errorf("a request without them: %+v", projected)
	}
}

func TestWithMessageEffortsLeavesTheClientsMessages(t *testing.T) {
	request := Request{Generation: 1, ReasoningEffort: "none", Messages: effortsTalk("none", "high")}
	fitted := WithMessageEfforts(request, func(effort string) string { return strings.Replace(effort, "none", "low", 1) })
	if !reflect.DeepEqual(fitted.Messages, effortsTalk("low", "high")) || fitted.ReasoningEffort != "none" || fitted.Generation != 2 {
		t.Errorf("fitted: %+v", fitted)
	}
	if !reflect.DeepEqual(request.Messages, effortsTalk("none", "high")) {
		t.Error("the client's messages changed")
	}
	if same := WithMessageEfforts(request, func(effort string) string { return effort }); !reflect.DeepEqual(same, request) {
		t.Errorf("nothing to change: %+v", same)
	}
}
