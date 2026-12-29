package llmprotocol

import (
	"reflect"
	"testing"
)

func TestAssistantPhasesFollowFromTheirPlace(t *testing.T) {
	text, call := Content{Kind: ContentText, Text: "words"}, Content{Kind: ContentToolCall, ToolCall: &ToolCall{ID: "c", Name: "run"}}
	history := func() []Message {
		return []Message{
			{Role: RoleUser, Content: []Content{text}},
			{Role: RoleAssistant, Content: []Content{text, call}},
			{Role: RoleAssistant, Content: []Content{call, text}},
			{Role: RoleAssistant, Content: []Content{call}},
			{Role: RoleAssistant, Content: []Content{text}},
			{Role: RoleAssistant, Content: []Content{text}, Phase: PhaseCommentary},
		}
	}
	request := Request{Generation: 1, Messages: history()}
	named := NameAssistantPhases(request)
	var phases []MessagePhase
	for _, message := range named.Messages {
		phases = append(phases, message.Phase)
	}
	if want := []MessagePhase{"", PhaseCommentary, PhaseCommentary, "", PhaseFinalAnswer, PhaseCommentary}; !reflect.DeepEqual(phases, want) {
		t.Errorf("%q, want %q", phases, want)
	}
	if named.Generation != 2 || !reflect.DeepEqual(request.Messages, history()) {
		t.Errorf("generation %d, the client's messages %+v", named.Generation, request.Messages)
	}
	if again := NameAssistantPhases(named); !reflect.DeepEqual(again, named) {
		t.Error("it changes a request that has them")
	}
}
