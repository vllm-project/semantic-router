package llmprotocol

import (
	"encoding/json"
	"fmt"
	"reflect"
	"slices"
	"testing"
)

var breakpointDirective = CacheDirective{Type: "ephemeral", TTL: "5m"}

func breakpointText(role Role, texts ...string) Message {
	contents := make([]Content, 0, len(texts))
	for _, text := range texts {
		contents = append(contents, Content{Kind: ContentText, Text: text})
	}
	return Message{Role: role, Content: contents}
}

func breakpointCalls(ids ...string) Message {
	contents := make([]Content, 0, len(ids))
	for _, id := range ids {
		contents = append(contents, Content{Kind: ContentToolCall, ToolCall: &ToolCall{ID: id, Name: "read", Arguments: "{}"}})
	}
	return Message{Role: RoleAssistant, Content: contents}
}

func breakpointResult(id string) Message {
	return Message{Role: RoleTool, Content: []Content{{
		Kind: ContentToolResult, ToolResult: &ToolResult{CallID: id, Content: []Content{{Kind: ContentText, Text: "result " + id}}},
	}}}
}

func breakpointRequest(messages ...Message) Request {
	return Request{
		Generation: 1,
		Instructions: []InstructionBlock{{Role: RoleSystem, Content: []Content{
			{Kind: ContentText, Text: "You are a coding agent."},
			{Kind: ContentText, Text: "Follow the repository's rules."},
		}}},
		Tools: []Tool{
			{Name: "read", InputSchema: json.RawMessage(`{"type":"object"}`)},
			{Name: "write", InputSchema: json.RawMessage(`{"type":"object"}`)},
		},
		Messages: messages,
	}
}

// breakpointMarks lists where a request carries breakpoints: "tool[i]",
// "system[i]", "message[i].content[j]", and inside a tool result
// "message[i].content[j].result[k]".
func breakpointMarks(request Request) []string {
	var marks []string
	for index, tool := range request.Tools {
		if tool.Cache != nil {
			marks = append(marks, fmt.Sprintf("tool[%d]", index))
		}
	}
	position := 0
	for _, instruction := range request.Instructions {
		for _, content := range instruction.Content {
			if content.Cache != nil {
				marks = append(marks, fmt.Sprintf("system[%d]", position))
			}
			position++
		}
	}
	for index, message := range request.Messages {
		for place, content := range message.Content {
			if content.Cache != nil {
				marks = append(marks, fmt.Sprintf("message[%d].content[%d]", index, place))
			}
			if content.ToolResult == nil {
				continue
			}
			for inner, block := range content.ToolResult.Content {
				if block.Cache != nil {
					marks = append(marks, fmt.Sprintf("message[%d].content[%d].result[%d]", index, place, inner))
				}
			}
		}
	}
	return marks
}

func TestPlaceCacheBreakpointsFollowsTheConversation(t *testing.T) {
	for _, check := range []struct {
		name     string
		messages []Message
		want     []string
	}{
		{
			"the first turn marks the system prompt and the prompt",
			[]Message{breakpointText(RoleUser, "Fix the failing test.")},
			[]string{"system[1]", "message[0].content[0]"},
		},
		{
			"a later turn marks the previous prompt too",
			[]Message{
				breakpointText(RoleUser, "Fix the failing test."),
				breakpointText(RoleAssistant, "Which test?"),
				breakpointText(RoleUser, "The cache test."),
			},
			[]string{"system[1]", "message[0].content[0]", "message[2].content[0]"},
		},
		{
			"the first tool results read the prompt's cache",
			[]Message{
				breakpointText(RoleUser, "Fix the failing test."),
				breakpointCalls("a", "b"),
				breakpointResult("a"),
				breakpointResult("b"),
			},
			[]string{"system[1]", "message[0].content[0]", "message[3].content[0]"},
		},
		{
			"later tool results read the earlier results' cache",
			[]Message{
				breakpointText(RoleUser, "Fix the failing test."),
				breakpointCalls("a"),
				breakpointResult("a"),
				breakpointCalls("b"),
				breakpointResult("b"),
			},
			[]string{"system[1]", "message[2].content[0]", "message[4].content[0]"},
		},
		{
			"an assistant turn in several messages counts as one",
			[]Message{
				breakpointText(RoleUser, "Fix the failing test."),
				breakpointText(RoleAssistant, "Reading it."),
				breakpointCalls("a"),
				breakpointResult("a"),
			},
			[]string{"system[1]", "message[0].content[0]", "message[3].content[0]"},
		},
		{
			"a developer message inside the conversation is passed over",
			[]Message{
				breakpointText(RoleUser, "Fix the failing test."),
				breakpointText(RoleAssistant, "Done."),
				breakpointText(RoleDeveloper, "The user is away."),
				breakpointText(RoleUser, "Now the docs."),
				breakpointText(RoleDeveloper, "Keep it short."),
			},
			[]string{"system[1]", "message[0].content[0]", "message[3].content[0]"},
		},
		{
			"a prefilled answer marks the prompt before it",
			[]Message{
				breakpointText(RoleUser, "Name a color."),
				breakpointText(RoleAssistant, "The color is"),
			},
			[]string{"system[1]", "message[0].content[0]", "message[1].content[0]"},
		},
	} {
		t.Run(check.name, func(t *testing.T) {
			marked, placed := PlaceCacheBreakpoints(breakpointRequest(check.messages...), breakpointDirective)
			got := breakpointMarks(marked)
			slices.Sort(got)
			want := slices.Clone(check.want)
			slices.Sort(want)
			if !reflect.DeepEqual(got, want) || placed != len(check.want) {
				t.Fatalf("breakpoints = %v (%d placed), want %v", got, placed, want)
			}
			if placed > 4 {
				t.Fatalf("%d breakpoints, more than Anthropic takes", placed)
			}
		})
	}
}

func TestPlaceCacheBreakpointsMarksOnlyBlocksThatTakeThem(t *testing.T) {
	request := breakpointRequest(
		breakpointText(RoleUser, "Fix the failing test."),
		Message{Role: RoleAssistant, Content: []Content{
			{Kind: ContentText, Text: "Reading it."},
			{Kind: ContentReasoning, Text: "think", Signature: "sig"},
		}},
		Message{Role: RoleUser, Content: []Content{
			{Kind: ContentImage, MediaType: "image/png", Data: "iVBORw0KGgo="},
			{Kind: ContentText, Text: "  \n"},
			{Kind: ContentRefusal, Text: "no"},
		}},
	)
	request.Instructions[0].Content = append(request.Instructions[0].Content, Content{Kind: ContentText, Text: " "})

	marked, placed := PlaceCacheBreakpoints(request, breakpointDirective)
	want := []string{"system[1]", "message[0].content[0]", "message[2].content[0]"}
	if got := breakpointMarks(marked); !reflect.DeepEqual(got, want) || placed != 3 {
		t.Fatalf("breakpoints = %v (%d placed), want %v", got, placed, want)
	}
}

func TestPlaceCacheBreakpointsWithoutSystemMarksTheLastTool(t *testing.T) {
	request := breakpointRequest(breakpointText(RoleUser, "Fix the failing test."))
	request.Instructions = nil

	marked, placed := PlaceCacheBreakpoints(request, breakpointDirective)
	want := []string{"tool[1]", "message[0].content[0]"}
	if got := breakpointMarks(marked); !reflect.DeepEqual(got, want) || placed != 2 {
		t.Fatalf("breakpoints = %v (%d placed), want %v", got, placed, want)
	}

	request.Tools = nil
	marked, placed = PlaceCacheBreakpoints(request, breakpointDirective)
	if got := breakpointMarks(marked); !reflect.DeepEqual(got, []string{"message[0].content[0]"}) || placed != 1 {
		t.Fatalf("breakpoints without a prefix = %v (%d placed)", got, placed)
	}
}

// Messages answers 400 to a breakpoint on a tool that waits to be named, and a
// tool that a message defines isn't among those the prefix begins with.
func TestPlaceCacheBreakpointsPassesOverToolsThatCannotCarryOne(t *testing.T) {
	request := breakpointRequest(breakpointText(RoleUser, "Fix the failing test."))
	request.Instructions = nil
	request.ToolChanges = &ToolChanges{Declared: request.Tools}
	request.Tools = append(slices.Clone(request.Tools), Tool{Name: "defined later"})
	request.Tools[1].DeferLoading = true

	marked, placed := PlaceCacheBreakpoints(request, breakpointDirective)
	want := []string{"tool[0]", "message[0].content[0]"}
	if got := breakpointMarks(marked); !reflect.DeepEqual(got, want) || placed != 2 {
		t.Fatalf("breakpoints = %v (%d placed), want %v", got, placed, want)
	}
}

func TestPlaceCacheBreakpointsLeavesTheClientsOwn(t *testing.T) {
	for _, mark := range []func(*Request){
		func(request *Request) { request.Tools[0].Cache = &CacheDirective{Type: "ephemeral"} },
		func(request *Request) { request.Instructions[0].Content[0].Cache = &CacheDirective{Type: "ephemeral"} },
		func(request *Request) { request.Messages[0].Content[0].Cache = &CacheDirective{Type: "ephemeral"} },
		func(request *Request) {
			request.Messages[2].Content[0].ToolResult.Content[0].Cache = &CacheDirective{Type: "ephemeral"}
		},
	} {
		request := breakpointRequest(breakpointText(RoleUser, "Fix the failing test."), breakpointCalls("a"), breakpointResult("a"))
		mark(&request)
		before := breakpointMarks(request)

		marked, placed := PlaceCacheBreakpoints(request, breakpointDirective)
		if placed != 0 || !reflect.DeepEqual(breakpointMarks(marked), before) {
			t.Fatalf("client's %v became %v (%d placed)", before, breakpointMarks(marked), placed)
		}
	}
}

func TestPlaceCacheBreakpointsLeavesTheRequestItWasGiven(t *testing.T) {
	request := breakpointRequest(
		breakpointText(RoleUser, "Fix the failing test."),
		breakpointCalls("a"),
		breakpointResult("a"),
	)

	marked, placed := PlaceCacheBreakpoints(request, CacheDirective{Type: "ephemeral", TTL: "1h"})
	if placed != 3 {
		t.Fatalf("placed %d breakpoints, want 3", placed)
	}
	if marks := breakpointMarks(request); len(marks) != 0 {
		t.Fatalf("the original request was marked: %v", marks)
	}
	if marked.Generation != request.Generation {
		t.Fatalf("generation = %d, want the caller to change it", marked.Generation)
	}
	seen := map[*CacheDirective]bool{}
	for _, directive := range []*CacheDirective{
		marked.Instructions[0].Content[1].Cache, marked.Messages[0].Content[0].Cache, marked.Messages[2].Content[0].Cache,
	} {
		if directive == nil || *directive != (CacheDirective{Type: "ephemeral", TTL: "1h"}) || seen[directive] {
			t.Fatalf("breakpoint = %#v, want its own ephemeral 1h directive", directive)
		}
		seen[directive] = true
	}
}

func TestPlaceCacheBreakpointsWithNothingToMark(t *testing.T) {
	request := Request{Messages: []Message{{Role: RoleAssistant, Content: []Content{{Kind: ContentReasoning, Text: "think"}}}}}
	if marked, placed := PlaceCacheBreakpoints(request, breakpointDirective); placed != 0 || len(breakpointMarks(marked)) != 0 {
		t.Fatalf("placed %d: %v", placed, breakpointMarks(marked))
	}
}
