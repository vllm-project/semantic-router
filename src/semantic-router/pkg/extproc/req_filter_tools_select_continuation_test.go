package extproc

import (
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func toolCall(id string) llmprotocol.Content {
	return llmprotocol.Content{Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{ID: id, Name: "lookup"}}
}

func toolText(id, text string) llmprotocol.Message {
	return llmprotocol.Message{
		Role: llmprotocol.RoleTool,
		Content: []llmprotocol.Content{{
			Kind:       llmprotocol.ContentToolResult,
			ToolResult: &llmprotocol.ToolResult{CallID: id, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: text}}},
		}},
	}
}

func TestContinuationToolResultsKeepsThisTurnsResults(t *testing.T) {
	messages := []llmprotocol.Message{
		{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "start"}}},
		{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{toolCall("call_1")}},
		toolText("call_1", "earlier output"),
		{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "again"}}},
		{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{toolCall("call_2")}},
		toolText("call_2", "second output"),
		toolText("call_3", "third output"),
	}
	if got, want := continuationToolResults(messages, toolContinuationLimit), "second output\n\nthird output"; got != want {
		t.Fatalf("continuationToolResults = %q, want %q", got, want)
	}
}

// A turn that does not end in tool results carries none: an earlier call's
// output is history, not the question.
func TestContinuationToolResultsNeedsTrailingResults(t *testing.T) {
	messages := []llmprotocol.Message{
		{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "look it up"}}},
		{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{toolCall("call_1")}},
		toolText("call_1", "stale output"),
		{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "done"}}},
		{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "next question"}}},
	}
	if got := continuationToolResults(messages, toolContinuationLimit); got != "" {
		t.Fatalf("continuationToolResults = %q, want no results", got)
	}
}

// The cap cuts on a rune boundary, not inside one.
func TestContinuationToolResultsCutsOnARuneBoundary(t *testing.T) {
	messages := []llmprotocol.Message{toolText("call_1", strings.Repeat("é", 10))}
	got := continuationToolResults(messages, 5)
	if !utf8.ValidString(got) {
		t.Fatalf("continuationToolResults split a rune: %q", got)
	}
	if len(got) != 4 {
		t.Fatalf("continuationToolResults length = %d, want 4", len(got))
	}
}

func TestContinuationToolResultsStopsAtTheLimit(t *testing.T) {
	messages := []llmprotocol.Message{
		{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{toolCall("call_1")}},
		toolText("call_1", strings.Repeat("a", 100)),
		toolText("call_2", strings.Repeat("b", 100)),
	}
	got := continuationToolResults(messages, 40)
	if len(got) != 40 {
		t.Fatalf("continuationToolResults length = %d, want 40", len(got))
	}
	if strings.Contains(got, "b") {
		t.Fatalf("continuationToolResults read past the limit: %q", got)
	}
}

func TestContinuationToolResultsCountsSeparatorInBudget(t *testing.T) {
	tests := []struct {
		name     string
		messages []llmprotocol.Message
		wantLen  int
		want     string
	}{
		{
			name: "exact fit with separator",
			messages: []llmprotocol.Message{
				toolText("call_1", strings.Repeat("a", 4096)),
				toolText("call_2", strings.Repeat("b", 4094)),
			},
			wantLen: toolContinuationLimit,
			want:    strings.Repeat("a", 4096) + "\n\n" + strings.Repeat("b", 4094),
		},
		{
			name: "overflow trims second result to keep separator within budget",
			messages: []llmprotocol.Message{
				toolText("call_1", strings.Repeat("a", 4096)),
				toolText("call_2", strings.Repeat("b", 4096)),
			},
			wantLen: toolContinuationLimit,
			want:    strings.Repeat("a", 4096) + "\n\n" + strings.Repeat("b", 4094),
		},
		{
			name: "no room for separator skips trailing rune",
			messages: []llmprotocol.Message{
				toolText("call_1", strings.Repeat("a", toolContinuationLimit-1)),
				toolText("call_2", "界"),
			},
			wantLen: toolContinuationLimit - 1,
			want:    strings.Repeat("a", toolContinuationLimit-1),
		},
		{
			name: "one byte left after separator cannot fit multi-byte rune",
			messages: []llmprotocol.Message{
				toolText("call_1", strings.Repeat("a", toolContinuationLimit-3)),
				toolText("call_2", "界"),
			},
			wantLen: toolContinuationLimit - 3,
			want:    strings.Repeat("a", toolContinuationLimit-3),
		},
		{
			name: "one byte left after separator fits single-byte rune before multi-byte rune",
			messages: []llmprotocol.Message{
				toolText("call_1", strings.Repeat("a", toolContinuationLimit-3)),
				toolText("call_2", "b界"),
			},
			wantLen: toolContinuationLimit,
			want:    strings.Repeat("a", toolContinuationLimit-3) + "\n\nb",
		},
		{
			name: "exact multi-byte rune fit after separator",
			messages: []llmprotocol.Message{
				toolText("call_1", strings.Repeat("a", toolContinuationLimit-5)),
				toolText("call_2", "界"),
			},
			wantLen: toolContinuationLimit,
			want:    strings.Repeat("a", toolContinuationLimit-5) + "\n\n界",
		},
		{
			name: "trimmed prefix containing only whitespace emits no separator",
			messages: []llmprotocol.Message{
				toolText("call_1", strings.Repeat("a", toolContinuationLimit-3)),
				toolText("call_2", "   after"),
			},
			wantLen: toolContinuationLimit - 3,
			want:    strings.Repeat("a", toolContinuationLimit-3),
		},
		{
			name: "preserves order across three parallel results",
			messages: []llmprotocol.Message{
				toolText("call_1", "first"),
				toolText("call_2", "second"),
				toolText("call_3", "third"),
			},
			wantLen: len("first\n\nsecond\n\nthird"),
			want:    "first\n\nsecond\n\nthird",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := continuationToolResults(tc.messages, toolContinuationLimit)
			if !utf8.ValidString(got) {
				t.Fatalf("continuationToolResults produced invalid UTF-8: %q", got)
			}
			if len(got) > toolContinuationLimit {
				t.Fatalf("continuationToolResults length = %d, exceeds limit %d", len(got), toolContinuationLimit)
			}
			if len(got) != tc.wantLen {
				t.Fatalf("continuationToolResults length = %d, want %d", len(got), tc.wantLen)
			}
			if got != tc.want {
				t.Fatalf("continuationToolResults mismatch (got len %d, want len %d)", len(got), len(tc.want))
			}
		})
	}
}
