package extproc

import (
	"regexp"
	"slices"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/looper"
)

// claudeCodeQueuedUserNote starts the note Claude Code closes a reminder with
// when the reminder delivers a message the user sent while the agent worked.
const claudeCodeQueuedUserNote = "\n\nThis is how Claude Code surfaces messages the user sends mid-turn"

// claudeCodeReminderTag closes a Claude Code system reminder that ends a text.
const claudeCodeReminderTag = `</system-reminder(?: id="[0-9a-f]{16,32}")?>$`

var (
	claudeCodeReminderClosing = regexp.MustCompile(`^` + claudeCodeReminderTag)
	// claudeCodeQueuedUserOpening opens a reminder that delivers a message.
	claudeCodeQueuedUserOpening = regexp.MustCompile(`^` + claudeCodeQueuedUserMessage.String())
	// claudeCodeQueuedUserWords is the whole reminder that delivers a message.
	// It captures the user's words, without the note.
	claudeCodeQueuedUserWords = regexp.MustCompile(`(?s)^` + claudeCodeQueuedUserMessage.String() +
		`(.*?)(?:` + claudeCodeQueuedUserNote + `[^<]*)?` + claudeCodeReminderTag)
)

// ownUserMessages returns messages as routing reads them: what the user wrote
// is a user message of its own after the tool results it came with, not part
// of them. Claude Code delivers a message the user sent while the agent worked
// at the end of the last tool result, where it stays for the rest of the
// conversation, or, when it has a picture, beside the tool results. What the
// user writes after interrupting a tool call comes beside that call's result.
// Only routing reads this view: the request keeps the messages as the client
// sent them.
func ownUserMessages(messages []llmprotocol.Message) []llmprotocol.Message {
	view, queued := make([]llmprotocol.Message, 0, len(messages)), []llmprotocol.Content(nil)
	take := func() {
		if len(queued) > 0 {
			view, queued = append(view, llmprotocol.Message{Role: llmprotocol.RoleUser, Content: queued}), nil
		}
	}
	for _, message := range messages {
		message = ownBesideToolResults(message)
		if message.Role != llmprotocol.RoleTool && !message.WithToolResults {
			take()
		}
		view, queued = append(view, message), append(queued, queuedInToolResults(message)...)
	}
	take()
	return view
}

// queuedInToolResults is what the user sent while the agent worked that
// message's tool results end with, a text for each message, in order. A
// workflow's tool result goes back to its workflow whole, with the message in
// it.
func queuedInToolResults(message llmprotocol.Message) []llmprotocol.Content {
	var queued []llmprotocol.Content
	for _, content := range message.Content {
		if content.Kind != llmprotocol.ContentToolResult || content.ToolResult == nil ||
			looper.IsWorkflowToolCallID(content.ToolResult.CallID) {
			continue
		}
		for _, part := range content.ToolResult.Content {
			if part.Kind != llmprotocol.ContentText {
				continue
			}
			for _, words := range queuedAtEnd(part.Text) {
				queued = append(queued, llmprotocol.Content{Kind: llmprotocol.ContentText, Text: words})
			}
		}
	}
	return queued
}

// queuedAtEnd are the user's words in the reminders text ends with, in order.
// Claude Code adds its reminders after the tool's output, each on lines of its
// own, so a copy of one inside the output is the tool's text and a tag the
// user's words quote is the user's.
func queuedAtEnd(text string) []string {
	var queued []string
	for {
		text = strings.TrimSpace(text)
		start := lastReminder(text)
		if start < 0 {
			break
		}
		if words := queuedUserWords(text[start:]); words != "" {
			queued = append(queued, words)
		}
		text = text[:start]
	}
	slices.Reverse(queued)
	return queued
}

// lastReminder is where the reminder that ends text opens, -1 when none does.
// When it delivers a message, the openings after its own are words of the
// user, who may quote an opening or a whole reminder on lines of their own. So
// this goes back over them until a note, which closes another message, comes
// between two. It walks back from the end and reads no further than that, so
// reading every reminder a text ends with takes time linear in the text.
func lastReminder(text string) int {
	closing := strings.LastIndexByte(text, '<')
	if closing < 0 || !claudeCodeReminderClosing.MatchString(text[closing:]) {
		return -1
	}
	// Nothing in the note opens a tag, so it is all that follows the last one.
	note := strings.LastIndexByte(text[:closing], '<') + 1
	delivers := strings.Contains(text[note:closing], claudeCodeQueuedUserNote)
	start := -1
	for opening := closing; ; {
		opening = strings.LastIndex(text[:opening], "<system-reminder")
		switch {
		case opening < 0:
			return start
		case opening > 0 && text[opening-1] != '\n':
		case !delivers:
			return opening
		case !claudeCodeQueuedUserOpening.MatchString(text[opening:]):
		case start >= 0 && strings.Contains(text[opening:start], claudeCodeQueuedUserNote):
			return start
		default:
			start = opening
		}
	}
}

// ownBesideToolResults returns a user message that came beside tool results as
// the user's own when it has the user's words after an interrupt marker, or
// delivers a message the user sent while the agent worked, whose words take
// the place of the text that delivers them. It returns any other message as it
// is.
func ownBesideToolResults(message llmprotocol.Message) llmprotocol.Message {
	if message.Role != llmprotocol.RoleUser || !message.WithToolResults {
		return message
	}
	own, interrupted := message, false
	for index, content := range message.Content {
		if content.Kind != llmprotocol.ContentText {
			continue
		}
		interrupted = interrupted || classification.HasInterruptMarker(content.Text)
		words := queuedUserWords(strings.TrimSpace(content.Text))
		if words == "" {
			continue
		}
		if own.WithToolResults {
			own.WithToolResults, own.Content = false, slices.Clone(message.Content)
		}
		own.Content[index].Text = words
	}
	if interrupted && userMessageTurnKind(message, turnAuthors{}) == headers.TurnKindInstruction {
		own.WithToolResults = false
	}
	return own
}

// queuedUserWords are the user's words in the reminder that delivers a message
// sent while the agent worked, empty for any other text.
func queuedUserWords(reminder string) string {
	match := claudeCodeQueuedUserWords.FindStringSubmatch(reminder)
	if match == nil {
		return ""
	}
	return strings.TrimSpace(match[1])
}
