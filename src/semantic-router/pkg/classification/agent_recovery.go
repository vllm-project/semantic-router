package classification

import (
	"strings"
	"unicode"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// ToolRecoveryFollowup recognizes a correction that quotes a looping answer.
// A cancellation alone carries no intent. Require a completed tool pair,
// a text-only answer and an immediate text-only reference to a repeated line.
// This uses only the current request, including during offline replay.
func ToolRecoveryFollowup(messages []llmprotocol.Message) bool {
	if len(messages) < 4 {
		return false
	}
	tail := messages[len(messages)-4:]
	reply, followup := tail[2], tail[3]
	if !plainUserText(followup) || len(followup.Content) != 1 ||
		reply.Role != llmprotocol.RoleAssistant || len(reply.Content) != 1 ||
		reply.Content[0].Kind != llmprotocol.ContentText {
		return false
	}
	if call, _ := serialToolPair(tail[0], tail[1]); call == nil {
		return false
	}

	// Bound both the line table and the reference search. Never retain
	// message text in session state or diagnostics.
	const maxAnswerBytes, maxFollowupBytes = 16 << 10, 4 << 10
	answer, note := reply.Content[0].Text, followup.Content[0].Text
	if len(answer) > maxAnswerBytes || len(note) > maxFollowupBytes {
		return false
	}
	counts := make(map[string]int)
	for line := range strings.Lines(answer) {
		line = strings.TrimSpace(line)
		counts[line]++
		if counts[line] == 3 && quotesRepeatedLine(note, line) {
			return true
		}
	}
	return false
}

// A short excerpt may omit the end of a long line. Ignore boilerplate
// separators and short acknowledgments. No language or notice syntax is assumed.
func quotesRepeatedLine(note, line string) bool {
	const minRunes, minLetters = 24, 8
	letters, length := 0, 0
	for i, r := range line {
		if length >= minRunes && letters >= minLetters {
			return strings.Contains(note, line[:i])
		}
		length++
		if unicode.IsLetter(r) || unicode.IsNumber(r) {
			letters++
		}
	}
	return length >= minRunes && letters >= minLetters && strings.Contains(note, line)
}
