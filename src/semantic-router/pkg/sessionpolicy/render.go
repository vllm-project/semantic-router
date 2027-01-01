package sessionpolicy

import (
	"fmt"
	"slices"
	"strings"
	"unicode/utf8"
)

// summaryEarlierTasks is how many earlier tasks a summary lists.
const summaryEarlierTasks = 3

// Summary is the memory's lines for the decision model's questions about the
// current instruction: the open task and up to three earlier ones, most
// recent first and numbered 1 to 3, each with its labels and the first sentence of its opening
// instruction when Resolve found it (at most excerptBytes of it). The lines
// are rendered for one call and never stored. A memory with no task yet has
// none.
func (m *Memory) Summary(openers map[int]string, excerptBytes int) string {
	if excerptBytes <= 0 {
		excerptBytes = DefaultExcerptBytes
	}
	open := m.openSegment()
	if open == nil {
		return ""
	}
	var lines []string
	lines = append(lines, fmt.Sprintf("Active task (%s): %s", plural(m.instructionsOn(open.ID), "instruction"), m.labels(open)))
	lines = append(lines, "  "+opening(openers, open.ID, excerptBytes))
	if outcome := m.lastOutcome(open.ID); outcome != "" {
		lines = append(lines, "  last outcome: "+outcome)
	}
	// The earlier tasks are numbered by their place in the list, as the
	// continuity answers returns:1 to returns:3 name them.
	if earlier := m.earlierTasks(); len(earlier) > 0 {
		lines = append(lines, "Earlier tasks:")
		for position, segment := range earlier {
			lines = append(lines, fmt.Sprintf("  [%d] %s; %s", position+1, m.labels(segment), opening(openers, segment.ID, excerptBytes)))
		}
	}
	return strings.Join(lines, "\n")
}

func (m *Memory) labels(segment *Segment) string {
	parts := []string{}
	if segment.Decision != "" {
		parts = append(parts, "decision="+segment.Decision)
	}
	if segment.Role != "" {
		parts = append(parts, "role="+segment.Role)
	}
	if segment.LastModel != "" {
		parts = append(parts, "model="+segment.LastModel)
	}
	if len(parts) == 0 {
		return "no labels"
	}
	return strings.Join(parts, " ")
}

func opening(openers map[int]string, id, excerptBytes int) string {
	if text, ok := openers[id]; ok {
		return fmt.Sprintf("opened with: %q", firstSentence(text, excerptBytes))
	}
	return "its opening instruction is no longer in the conversation"
}

// lastOutcome describes how the segment's last instruction went: before the
// current instruction is recorded, the one it replies to, so far.
func (m *Memory) lastOutcome(id int) string {
	for index := len(m.Records) - 1; index >= 0; index-- {
		record := m.Records[index]
		if record.Segment != id {
			continue
		}
		outcome := record.Outcome
		var parts []string
		if outcome.ToolResults > 0 {
			parts = append(parts, fmt.Sprintf("%d of %s failed", outcome.ToolFailures, plural(outcome.ToolResults, "tool result")))
		}
		switch outcome.Test {
		case TestFail:
			parts = append(parts, "tests fail")
		case TestPass:
			parts = append(parts, "tests pass")
		}
		if outcome.Interrupted {
			parts = append(parts, "the user interrupted it")
		}
		if outcome.Retried {
			parts = append(parts, "the user sent it again")
		}
		if outcome.Feedback != "" {
			parts = append(parts, "feedback "+outcome.Feedback)
		}
		return strings.Join(parts, "; ")
	}
	return ""
}

func (m *Memory) instructionsOn(id int) int {
	count := 0
	for _, record := range m.Records {
		if record.Segment == id {
			count++
		}
	}
	return max(count, 1)
}

func (m *Memory) closedByRecency() []*Segment {
	var closed []*Segment
	for index := range m.Segments {
		if !m.Segments[index].Open {
			closed = append(closed, &m.Segments[index])
		}
	}
	slices.SortFunc(closed, func(a, b *Segment) int { return b.Last - a.Last })
	return closed
}

func plural(count int, noun string) string {
	if count == 1 {
		return "1 " + noun
	}
	return fmt.Sprintf("%d %ss", count, noun)
}

// firstSentence is text up to the end of its first sentence or line, at most
// limit bytes, cut on a rune boundary.
func firstSentence(text string, limit int) string {
	text = strings.TrimSpace(text)
	for index, r := range text {
		if r == '\n' || ((r == '.' || r == '?' || r == '!') && (index+1 == len(text) || text[index+1] == ' ')) || r == '。' || r == '？' || r == '！' {
			end := index
			if r != '\n' {
				end += utf8.RuneLen(r)
			}
			text = text[:end]
			break
		}
	}
	if len(text) <= limit {
		return text
	}
	cut := limit
	for cut > 0 && !utf8.RuneStart(text[cut]) {
		cut--
	}
	return text[:cut] + "…"
}
