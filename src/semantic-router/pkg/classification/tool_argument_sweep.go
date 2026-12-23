package classification

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"maps"
	"slices"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// toolArgumentSweep counts changes after the first call. It only sees the
// completed serial suffix of this instruction. Keep operation identity exact
// for failure recovery: varying one argument is not a retry of the same call.
func toolArgumentSweep(calls []*completedCall) int {
	if len(calls) < 2 {
		return 0
	}
	last := calls[len(calls)-1]
	if last.operation == calls[len(calls)-2].operation {
		return 0
	}
	var reference []argumentPart
	var seen map[string]bool
	slot := -1
	for i := len(calls) - 2; i >= 0; i-- {
		item := calls[i]
		if item.batch+2 != calls[i+1].batch || !sameSweepFeedback(item, last) {
			break
		}
		if reference == nil {
			reference = sweepParts(last)
			if len(reference) == 0 {
				return 0
			}
		}
		other := sweepParts(item)
		diff := changedArgument(reference, other)
		if diff < 0 || (slot >= 0 && diff != slot) {
			break
		}
		if slot < 0 {
			slot = diff
			seen = map[string]bool{reference[slot].value: true}
		}
		if seen[other[slot].value] {
			break
		}
		seen[other[slot].value] = true
	}
	return max(0, len(seen)-1)
}

func sameSweepFeedback(a, b *completedCall) bool {
	return a.outputKey == b.outputKey && sameToolStatus(a, b)
}

func sameToolStatus(a, b *completedCall) bool {
	x, y := a.result.IsError, b.result.IsError
	return a.call.Name == b.call.Name &&
		a.call.Namespace == b.call.Namespace && a.call.Kind == b.call.Kind &&
		a.result.Kind == b.result.Kind && (x == y || (x != nil && y != nil && *x == *y))
}

// ArgumentSweepLink identifies overlapping pairs for suppression only. A
// rewritten prefix can retain the last dispatch even when its batch digest
// changes. Never use this link to start or extend a hold, or to add counts.
func ArgumentSweepLink(history []llmprotocol.Message, turn int) (previous, current string) {
	return toolPatternLink(history, turn, true)
}

// PatternLink carries suppression only while a complete observation supports
// the same pattern. Never reconstruct a count or reuse an old model here.
func (e *ToolEvidence) PatternLink(history []llmprotocol.Message, turn int, source string) (previous, current string) {
	switch source {
	case "tool_argument_sweep":
		return ArgumentSweepLink(history, turn)
	case "tool_feedback_plateau":
		if e.progress.ToolFeedbackPlateau > 0 {
			return toolPatternLink(history, turn, false)
		}
	case "tool_result_cycle":
		if e.progress.ToolResultCycle > 0 {
			return toolPatternLink(history, turn, false)
		}
	case "tool_operation_cycle":
		if e.progress.ToolOperationCycle > 0 {
			return toolPatternLink(history, turn, false)
		}
	case "tool_revisit_run":
		if e.progress.ToolRevisitRun > 0 {
			return toolPatternLink(history, turn, false)
		}
	}
	return "", ""
}

func toolPatternLink(history []llmprotocol.Message, turn int, sweep bool) (previous, current string) {
	instruction := currentToolTurn(history)
	if len(instruction) == 0 || !plainUserText(instruction[0]) {
		return "", ""
	}
	var pair [2]completedCall
	for i := range pair {
		if len(history) > 0 && plainUserText(history[len(history)-1]) {
			history = history[:len(history)-1]
		}
		if len(history) < 2 {
			return "", ""
		}
		call, result := serialToolPair(history[len(history)-2], history[len(history)-1])
		if call == nil || runsInBackground(call.Arguments) {
			return "", ""
		}
		text, partial := visibleToolResult(result)
		if partial || strings.TrimSpace(text) == "" {
			return "", ""
		}
		pair[i] = completedCall{call: call, result: result, outputKey: sha256.Sum256([]byte(text))}
		history = history[:len(history)-2]
	}
	last, prior := &pair[0], &pair[1]
	if last.call.ID == prior.call.ID {
		return "", ""
	}
	slot := -1
	if sweep {
		slot = changedArgument(sweepParts(last), sweepParts(prior))
		if slot < 0 || !sameSweepFeedback(last, prior) {
			return "", ""
		}
	}
	key := func(c *completedCall) string {
		h := sha256.New()
		if json.NewEncoder(h).Encode([]any{turn, instruction[0], slot, c.call, c.result}) != nil {
			return ""
		}
		return hex.EncodeToString(h.Sum(nil))
	}
	return key(prior), key(last)
}

// Structural markers keep field boundaries, scalar types and array positions
// separate. Split text on whitespace only, without interpreting a tool's DSL.
type argumentPart struct {
	kind, value string
}

func sweepParts(item *completedCall) []argumentPart {
	args := structuredToolArguments(item.call)
	if args == nil {
		return nil
	}
	return appendArgumentParts(nil, args)
}

func appendArgumentParts(parts []argumentPart, v any) []argumentPart {
	switch x := v.(type) {
	case map[string]any:
		parts = append(parts, argumentPart{kind: "{"})
		for _, k := range slices.Sorted(maps.Keys(x)) {
			parts = append(parts, argumentPart{"key", k})
			parts = appendArgumentParts(parts, x[k])
		}
		return append(parts, argumentPart{kind: "}"})
	case []any:
		parts = append(parts, argumentPart{kind: "["})
		for _, elem := range x {
			parts = appendArgumentParts(parts, elem)
		}
		return append(parts, argumentPart{kind: "]"})
	case string:
		for _, word := range strings.Fields(x) {
			parts = append(parts, argumentPart{"word", word})
		}
		return append(parts, argumentPart{kind: "end"})
	case json.Number:
		return append(parts, argumentPart{"number", x.String()})
	case bool:
		if x {
			return append(parts, argumentPart{kind: "true"})
		}
		return append(parts, argumentPart{kind: "false"})
	default:
		return append(parts, argumentPart{kind: "null"})
	}
}

// Require a fixed operand as well as exactly one varying value. A list of
// unrelated single identifiers with identical acknowledgments is insufficient.
func changedArgument(a, b []argumentPart) int {
	if len(a) != len(b) {
		return -1
	}
	diff, fixed := -1, false
	for i, part := range a {
		if part.kind != b[i].kind {
			return -1
		}
		if part.kind != "word" && part.kind != "number" {
			if part != b[i] {
				return -1
			}
			continue
		}
		if part.value == b[i].value {
			fixed = true
		} else if diff >= 0 {
			return -1
		} else {
			diff = i
		}
	}
	if !fixed {
		return -1
	}
	return diff
}
