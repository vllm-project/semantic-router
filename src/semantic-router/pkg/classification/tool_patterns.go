package classification

import (
	"crypto/sha256"
	"reflect"
	"strings"
	"unicode"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// Pattern counts are advisory. They never feed operation identity, failure
// matching or the strict comparison used to decide whether a repair worked.
const maxPatternCalls = 64

// Use only the complete serial suffix of this instruction. Require adjacent
// assistant/result pairs, including at the edges of parallel batches.
func (p *ToolProgress) projectPatterns(calls []*completedCall) {
	for i := len(calls) - 1; i > 0; i-- {
		if len(calls)-i == maxPatternCalls || calls[i-1].batch+2 != calls[i].batch {
			calls = calls[i:]
			break
		}
	}
	p.ToolResultCycle = repeatedCycle(calls, false)
	// A recovery starts a fresh observation. Repeating an already
	// successful check is not itself a transition.
	start := len(calls)
	for start > 0 && !calls[start-1].recovered {
		start--
	}
	p.ToolOperationCycle = repeatedCycle(calls[start:], true)
	p.ToolRevisitRun = toolRevisitRun(calls)
	for i := len(calls) - 1; i > 0; i-- {
		if !plateauPair(calls[i-1], calls[i]) {
			break
		}
		p.ToolFeedbackPlateau++
	}
}

// Count consecutive switches back to known operations with unchanged
// results, even if their order varies. Compare only the last result per
// operation. A change of state invalidates older observations. New work
// breaks the streak, and adjacent duplicates have their own source.
func toolRevisitRun(calls []*completedCall) int {
	if len(calls) < 3 {
		return 0
	}
	last := make(map[[sha256.Size]byte][sha256.Size]byte)
	run := 0
	for i, item := range calls {
		if madeToolProgress(item) {
			clear(last)
			run = 0
			continue
		}
		previous, known := last[item.operation]
		if known && previous != item.resultKey {
			clear(last)
		}
		if known && previous == item.resultKey && item.operation != calls[i-1].operation {
			run++
		} else {
			run = 0
		}
		last[item.operation] = item.resultKey
	}
	return run
}

func madeToolProgress(item *completedCall) bool {
	return item.recovered || item.view.Outcome == "verified" || item.view.Outcome == "partial_verification"
}

// Count one at the second complete copy of a non-constant sequence, then
// one per additional matching step. A single revisit (A B A) is not a cycle.
// The operation variant needs at least one changed result so an identical
// cycle cannot independently trigger both sources.
func repeatedCycle(calls []*completedCall, operations bool) int {
	n := len(calls)
	for period := 2; period <= n/2; period++ {
		i, distinct := n-1, false
		changed := false
		for i >= period {
			a, b := calls[i], calls[i-period]
			if operations {
				if a.operation != b.operation || !sameToolStatus(a, b) || a.view.Outcome != b.view.Outcome || a.failed != b.failed {
					break
				}
			} else if a.resultKey != b.resultKey {
				break
			}
			changed = changed || a.resultKey != b.resultKey
			distinct = distinct || calls[i].operation != calls[n-1].operation
			i--
		}
		if matched := n - 1 - i; distinct && matched >= period && (!operations || changed) {
			return matched - period + 1
		}
	}
	return 0
}

func plateauPair(a, b *completedCall) bool {
	if !sameToolStatus(a, b) || madeToolProgress(a) || madeToolProgress(b) || a.failed != b.failed {
		return false
	}
	if a.outputKey == b.outputKey {
		// Exact retries and one-slot sweeps already have dedicated sources.
		return a.operation != b.operation && relatedArguments(a, b)
	}
	// Never compare truncated display strings. Changes in a measurement,
	// status word or numeric counter should break the run.
	if a.operation != b.operation {
		return false
	}
	x, _ := visibleToolResult(a.result)
	y, _ := visibleToolResult(b.result)
	return len(x) <= 8192 && len(y) <= 8192 && isolatedTokenChange(x, y)
}

// Compare argument structure, without interpreting the tool's language.
// Allow coordinated substitutions or insertions into an existing sequence.
// Requiring a stable majority excludes unrelated calls with a shared schema.
func relatedArguments(a, b *completedCall) bool {
	if len(a.call.Arguments) > 8192 || len(b.call.Arguments) > 8192 {
		return false
	}
	before, after := sweepParts(a), sweepParts(b)
	if len(before) == 0 || len(after) < len(before) {
		return false
	}
	fixed, edits, i := 0, 0, 0
	for _, part := range after {
		if i < len(before) && before[i] == part {
			if part.kind == "word" || part.kind == "number" {
				fixed++
			}
			i++
			continue
		}
		if part.kind != "word" && part.kind != "number" {
			return false
		}
		if len(before) == len(after) {
			if part.kind != before[i].kind {
				return false
			}
			i++
		}
		edits++
	}
	if i != len(before) || fixed < 3 || fixed < 2*edits {
		return false
	}
	if len(after) > len(before) {
		return edits > 0
	}
	// Different targets often emit the same multi-line diagnostics while
	// doing useful work. Only count substitutions with a terse response.
	text, _ := visibleToolResult(b.result)
	return edits >= 2 && len(strings.Fields(text)) <= 2
}

func isolatedTokenChange(a, b string) bool {
	left, right := strings.Fields(a), strings.Fields(b)
	if len(left) < 8 || len(left) != len(right) {
		return false
	}
	changed := false
	for i, word := range left {
		if word == right[i] {
			continue
		}
		if changed || len(word) != len(right[i]) || len(word) < 8 {
			return false
		}
		x, y := tokenTransitions(word), tokenTransitions(right[i])
		if min(x, y) < 2 || max(x, y) < 3 {
			return false
		}
		changed = true
	}
	return changed
}

// Interleaved digits and letters distinguish opaque identifiers from
// decimal counters with a label, unit or punctuation.
func tokenTransitions(s string) int {
	s = strings.TrimFunc(s, func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) })
	changes, digit := 0, false
	for i, r := range s {
		if !unicode.IsLetter(r) && !unicode.IsDigit(r) {
			return 0
		}
		next := unicode.IsDigit(r)
		if i > 0 && digit != next {
			changes++
		}
		digit = next
	}
	return changes
}

// A fresh low-variation retry can corroborate earlier copies of the same
// instruction and sequence. Compare the entire block, including the boundary,
// with distinct dispatch IDs. Never carry earlier failures or windows over.
func (p *ToolProgress) corroboratePlateau(history, turn []llmprotocol.Message, calls []*completedCall) {
	n := len(calls)
	if p.ToolFeedbackPlateau == 0 || n < 2 || n > maxPatternCalls/2 || len(turn) != 1+2*n ||
		!plainUserText(turn[0]) || calls[n-1].operation != calls[n-2].operation {
		return
	}
	seen := make(map[string]bool)
	for i, item := range calls {
		if c, _ := serialToolPair(turn[2*i+1], turn[2*i+2]); c == nil || runsInBackground(c.Arguments) {
			return
		}
		seen[item.call.ID] = true
	}
	for end, checked := len(history)-len(turn), n; end >= len(turn) && checked+n <= maxPatternCalls; {
		start := end - 1
		for start >= 2 && !plainUserText(history[start]) && checked < maxPatternCalls {
			start -= 2
			checked++
		}
		prev := history[start:end]
		if len(prev) < len(turn) || !reflect.DeepEqual(turn[0], prev[0]) {
			return
		}
		// A prior run may have repeated the final operation more often.
		// Do not skip a differing action anywhere before the boundary.
		for i := 0; i < len(prev)/2; i++ {
			item := calls[min(i, n-1)]
			call, result := serialToolPair(prev[i*2+1], prev[i*2+2])
			if call == nil || seen[call.ID] || describeToolCall(call).operation != item.operation {
				return
			}
			seen[call.ID] = true
			x, partial := visibleToolResult(result)
			y, _ := visibleToolResult(item.result)
			if partial || !sameToolStatus(item, &completedCall{call: call, result: result}) ||
				(x != y && (len(x) > 8192 || len(y) > 8192 || !isolatedTokenChange(x, y))) {
				return
			}
		}
		p.ToolFeedbackPlateau++
		end = start
	}
}
