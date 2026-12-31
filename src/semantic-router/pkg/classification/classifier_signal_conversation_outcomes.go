package classification

import (
	"regexp"
	"strconv"
	"strings"
	"unicode"
)

// TurnOutcome holds what a conversation says about how the work is going:
// the failed_test_result, interrupted_turn and repeated_instruction facts.
type TurnOutcome struct {
	// FailedTestRuns is TestRunCount.Failed for the request.
	FailedTestRuns int
	// InterruptedTurn is whether the user stopped the assistant since it last
	// spoke, as the harness marks it in the conversation.
	InterruptedTurn bool
	// InstructionRepeats is how many times in a row the current user
	// instruction has been sent again: 1 when it repeats the instruction
	// before it, 2 when that one was a repeat too, up to
	// maxInstructionRepeats.
	InstructionRepeats int
}

// maxInstructionRepeats is how far back a repeated instruction is followed.
const maxInstructionRepeats = 16

// TurnOutcomeScan reads a conversation's TurnOutcome in order. Live routing
// and the classify API feed it the same messages, so both read the same
// facts.
type TurnOutcomeScan struct {
	tests       TestRunCount
	lastTest    TestRunStatus
	interrupted bool
	// instructions are the user instructions read so far, the current one
	// last.
	instructions []string
}

// User reads a user message's text. A message that carries tool results
// continues the current turn; any other starts a new one and, unless it is
// only an interrupt marker, is the new instruction.
func (s *TurnOutcomeScan) User(text string, withToolResults bool) {
	text, interrupted := withoutInterruptMarkers(text)
	s.interrupted = s.interrupted || interrupted
	if withToolResults {
		return
	}
	s.tests, s.lastTest = TestRunCount{}, TestRunUnknown
	if strings.TrimSpace(text) != "" {
		s.instructions = append(s.instructions, text)
	}
}

// Assistant reads an assistant message.
func (s *TurnOutcomeScan) Assistant() {
	s.interrupted = false
}

// ToolResult reads a tool result's text.
func (s *TurnOutcomeScan) ToolResult(text string) {
	status := TestRunStatusOf(text)
	s.tests.Observe(status)
	if status != TestRunUnknown {
		s.lastTest = status
	}
}

// Outcome is the facts of the messages read so far.
func (s *TurnOutcomeScan) Outcome() TurnOutcome {
	return TurnOutcome{
		FailedTestRuns:     s.tests.Failed,
		InterruptedTurn:    s.interrupted,
		InstructionRepeats: s.repeats(),
	}
}

// repeats counts the instructions right before the current one that say the
// same as it.
func (s *TurnOutcomeScan) repeats() int {
	current, count := len(s.instructions)-1, 0
	for index := current - 1; index >= 0 && count < maxInstructionRepeats && SameInstruction(s.instructions[index], s.instructions[current]); index-- {
		count++
	}
	return count
}

// TestRunCount is the failed_test_result fact: the test runs of the current
// user turn whose summary reports a failure, since the last run whose summary
// reports none. Like ToolFailureCount it needs no session state: the client
// resends the history every turn.
type TestRunCount struct {
	Failed int
}

// TestRunStatus is what a tool result's test-runner summary says.
type TestRunStatus int

const (
	// TestRunUnknown is a result that carries no test-runner summary.
	TestRunUnknown TestRunStatus = iota
	TestRunFailed
	TestRunPassed
)

// Observe counts one tool result, in conversation order. A passing run
// clears the count; a result with no summary changes nothing.
func (c *TestRunCount) Observe(status TestRunStatus) {
	switch status {
	case TestRunFailed:
		c.Failed++
	case TestRunPassed:
		c.Failed = 0
	}
}

// testSummaryTailLines bounds how far from the end of a tool result a summary
// is looked for: test runners end their output with it.
const testSummaryTailLines = 40

var (
	// pytest's closing line, framed with "=" or bare under -q:
	// "==== 2 failed, 10 passed in 0.12s ====", "3 passed in 1.01s".
	pytestSummary = regexp.MustCompile(`^(?:=+ )?((?:\d+ [a-z]+)(?:, \d+ [a-z]+)*) in \d+(?:\.\d+)?s(?: \([^)]*\))?(?: =+)?$`)
	pytestCount   = regexp.MustCompile(`(\d+) ([a-z]+)`)
	// Python unittest's result line, after "Ran N tests in Xs".
	unittestRan    = regexp.MustCompile(`^Ran \d+ tests? in \d+(?:\.\d+)?s$`)
	unittestFailed = regexp.MustCompile(`^FAILED \((?:failures|errors)=\d+`)
	unittestOK     = regexp.MustCompile(`^OK(?: \([^)]*\))?$`)
	// go test: a test or package that failed, or a package that passed.
	goFailed = regexp.MustCompile(`^(?:--- FAIL: \S+(?: \(\d+(?:\.\d+)?s\))?|FAIL\s+\S+\s+(?:\d+(?:\.\d+)?s|\[[a-z ]+\]))$`)
	goPassed = regexp.MustCompile(`^ok\s+\S+\s+(?:\d+(?:\.\d+)?s|\(cached\))`)
	// Jest's "Tests:" line and Vitest's "Tests" line.
	jestSummary   = regexp.MustCompile(`^Tests:\s+(.*\d+ total)$`)
	vitestSummary = regexp.MustCompile(`^Tests\s+((?:\d+ [a-z]+(?: \| )?)+)\s*\(\d+\)$`)
	// cargo test.
	cargoSummary = regexp.MustCompile(`^test result: (ok|FAILED)\. \d+ passed; \d+ failed`)
)

// summaryFirstBytes are those that the expressions above can begin with. An agent sends
// every result it has with every step, and few of their lines begin with one.
const summaryFirstBytes = "=0123456789FO-oTt"

// TestRunStatusOf reads the summary a test runner ends its output with:
// pytest, Python's unittest, go test, Jest, Vitest and cargo test. Only a
// summary line in the runner's own format counts, and the last one in the
// result wins, so output that merely mentions failing tests says nothing.
func TestRunStatusOf(text string) TestRunStatus {
	lines := strings.Split(strings.TrimRight(text, "\n"), "\n")
	if len(lines) > testSummaryTailLines {
		lines = lines[len(lines)-testSummaryTailLines:]
	}
	goStatus := TestRunUnknown
	for index := len(lines) - 1; index >= 0; index-- {
		line := strings.TrimSpace(lines[index])
		if line == "" || strings.IndexByte(summaryFirstBytes, line[0]) < 0 {
			continue
		}
		if status := summaryLineStatus(lines, index, line); status != TestRunUnknown {
			return status
		}
		switch {
		case goFailed.MatchString(line):
			return TestRunFailed
		case goPassed.MatchString(line) && goStatus == TestRunUnknown:
			goStatus = TestRunPassed
		}
	}
	return goStatus
}

func summaryLineStatus(lines []string, index int, line string) TestRunStatus {
	if match := pytestSummary.FindStringSubmatch(line); match != nil {
		return countedStatus(match[1])
	}
	if unittestFailed.MatchString(line) && ranLineBefore(lines, index) {
		return TestRunFailed
	}
	if unittestOK.MatchString(line) && ranLineBefore(lines, index) {
		return TestRunPassed
	}
	if match := jestSummary.FindStringSubmatch(line); match != nil {
		return countedStatus(match[1])
	}
	if match := vitestSummary.FindStringSubmatch(line); match != nil {
		return countedStatus(match[1])
	}
	if match := cargoSummary.FindStringSubmatch(line); match != nil {
		if match[1] == "ok" {
			return TestRunPassed
		}
		return TestRunFailed
	}
	return TestRunUnknown
}

// ranLineBefore is unittest's "Ran N tests in Xs" a few lines above its
// result line.
func ranLineBefore(lines []string, index int) bool {
	for at := index - 1; at >= 0 && at >= index-3; at-- {
		if unittestRan.MatchString(strings.TrimSpace(lines[at])) {
			return true
		}
	}
	return false
}

// countedStatus reads "2 failed, 10 passed"-style counts: any failure or
// error fails the run, and passes with none pass it.
func countedStatus(counts string) TestRunStatus {
	passed := false
	for _, match := range pytestCount.FindAllStringSubmatch(counts, -1) {
		n, err := strconv.Atoi(match[1])
		if err != nil || n == 0 {
			continue
		}
		switch match[2] {
		case "failed", "error", "errors":
			return TestRunFailed
		case "passed":
			passed = true
		}
	}
	if passed {
		return TestRunPassed
	}
	return TestRunUnknown
}

// interruptMarkers are the texts a harness puts in the conversation when the
// user stops the assistant mid-answer: Claude Code writes them as a user text
// block, alone or beside the user's next words. The longer marker comes first
// so it is removed whole.
var interruptMarkers = []string{
	"[Request interrupted by user for tool use]",
	"[Request interrupted by user]",
}

// withoutInterruptMarkers removes the interrupt markers from a user message's
// text and reports whether it had any.
func withoutInterruptMarkers(text string) (string, bool) {
	found := false
	for _, marker := range interruptMarkers {
		if strings.Contains(text, marker) {
			found = true
			text = strings.ReplaceAll(text, marker, " ")
		}
	}
	return text, found
}

// HasInterruptMarker reports whether a user message's text says the user
// stopped the assistant.
func HasInterruptMarker(text string) bool {
	_, found := withoutInterruptMarkers(text)
	return found
}

// IsInstruction reports whether a user message's text gives an instruction:
// it has text besides any interrupt marker. The message must also come
// without tool results.
func IsInstruction(text string) bool {
	text, _ = withoutInterruptMarkers(text)
	return strings.TrimSpace(text) != ""
}

// InstructionTexts lists the instructions among turns, oldest first, as the
// TurnOutcomeScan reads them: user turns without tool results that are not
// only an interrupt marker.
func InstructionTexts(turns []ConversationTurn) []string {
	var texts []string
	for _, turn := range turns {
		if turn.Role == "user" && !turn.WithToolResults && IsInstruction(turn.Text) {
			texts = append(texts, turn.Text)
		}
	}
	return texts
}

// LastTest is the last test run's status among the current turn's tool
// results, TestRunUnknown when it ran none.
func (s *TurnOutcomeScan) LastTest() TestRunStatus {
	return s.lastTest
}

// SameInstruction reports whether current repeats previous: the same words,
// ignoring case, spacing and the punctuation around them. An empty
// instruction repeats nothing.
func SameInstruction(previous, current string) bool {
	a, b := instructionWords(previous), instructionWords(current)
	return a != "" && a == b
}

func instructionWords(text string) string {
	fields := strings.FieldsFunc(strings.ToLower(text), func(r rune) bool {
		return unicode.IsSpace(r) || unicode.IsPunct(r)
	})
	return strings.Join(fields, " ")
}
