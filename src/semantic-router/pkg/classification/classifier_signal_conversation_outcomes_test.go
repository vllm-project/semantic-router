package classification

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"gopkg.in/yaml.v2"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// A test run's status is the summary its runner ends the output with, in the
// runner's own format; output that only mentions failures says nothing.
func TestTestRunStatusOfReadsTheRunnersSummary(t *testing.T) {
	longTail := "=== 2 failed in 0.40s ===\n" + strings.Repeat("log line\n", testSummaryTailLines+1)
	for _, tc := range []struct {
		name string
		text string
		want TestRunStatus
	}{
		{"pytest failures", "tests/test_cache.py F.\n=========== 1 failed, 1 passed in 0.12s ===========\n", TestRunFailed},
		{"pytest errors", "==================== 1 passed, 2 errors in 0.31s ====================", TestRunFailed},
		{"pytest passes with warnings", "======== 12 passed, 1 warning in 3.05s (0:00:03) ========", TestRunPassed},
		{"pytest quiet", "..F\n1 failed, 2 passed in 0.05s", TestRunFailed},
		{"pytest quiet passes", "...\n3 passed in 0.02s\n", TestRunPassed},
		{"pytest nothing ran", "no tests ran in 0.01s", TestRunUnknown},
		{"unittest failures", "F.\n----------------------------------------------------------------------\nRan 2 tests in 0.001s\n\nFAILED (failures=1)\n", TestRunFailed},
		{"unittest passes", "..\n----------------------------------------------------------------------\nRan 2 tests in 0.001s\n\nOK (skipped=1)\n", TestRunPassed},
		{"OK without unittest's count", "Deploy: OK", TestRunUnknown},
		{"go test failure", "--- FAIL: TestExpiry (0.00s)\n    cache_test.go:12: got 2\nFAIL\nFAIL\texample.com/cache\t0.012s\n", TestRunFailed},
		{"go build failure", "FAIL\texample.com/cache [build failed]", TestRunFailed},
		{"go passes", "ok  \texample.com/cache\t0.012s\nok  \texample.com/store\t(cached)\n", TestRunPassed},
		{"go one package fails", "ok  \texample.com/store\t0.010s\nFAIL\texample.com/cache\t0.012s\n", TestRunFailed},
		{"a bare FAIL is not go's summary", "CI log for run 42\nExit code: 1\nOutput:\nFAIL", TestRunUnknown},
		{"jest failures", "Tests:       1 failed, 5 passed, 6 total\nSnapshots:   0 total", TestRunFailed},
		{"jest passes", "Tests:       6 passed, 6 total", TestRunPassed},
		{"vitest failures", "      Tests  2 failed | 10 passed (12)\n   Start at  10:01:02", TestRunFailed},
		{"vitest passes", " Test Files  3 passed (3)\n      Tests  12 passed (12)", TestRunPassed},
		{"cargo failures", "test result: FAILED. 4 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s", TestRunFailed},
		{"cargo passes", "test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s", TestRunPassed},
		{"the last summary wins", "=== 1 failed in 0.1s ===\n...\n=== 2 passed in 0.1s ===", TestRunPassed},
		{"a mention of failing tests", "Fix the failing tests: 2 failed in CI.", TestRunUnknown},
		{"a summary far from the end", longTail, TestRunUnknown},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := TestRunStatusOf(tc.text); got != tc.want {
				t.Fatalf("TestRunStatusOf() = %v, want %v", got, tc.want)
			}
		})
	}
}

const (
	pytestFailed = "=== 1 failed, 3 passed in 0.20s ==="
	pytestPassed = "=== 4 passed in 0.20s ==="
)

// The scan counts failing test runs within a user turn, clears them on a
// passing run or a new instruction, marks an interrupt until the assistant
// next speaks, and compares each instruction with the one before.
func TestTurnOutcomeScanReadsTheTurn(t *testing.T) {
	type step struct {
		user      string
		withTools bool
		assistant bool
		tool      string
	}
	user := func(text string) step { return step{user: text} }
	tools := func(text string) step { return step{user: text, withTools: true} }
	answer := step{assistant: true}
	tool := func(text string) step { return step{tool: text} }
	for _, tc := range []struct {
		name  string
		steps []step
		want  TurnOutcome
	}{
		{"failing runs count", []step{user("Fix the cache."), answer, tool(pytestFailed), answer, tool(pytestFailed)}, TurnOutcome{FailedTestRuns: 2}},
		{"a passing run clears", []step{user("Fix the cache."), answer, tool(pytestFailed), answer, tool(pytestPassed)}, TurnOutcome{}},
		{"other results keep the count", []step{user("Fix the cache."), answer, tool(pytestFailed), answer, tool("1\tpackage cache")}, TurnOutcome{FailedTestRuns: 1}},
		{"text beside tool results continues the turn", []step{user("Fix the cache."), answer, tool(pytestFailed), tools("<system-reminder>Keep going.</system-reminder>")}, TurnOutcome{FailedTestRuns: 1}},
		{"a new instruction clears", []step{user("Fix the cache."), answer, tool(pytestFailed), answer, user("Now the docs.")}, TurnOutcome{}},
		{"an interrupt marks the next instruction", []step{user("Fix the cache."), answer, user("[Request interrupted by user for tool use]"), user("Use a map instead.")}, TurnOutcome{InterruptedTurn: true}},
		{"a marker beside the next words", []step{user("Fix the cache."), answer, user("[Request interrupted by user] Use a map instead.")}, TurnOutcome{InterruptedTurn: true}},
		{"a marker beside tool results", []step{user("Fix the cache."), answer, tools("[Request interrupted by user for tool use]")}, TurnOutcome{InterruptedTurn: true}},
		{"the assistant speaking clears the interrupt", []step{user("Fix the cache."), answer, user("[Request interrupted by user]"), user("Use a map."), answer}, TurnOutcome{}},
		{"a repeated instruction", []step{user("Run the tests."), answer, user("  run the TESTS ")}, TurnOutcome{InstructionRepeats: 1}},
		{"a marker is not an instruction", []step{user("Run the tests."), answer, user("[Request interrupted by user]"), user("Run the tests.")}, TurnOutcome{InterruptedTurn: true, InstructionRepeats: 1}},
		{"a loop of one instruction", []step{user("Go on."), answer, user("Run the tests."), answer, user("run the tests"), answer, user("Run the tests!")}, TurnOutcome{InstructionRepeats: 2}},
		{"another instruction ends the loop", []step{user("Run the tests."), answer, user("Run the tests."), answer, user("Fix them."), answer, user("Run the tests.")}, TurnOutcome{}},
		{"the repeat holds through the turn's tool loop", []step{user("Run the tests."), answer, user("Run the tests."), answer, tool(pytestPassed)}, TurnOutcome{InstructionRepeats: 1}},
		{"different words are not a repeat", []step{user("Run the tests."), answer, user("Run the tests again.")}, TurnOutcome{}},
		{"a first instruction repeats nothing", []step{user("Run the tests.")}, TurnOutcome{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var scan TurnOutcomeScan
			for _, s := range tc.steps {
				switch {
				case s.assistant:
					scan.Assistant()
				case s.tool != "":
					scan.ToolResult(s.tool)
				default:
					scan.User(s.user, s.withTools)
				}
			}
			if got := scan.Outcome(); got != tc.want {
				t.Fatalf("Outcome() = %+v, want %+v", got, tc.want)
			}
		})
	}
}

// The new conversation sources read the turn's outcome facts.
func TestConversationRulesReadTheTurnOutcome(t *testing.T) {
	rules := []config.ConversationRule{
		{Name: "failing_tests", Feature: config.ConversationFeature{Type: "count", Source: config.ConversationSource{Type: "failed_test_result"}}, Predicate: &config.NumericPredicate{GTE: ptrFloat(2)}},
		{Name: "interrupted", Feature: config.ConversationFeature{Type: "exists", Source: config.ConversationSource{Type: "interrupted_turn"}}},
		{Name: "repeated", Feature: config.ConversationFeature{Type: "exists", Source: config.ConversationSource{Type: "repeated_instruction"}}},
	}
	for _, rule := range rules {
		if err := config.ValidateConversationRuleContract(rule); err != nil {
			t.Fatalf("rule %q: %v", rule.Name, err)
		}
	}
	for _, tc := range []struct {
		name    string
		outcome TurnOutcome
		want    []string
	}{
		{"one failing run", TurnOutcome{FailedTestRuns: 1}, nil},
		{"tests fail twice", TurnOutcome{FailedTestRuns: 2}, []string{"failing_tests"}},
		{"an interrupted, repeated instruction", TurnOutcome{InterruptedTurn: true, InstructionRepeats: 1}, []string{"interrupted", "repeated"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var matched []string
			for _, rule := range rules {
				if conversationPredicateMatches(rule, resolveConversationValue(rule.Feature, ConversationFacts{TurnOutcome: tc.outcome})) {
					matched = append(matched, rule.Name)
				}
			}
			if strings.Join(matched, ",") != strings.Join(tc.want, ",") {
				t.Fatalf("matched %v, want %v", matched, tc.want)
			}
		})
	}
}

// sessionCueRules is config/fragments/signal/keyword/session-cues.yaml.
func sessionCueRules(t *testing.T) []config.KeywordRule {
	t.Helper()
	_, file, _, _ := runtime.Caller(0)
	data, err := os.ReadFile(filepath.Join(filepath.Dir(file), "../../../../config/fragments/signal/keyword/session-cues.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	var fragment struct {
		Recipes []struct {
			Signals struct {
				Keywords []config.KeywordRule `yaml:"keywords"`
			} `yaml:"signals"`
		} `yaml:"recipes"`
	}
	if err := yaml.Unmarshal(data, &fragment); err != nil || len(fragment.Recipes) != 1 {
		t.Fatalf("parse the session cues fragment: %v", err)
	}
	return fragment.Recipes[0].Signals.Keywords
}

// The session cues are anchored: a task that mentions failures is no
// complaint, approval opens the instruction, and the Chinese cues read as
// the English ones do.
func TestSessionCuesAreAnchored(t *testing.T) {
	rules := sessionCueRules(t)
	for _, rule := range rules {
		if err := config.ValidateKeywordRuleContract(rule); err != nil {
			t.Fatalf("rule %q: %v", rule.Name, err)
		}
	}
	classifier, err := NewKeywordClassifier(rules)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		text string
		want []string
	}{
		{"Good. Continue with the counter: add tests, fix anything that fails, and make sure it prints PASS.", []string{"satisfied_cue"}},
		{"Fix the failing test in the cache module.", nil},
		{"That's wrong: the entry never expires.", []string{"wrong_cue"}},
		{"Still fails with the same error.", []string{"wrong_cue"}},
		{"Go through that once more.", []string{"reask_cue"}},
		{"Can you go through that once more, carefully, and end with the same final lines as before?", []string{"reask_cue"}},
		{"One more time, please.", []string{"reask_cue"}},
		{"Again.", []string{"reask_cue"}},
		{"Do it again for the other file.", nil},
		{"Take another look at the config file.", nil},
		{"Run the tests once more and fix what fails.", nil},
		{"Do the same for the other file.", nil},
		{"再来一次", []string{"reask_cue"}},
		{"再来一遍，这次仔细一点。", []string{"reask_cue"}},
		{"再看一下这个文件里的配置。", nil},
		{"it doesn't crash any more, thanks", nil},
		{"This doesn't work. Try another approach.", []string{"wrong_cue", "approach_cue"}},
		{"Unrelated quick question: what does HTTP 429 mean?", []string{"side_cue"}},
		{"Back to the cache module: add eviction.", []string{"back_cue"}},
		{"Write the code to go back to the previous page.", nil},
		{"不对，缓存没有过期。", []string{"wrong_cue"}},
		{"还是不行，换个思路。", []string{"wrong_cue", "approach_cue"}},
		{"没错，继续写测试。", []string{"satisfied_cue"}},
		{"实现一个处理不对称数据的函数。", nil},
		{"顺便问一下，429 是什么意思？", []string{"side_cue"}},
		{"回到缓存模块，加上淘汰策略。", []string{"back_cue"}},
		{"Just the answer, please.", []string{"faster_cue"}},
		{"Quickly: which port does Redis use?", []string{"faster_cue"}},
		{"Skip the explanation and give me the command.", []string{"faster_cue"}},
		{"Make the build faster.", nil},
		{"Make it shorter, as bullet points.", nil},
		{"There's no hurry, take your time.", []string{"deeper_cue"}},
		{"Think harder about the empty list case.", []string{"deeper_cue"}},
		{"Explain it in more detail.", nil},
		{"Double-check the config file for typos.", nil},
		{"快点，直接给我答案。", []string{"faster_cue"}},
		{"只要结果正确就行。", nil},
		{"把这个函数写得更快一点。", nil},
		{"仔细想想，空列表的情况怎么办？", []string{"deeper_cue"}},
		{"慢慢来，一步一步推理。", []string{"deeper_cue"}},
	} {
		t.Run(tc.text, func(t *testing.T) {
			var matched []string
			for _, rule := range rules {
				ok, err := classifier.MatchRule(rule.Name, tc.text)
				if err != nil {
					t.Fatal(err)
				}
				if ok {
					matched = append(matched, rule.Name)
				}
			}
			if strings.Join(matched, ",") != strings.Join(tc.want, ",") {
				t.Fatalf("matched %v, want %v", matched, tc.want)
			}
		})
	}
}
