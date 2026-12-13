package classification

import (
	"cmp"
	"encoding/json"
	"regexp"
	"slices"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// A named check is evidence for that check only, never for the whole task.
type toolCheck struct {
	Target  string `json:"target"`
	Outcome string `json:"outcome"`
}

type namedToolFailure struct {
	view      toolObservation
	completed int
}

type namedToolFailures map[string]namedToolFailure

var (
	pythonTestModule = regexp.MustCompile(`(?m)^import ([a-zA-Z_][\w.]*(?:\.tests\.)[\w.]+) as ([a-zA-Z_]\w*)\s*$`)
	namedTestLine    = regexp.MustCompile(`^(PASS|FAIL) (test_\w+)(?: ([A-Za-z_]\w*)(?: .*)?)?$`)
	pythonScript     = regexp.MustCompile(`(?:^|&&)\s*(?:timeout\s+\d+\s+)?(?:[^\s;&|]*/)?python[0-9.]*(?:\s+-W\s+\w+)?\s+-\s+<<`)
	scriptTimeout    = regexp.MustCompile(`\btimeout\s+\d+\s+`)
	getattrTestCall  = regexp.MustCompile(`getattr\(([A-Za-z_]\w*),\s*name\)\(\)`)
)

// Recognize the common direct-call Python test loop, not arbitrary PASS/FAIL
// text, logs read from a file, or stdout from an unknown runner. Exceptions
// caught by these loops otherwise look like product failures even for XFail.
func namedChecks(command, text string) []toolCheck {
	if !pythonScript.MatchString(command) {
		return nil
	}
	modules := pythonTestModule.FindAllStringSubmatch(command, -1)
	if len(modules) != 1 {
		return nil
	}
	module, alias := modules[0][1], modules[0][2]
	getattrCall := getattrTestCall.FindStringSubmatch(command)
	getattrLoop := len(getattrCall) == 2 && getattrCall[1] == alias
	varsLoop := strings.Contains(command, "vars("+alias+")") && strings.Contains(command, "f()")
	if !getattrLoop && !varsLoop {
		return nil
	}
	checks := make(map[string]string)
	for _, line := range strings.Split(text, "\n") {
		match := namedTestLine.FindStringSubmatch(strings.TrimSpace(line))
		if match == nil {
			continue
		}
		outcome := "passed"
		if match[1] == "FAIL" {
			outcome = "failed"
			if match[3] == "XFail" || match[3] == "Skipped" || match[3] == "SkipTest" {
				outcome = "expected_failure"
			}
		}
		key := module + "::" + match[2]
		// Conflicting lines do not erase a failure in the same invocation.
		if checks[key] != "failed" {
			checks[key] = outcome
		}
	}
	keys := make([]string, 0, len(checks))
	for key := range checks {
		keys = append(keys, key)
	}
	slices.Sort(keys)
	result := make([]toolCheck, 0, len(keys))
	for _, key := range keys {
		result = append(result, toolCheck{Target: key, Outcome: checks[key]})
	}
	return result
}

func (p namedToolFailures) observe(format llmprotocol.WireFormat, item *completedCall, action toolAction, text string, incomplete bool) {
	if !shellTool(item.call.Name) {
		return
	}
	checks := namedChecks(action.command, text)
	if len(checks) == 0 {
		return
	}
	item.view.Checks, item.view.CheckCounts, item.view.OmittedChecks = boundedToolChecks(checks)
	item.view.incomplete = item.view.incomplete || item.view.OmittedChecks > 0
	status := ToolResultStatusOf(format, item.call, item.result.IsError, text)
	complete := !incomplete && item.view.Timeout == nil && !operationError(item.call, text, status) &&
		!runsInBackground(item.call.Arguments) && !strings.Contains(text, "Process running with session ID ")
	passed, expected, failed := 0, 0, 0
	scope := namedCheckScope(item.call, action.command)
	for _, check := range checks {
		// Working directory and interpreter are part of the verification
		// scope. Different scripts can verify the same imported test, but a
		// different environment must not silently clear it.
		key := scope + "\x00" + check.Target
		switch check.Outcome {
		case "failed":
			failed++
			item.failures = append(item.failures, "named:"+key)
			view := item.view
			view.Target, view.Outcome, view.Checks = check.Target, "test_failed", []toolCheck{check}
			view.CheckCounts, view.OmittedChecks = map[string]int{"failed": 1}, 0
			p[key] = namedToolFailure{view: view, completed: item.completed}
		case "passed":
			passed++
			if prior, ok := p[key]; complete && (!ok || item.issued > prior.completed) {
				item.successes = append(item.successes, "named:"+key)
			}
			if prior, ok := p[key]; ok && complete && item.issued > prior.completed {
				item.recoveries = append(item.recoveries, "named:"+key)
				delete(p, key)
			}
		case "expected_failure":
			expected++
		}
	}
	if complete {
		switch {
		case failed > 0:
			item.view.Outcome = "checks_failed"
		case passed > 0 && expected > 0:
			item.view.Outcome = "checks_partial"
		case passed > 0:
			item.view.Outcome = "checks_passed"
		case expected > 0:
			item.view.Outcome = "expected_failure"
		}
	}
}

func boundedToolChecks(checks []toolCheck) ([]toolCheck, map[string]int, int) {
	const limit = 16
	counts := make(map[string]int)
	for _, check := range checks {
		counts[check.Outcome]++
	}
	visible := slices.Clone(checks)
	order := map[string]int{"failed": 0, "expected_failure": 1, "passed": 2}
	slices.SortStableFunc(visible, func(a, b toolCheck) int { return cmp.Compare(order[a.Outcome], order[b.Outcome]) })
	omitted := max(0, len(visible)-limit)
	visible = visible[:min(len(visible), limit)]
	for i := range visible {
		visible[i].Target = routingView(visible[i].Target, 420, .25)
	}
	return visible, counts, omitted
}

func namedCheckScope(call *llmprotocol.ToolCall, command string) string {
	// Keep execution arguments, replacing only the test script and cosmetic
	// shell timeout. describeToolCall already preserves cwd/environment.
	prefix, _, _ := strings.Cut(command, "<<")
	prefix = strings.TrimSpace(scriptTimeout.ReplaceAllString(prefix, ""))
	copy := *call
	var args map[string]json.RawMessage
	if json.Unmarshal([]byte(call.Arguments), &args) != nil {
		return call.Arguments
	}
	encoded, _ := json.Marshal(prefix)
	if _, ok := args["command"]; ok {
		args["command"] = encoded
	} else {
		args["cmd"] = encoded
	}
	encoded, _ = json.Marshal(args)
	copy.Arguments = string(encoded)
	action := describeToolCall(&copy)
	return string(action.operation[:])
}

func (p namedToolFailures) active() []toolObservation {
	keys := make([]string, 0, len(p))
	for key := range p {
		keys = append(keys, key)
	}
	slices.Sort(keys)
	result := make([]toolObservation, 0, len(keys))
	for _, key := range keys {
		result = append(result, p[key].view)
	}
	return result
}
