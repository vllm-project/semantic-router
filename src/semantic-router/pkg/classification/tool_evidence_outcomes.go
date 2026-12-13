package classification

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"path"
	"regexp"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

type toolAction struct {
	name, target, description, command string
	operation, test                    [sha256.Size]byte
	verification                       bool
}

type toolFailureKey struct {
	target [sha256.Size]byte
	test   bool
}

func (k toolFailureKey) eventKey() string { return fmt.Sprintf("%t:%x", k.test, k.target) }

func describeToolCall(call *llmprotocol.ToolCall) toolAction {
	name := call.Name
	if call.Namespace != "" {
		name = call.Namespace + "." + name
	}
	a := toolAction{name: name}
	var args map[string]any
	decoder := json.NewDecoder(strings.NewReader(call.Arguments))
	decoder.UseNumber()
	raw := call.Arguments
	if call.Kind != llmprotocol.ToolKindCustom && json.Valid([]byte(raw)) && decoder.Decode(&args) == nil && args != nil {
		a.description, _ = args["description"].(string)
		a.target = toolTarget(args)
		for _, k := range []string{"command", "cmd"} {
			if v, ok := args[k].(string); ok && v != "" {
				a.command = v
				break
			}
		}
		if shellTool(call.Name) && a.command != "" {
			// These harness fields describe how to run the command. The
			// working directory, environment and command remain in the key.
			delete(args, "description")
			delete(args, "timeout")
			delete(args, "timeout_ms")
			delete(args, "timeoutMs")
		}
		encoded, _ := json.Marshal(args)
		raw = string(encoded)
	} else if call.Kind == llmprotocol.ToolKindCustom {
		a.target = raw
	}
	// Keep the full arguments for identity, even where the model sees an
	// excerpt. Changing e.g. cwd, a selector, or the replacement text matters.
	a.operation = toolIdentity(call, raw)
	a.test = a.operation
	a.verification = shellTool(call.Name) && isVerification(a.command)
	if normalized, ok := simplePytestScope(a.command); ok {
		if _, exists := args["command"]; exists {
			args["command"] = normalized
		} else {
			args["cmd"] = normalized
		}
		encoded, _ := json.Marshal(args)
		a.test = toolIdentity(call, string(encoded))
	}
	return a
}

func toolTarget(args map[string]any) string {
	for _, key := range []string{"command", "cmd", "file_path", "filePath", "path", "pattern", "query", "target", "url", "uri", "directory", "session_id"} {
		switch v := args[key].(type) {
		case string:
			if v != "" {
				return v
			}
		case json.Number:
			return v.String()
		}
	}
	// Search batches, file batches and task lists express their target as a
	// list. Only expose the named operands, not the entire argument object.
	for _, key := range []string{"queries", "paths", "todos"} {
		if v, ok := args[key].([]any); ok && len(v) > 0 {
			b, _ := json.Marshal(v)
			return string(b)
		}
	}
	return ""
}

func toolIdentity(c *llmprotocol.ToolCall, args string) [sha256.Size]byte {
	fields := []string{c.Namespace, c.Name, string(c.Kind), args}
	b, _ := json.Marshal(fields)
	return sha256.Sum256(b)
}

// Parse only simple direct pytest invocations. More complex commands still
// match an exact retry. Quoting, environment, selectors and working directory
// must never be silently dropped to make two tests look equivalent.
func simplePytestScope(command string) (string, bool) {
	if command == "" || strings.ContainsAny(command, "'\"\\\n\r;$|<>\x60") {
		return "", false
	}
	prefix, run := "", command
	if before, after, ok := strings.Cut(command, "&&"); ok {
		if !strings.HasPrefix(strings.TrimSpace(before), "cd ") || strings.Contains(after, "&") {
			return "", false
		}
		prefix = strings.TrimSpace(before) + " && "
		run = after
	} else if strings.Contains(run, "&") {
		return "", false
	}
	fields := strings.Fields(run)
	if len(fields) == 0 {
		return "", false
	}
	switch {
	case fields[0] == "pytest":
		prefix += "pytest"
		fields = fields[1:]
	case len(fields) >= 3 && (fields[0] == "python" || fields[0] == "python3") && fields[1] == "-m" && fields[2] == "pytest":
		prefix += strings.Join(fields[:3], " ")
		fields = fields[3:]
	default:
		return "", false
	}
	scope := []string{prefix}
	for _, arg := range fields {
		switch arg {
		case "-q", "-v", "-vv", "--quiet", "--verbose":
			continue
		}
		scope = append(scope, arg)
	}
	return strings.Join(scope, " "), true
}

var (
	silentDoctest       = regexp.MustCompile(`^\s*(?:cd\s+[\w./-]+\s*&&\s*)?(?:[\w./-]+/)?python[0-9.]*\s+-m\s+doctest\s+[\w./ -]+$`)
	partialVerification = regexp.MustCompile(`(?mi)(?:\b[1-9][0-9]* (?:skipped|deselected|xfailed)\b|\bskipped=[1-9][0-9]*)`)
	verificationCommand = regexp.MustCompile(`(?m)(?:^|&&|\|\||;)\s*(?:timeout\s+\S+\s+)?(?:[^\s;&|]*/)?(?:pytest\b|(?:go|cargo|npm)\s+test\b|(?:npx\s+)?(?:jest|vitest)\b|(?:bin/(?:doctest|test))\b|python(?:[0-9.]*)?\s+(?:-m\s+(?:unittest|pytest|doctest)\b|(?:\S*/)?manage\.py\s+test\b|(?:\S*/)?(?:doctest|runtests\.py)\b))`)
	pythonCommand       = regexp.MustCompile(`(?:^|&&|;)\s*(?:timeout\s+\S+\s+)?(?:[^\s;&|]*/)?python(?:[0-9.]*)?\s+-c\s`)
)

func isVerification(command string) bool {
	return verificationCommand.MatchString(command) || (pythonCommand.MatchString(command) &&
		(strings.Contains(command, "import doctest") || strings.Contains(command, "import unittest") || strings.Contains(command, "import pytest")))
}

var (
	dshExitFailure    = regexp.MustCompile(`(?m)^\[exit code: [1-9][0-9]*\]$`)
	doctestFailure    = regexp.MustCompile(`(?m)^\*{3}Test Failed\*{3}\s+[1-9][0-9]* failures?\.\s*$`)
	doctestExample    = regexp.MustCompile(`(?m)^Failed example:\s*\n(?:[ \t]+[^\n]*\n)+Expected:\s*\n(?:[^\n]*\n)+?Got:\s*\n`)
	moduleUnavailable = regexp.MustCompile(`(?m)^(?:[^\s:]+/)?python[0-9.]*: No module named [^\s]+\s*$`)
	terminatedShell   = regexp.MustCompile(`(?m)^\[(?:timed out after [^\]]+|killed by signal: [^\]]+)\]$`)
	doctestPassed     = regexp.MustCompile(`(?m)^[1-9][0-9]* passed and 0 failed\.\s*$`)
)

func testEvidence(text string) TestRunStatus {
	if doctestFailure.MatchString(text) || (strings.Contains(text, "Failed example:") && doctestExample.MatchString(text)) {
		return TestRunFailed
	}
	if status := TestRunStatusOf(text); status != TestRunUnknown {
		return status
	}
	if doctestPassed.MatchString(text) {
		return TestRunPassed
	}
	return TestRunUnknown
}

func shellTool(name string) bool {
	switch strings.ToLower(path.Base(name)) {
	case "bash", "shell", "exec_command", "shell_command", "terminal":
		return true
	}
	return false
}

func operationError(call *llmprotocol.ToolCall, text string, status ToolResultStatus) bool {
	if status == ToolResultFailed || strings.HasPrefix(text, "Error: ") {
		return true
	}
	if !shellTool(call.Name) {
		return false
	}
	s := strings.TrimSpace(text)
	return dshExitFailure.MatchString(s) || terminatedShell.MatchString(s) || moduleUnavailable.MatchString(s) ||
		strings.HasPrefix(s, "Traceback (most recent call last):")
}

type toolFailures map[toolFailureKey]*completedCall

func (p toolFailures) fail(key toolFailureKey, item *completedCall, outcome string) {
	if prior := p[key]; prior != nil {
		prior.view.Outcome = "superseded"
	}
	item.view.Outcome = outcome
	item.failures = append(item.failures, key.eventKey())
	p[key] = item
}

func (p toolFailures) clear(key toolFailureKey, retry *completedCall) {
	if prior := p[key]; prior == nil || retry.issued > prior.completed {
		retry.successes = append(retry.successes, key.eventKey())
	}
	if prior := p[key]; prior != nil && retry.issued > prior.completed {
		prior.view.Outcome = "recovered"
		retry.recoveries = append(retry.recoveries, key.eventKey())
		delete(p, key)
	}
}

// A completed tool invocation and a passing verification are separate facts.
// In particular a shell pipeline can exit successfully after a failing test.
func (p toolFailures) observe(format llmprotocol.WireFormat, item *completedCall, action toolAction, text string, incomplete bool) {
	status := ToolResultStatusOf(format, item.call, item.result.IsError, text)
	failed := item.view.Timeout != nil || operationError(item.call, text, status)
	running := runsInBackground(item.call.Arguments) || strings.Contains(text, "Process running with session ID ")
	op := toolFailureKey{target: action.operation}
	test := toolFailureKey{target: action.test, test: true}
	if action.verification && !running {
		switch testEvidence(text) {
		case TestRunFailed:
			p.clear(op, item)
			p.fail(test, item, "test_failed")
			return
		case TestRunPassed:
			if !incomplete && !failed {
				item.view.Outcome = "verified"
				p.clear(op, item)
				if !partialVerification.MatchString(text) {
					p.clear(test, item)
				} else {
					item.view.Outcome = "partial_verification"
				}
				return
			}
		}
		// doctest without -v prints nothing on success. Trust this only for a
		// direct foreground command with an affirmative completion, never a pipe.
		if !failed && !running && !incomplete && silentDoctest.MatchString(action.command) &&
			(strings.TrimSpace(text) == "" || strings.TrimSpace(text) == "(no output)") &&
			(status == ToolResultSucceeded || (item.result.IsError != nil && !*item.result.IsError) || (item.call.Name == "bash" && action.description != "")) {
			p.clear(test, item)
			item.view.Outcome = "verified"
		}
	}
	if failed {
		p.fail(op, item, "failed")
		return
	}
	if incomplete || running {
		return
	}
	// A non-empty result from the corrected operation proves a prior
	// argument rejection was recovered. Foreground DSH bash returns plain
	// stdout on success and appends a trailer on error.
	prior := p[op]
	accepted := prior != nil && strings.HasPrefix(prior.view.Result, "Error: invalid arguments:") && strings.TrimSpace(text) != ""
	dshCompleted := item.call.Name == "bash" && action.description != "" && strings.TrimSpace(text) != ""
	if status == ToolResultSucceeded || (item.result.IsError != nil && !*item.result.IsError) || accepted || dshCompleted {
		p.clear(op, item)
	}
}
