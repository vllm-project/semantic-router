package classification

import (
	"crypto/sha256"
	"encoding/json"
	"regexp"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

type toolAction struct {
	name, target, description string
	operation                 [sha256.Size]byte
}

func describeToolCall(call *llmprotocol.ToolCall) toolAction {
	name := call.Name
	if call.Namespace != "" {
		name = call.Namespace + "." + name
	}
	a := toolAction{name: name}
	raw := call.Arguments
	if args := structuredToolArguments(call); args != nil {
		a.description, _ = args["description"].(string)
		a.target = toolTarget(args)
		encoded, _ := json.Marshal(args)
		raw = string(encoded)
	} else if call.Kind == llmprotocol.ToolKindCustom {
		a.target = raw
	}
	// Keep the full arguments for identity, even where the model sees an
	// excerpt. Changing e.g. cwd, a selector, or the replacement text matters.
	a.operation = toolIdentity(call, raw)
	return a
}

func structuredToolArguments(call *llmprotocol.ToolCall) map[string]any {
	if call.Kind == llmprotocol.ToolKindCustom || !json.Valid([]byte(call.Arguments)) {
		return nil
	}
	var args map[string]any
	decoder := json.NewDecoder(strings.NewReader(call.Arguments))
	decoder.UseNumber()
	if decoder.Decode(&args) != nil {
		return nil
	}
	return args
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

// The key is the complete logical invocation. Descriptions and display
// targets alone can neither associate two operations nor indicate success.
type toolFailures map[[sha256.Size]byte]*completedCall

// Only narrow an independently established failure. Never interpret a tool's
// ordinary JSON output, a substring of its log, or an incomplete result as a
// reason to skip remediation. A blocked retry does not resolve an earlier test.
func blockedToolFailure(item *completedCall) bool {
	if item.partial || item.view.Timeout != nil || item.testFailed || item.view.Outcome == "test_failed" ||
		len(item.result.Content) != 1 || item.result.Content[0].Kind != llmprotocol.ContentText {
		return false
	}
	raw := strings.TrimSpace(strings.TrimPrefix(item.result.Content[0].Text, "Error: "))
	if !strings.HasPrefix(raw, "{") {
		return false
	}
	var envelope struct {
		Error struct {
			Status string `json:"status"`
			HTTP   int    `json:"status_code"`
			Code   int    `json:"code"`
		} `json:"error"`
	}
	if json.Unmarshal([]byte(raw), &envelope) != nil {
		return false
	}
	// A bare application code is not an HTTP status. Conflicting fields
	// and unknown categories keep the original failure eligible.
	detail := envelope.Error
	code := detail.HTTP
	switch detail.Status {
	case "UNAUTHENTICATED":
		code = 401
	case "PERMISSION_DENIED":
		code = 403
	case "RESOURCE_EXHAUSTED":
		code = 429
	case "UNAVAILABLE":
		code = 503
	case "":
		if code != 401 && code != 403 && code != 429 && code != 503 {
			return false
		}
	default:
		return false
	}
	return (detail.HTTP == 0 || detail.HTTP == code) && (detail.Code == 0 || detail.Code == code)
}

var (
	failureTrailer      = regexp.MustCompile(`(?:^|\n)\[(?:exit code: [1-9][0-9]*|killed by signal: [A-Z0-9]+)\]$`)
	partialVerification = regexp.MustCompile(`(?mi)(?:\b[1-9][0-9]* (?:skipped|deselected|xfailed)\b|\bskipped=[1-9][0-9]*)`)
)

// Tool completion and a passing test run are independent. A successful
// invocation alone cannot clear a failing test, even for the same operation.
func (p toolFailures) observe(format llmprotocol.WireFormat, item *completedCall, action toolAction, text string, incomplete bool) {
	key := action.operation
	prior := p[key]
	sequential := prior != nil && item.issued > prior.completed
	status := ToolResultStatusOf(format, item.call, item.result.IsError, text)
	test := TestRunUnknown
	if !incomplete && !runsInBackground(item.call.Arguments) {
		test = TestRunStatusOf(text)
	}
	failed := status == ToolResultFailed || item.view.Timeout != nil ||
		(!incomplete && (failureTrailer.MatchString(strings.TrimSpace(text)) || strings.HasPrefix(text, "Error: ")))
	if test == TestRunFailed || failed {
		item.failed = true
		item.testFailed = test == TestRunFailed
		// A timeout, overlap or recovery breaks the chain used for reserve
		// eligibility. The stricter recovery rules below remain independent.
		item.failedSince = item.batch + 1
		if sequential && prior.view.Timeout == nil && item.view.Timeout == nil {
			item.failedSince = prior.failedSince
		}
		// A timeout on a later attempt cannot erase an earlier hard failure.
		item.requiresRetry = item.view.Timeout == nil || test == TestRunFailed || (prior != nil && prior.requiresRetry)
		item.repeated = sequential
		item.view.Outcome = "failed"
		if test == TestRunFailed || (prior != nil && prior.view.Outcome == "test_failed") {
			item.view.Outcome = "test_failed"
		}
		if prior != nil {
			prior.view.Outcome = "superseded"
		}
		p[key] = item
		return
	}
	if incomplete || strings.TrimSpace(text) == "" || runsInBackground(item.call.Arguments) {
		return
	}
	if test == TestRunPassed {
		if partialVerification.MatchString(text) {
			item.view.Outcome = "partial_verification"
			return
		}
		item.view.Outcome = "verified"
	} else {
		// Only a positive terminal status can clear a previous tool error.
		// Missing Anthropic is_error, arbitrary stdout and partial responses
		// are not positive acknowledgements.
		if status != ToolResultSucceeded || (format == llmprotocol.AnthropicMessagesV1 && item.result.IsError == nil) {
			return
		}
		item.view.Outcome = "succeeded"
		if prior != nil && prior.view.Outcome == "test_failed" {
			return
		}
	}
	if sequential {
		prior.view.Outcome = "recovered"
		item.recovered = true
		delete(p, key)
	}
}
