package classification

import (
	"crypto/sha256"
	"encoding/json"
	"path"
	"regexp"
	"strings"
)

// This is a soft observation budget. Different operands can yield no new
// information, but they never become the same operation in the failure ledger.
type probeRun struct {
	last   [sha256.Size]byte
	count  int
	edited bool
}

func (p *probeRun) observe(item *completedCall, action toolAction, text string, incomplete, sequential bool) {
	if p.edited {
		return
	}
	p.edited = mutationCompleted(item, action, text, incomplete)
	if !sequential || p.edited || incomplete || text == "" || text == "(no output)" ||
		item.view.Outcome != "" || len(item.failures) != 0 || len(item.recoveries) != 0 ||
		!shellTool(item.call.Name) || action.verification || knownToolArgumentRepair(item) ||
		runsInBackground(item.call.Arguments) || strings.Contains(text, "Process running with session ID ") {
		p.count = 0
		return
	}
	key, ok := probeResultKey(item, action.command, text)
	if !ok {
		p.count = 0
		return
	}
	if p.last != key {
		p.count = 0
	}
	p.last = key
	p.count++
}

var (
	probePrefix = regexp.MustCompile(`^[ \t]*(?:cd[ \t]+([\w./-]+)[ \t]*&&[ \t]*)?(?:(?:/(?:[\w.+-]+/)*)?timeout[ \t]+([0-9.]+[smhd]?)[ \t]+)?([\w./+-]+)[ \t]+`)
	inlineProbe = regexp.MustCompile(`^(?:-c|-e|--eval)[ \t]+`)
)

// Limit this heuristic to deadline-wrapped probes and inline evaluations.
// Compare the executable, working context and visible output in full.
// Unknown script bodies may still have side effects, so never block on this.
func probeResultKey(item *completedCall, command, text string) ([sha256.Size]byte, bool) {
	var zero [sha256.Size]byte
	match := probePrefix.FindStringSubmatch(command)
	if match == nil || (match[2] == "" && !inlineProbe.MatchString(command[len(match[0]):])) {
		return zero, false
	}
	body := command[len(match[0]):]
	if !deadlineBody.MatchString(body) || !probeOutputOnly(body) {
		return zero, false
	}
	switch path.Base(match[3]) {
	case "watch", "sleep", "tail", "head", "cat", "sed", "ls", "grep", "rg", "find", "tee", "touch", "cp", "mv", "rm", "patch", "apply_patch":
		return zero, false
	}
	var args map[string]json.RawMessage
	if json.Unmarshal([]byte(item.call.Arguments), &args) != nil {
		return zero, false
	}
	// Preserve the execution context while separating program identity from
	// its changing inputs. This key is never used to mark a retry successful.
	for _, key := range []string{"command", "cmd", "description", "timeoutMs", "timeout_ms", "timeout"} {
		delete(args, key)
	}
	scope, _ := json.Marshal(args)
	key, _ := json.Marshal([]string{item.call.Namespace, item.call.Name, string(scope), match[1], match[3], text})
	return sha256.Sum256(key), true
}

// Only a bounded filter may follow the program. Ignore metacharacters inside
// the literal argument of an inline evaluation, never evaluate its contents.
var probeQuoted = regexp.MustCompile(`'[^']*'|"[^"$\x60\\]*"`)

func probeOutputOnly(body string) bool {
	literal := probeQuoted.ReplaceAllString(body, "arg")
	program, filters, piped := strings.Cut(literal, "|")
	program = readRedirect.ReplaceAllString(strings.TrimSpace(program), "")
	if strings.ContainsAny(program, "<>&") {
		return false
	}
	if piped {
		for _, filter := range strings.Split(filters, "|") {
			if !boundedReadStage(strings.TrimSpace(filter), true) {
				return false
			}
		}
	}
	return true
}
