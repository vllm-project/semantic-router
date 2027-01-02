package testcases

import (
	"bytes"
	"encoding/json"
	"io/fs"
	"maps"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

// agentHarnessRouterCopies holds the copies the Router's unit tests replay,
// since its code may not read this module's files.
const agentHarnessRouterCopies = "../../src/semantic-router/pkg/extproc/testdata/harness_sessions"

var (
	agentHarnessIDs       = []string{"claude_code", "codex", "opencode", "openclaw", "antigravity", "deepseek_harness", "pi", "copilot_cli"}
	agentHarnessRoles     = []string{"", "main", "subagent"}
	agentHarnessClasses   = []string{"main", "subagent", "compaction", "auxiliary"}
	agentHarnessTurnKinds = []string{"", "instruction", "tool", "agent_message", "command", "context", "interrupt"}
	agentHarnessHolds     = []string{"", "tool_loop", "harness_turn", "compaction"}
	// agentHarnessesWithoutSubagents run none: Pi has no subagent tool.
	agentHarnessesWithoutSubagents = []string{"pi"}
	// agentHarnessesWithoutTrailingTurns never end a request with a turn they
	// wrote: Pi writes its summaries and shell echoes ahead of the user's next
	// prompt.
	agentHarnessesWithoutTrailingTurns = []string{"pi"}
	// agentHarnessRecordingLeaks are the capture leaks but for Claude Code's
	// session header, which a recording keeps (its ids must be placeholders),
	// and with a key starting a word, unlike the sk- of <task-notification>.
	agentHarnessRecordingLeaks = func() map[string]*regexp.Regexp {
		leaks := maps.Clone(agentClientCaptureLeaks)
		leaks["credential header"] = regexp.MustCompile(`(?i)"(authorization|x-api-key|api-key|cookie)"\s*:`)
		leaks["secret"] = regexp.MustCompile(`\bsk-[A-Za-z0-9_-]{8,}|(?i)bearer\s+[A-Za-z0-9._-]{8,}`)
		return leaks
	}()
	agentHarnessUUID        = regexp.MustCompile(`\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b`)
	agentHarnessPlaceholder = regexp.MustCompile(`^00000000-0000-4000-8000-[0-9]{12}$`)
)

// The recordings hold no credentials, local paths, addresses or personal data,
// stay small, and label every request with values the replay understands. Those
// of a harness together hold its tool loop, a turn it writes, a compaction and
// a subagent.
func TestAgentHarnessRecordingsAreSanitizedAndLabelled(t *testing.T) {
	names, err := fs.Glob(agentHarnessRecordingFiles, "testdata/agent_clients/sessions/*.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range names {
		data, readErr := agentHarnessRecordingFiles.ReadFile(name)
		if readErr != nil {
			t.Fatal(readErr)
		}
		if len(data) > 128<<10 {
			t.Errorf("%s is %d bytes; shorten it below 128 KiB", name, len(data))
		}
		for kind, pattern := range agentHarnessRecordingLeaks {
			if match := pattern.Find(data); match != nil {
				t.Errorf("%s contains a %s: %q", name, kind, match)
			}
		}
		for _, id := range agentHarnessUUID.FindAll(data, -1) {
			if !agentHarnessPlaceholder.Match(id) {
				t.Errorf("%s keeps an id that is no placeholder: %s", name, id)
			}
		}
	}
	recordings, err := loadAgentHarnessRecordings()
	if err != nil {
		t.Fatal(err)
	}
	type labels struct{ holds, classes, roles map[string]bool }
	recorded := map[string]labels{}
	for _, recording := range recordings {
		of, ok := recorded[recording.Client]
		if !ok {
			of = labels{map[string]bool{}, map[string]bool{}, map[string]bool{}}
			recorded[recording.Client] = of
		}
		for index, call := range recording.Requests {
			expect := call.Expect
			if expect.Harness != recording.Client || !slices.Contains(agentHarnessIDs, expect.Harness) ||
				!slices.Contains(agentHarnessRoles, expect.Role) || !slices.Contains(agentHarnessClasses, expect.RequestClass) ||
				!slices.Contains(agentHarnessTurnKinds, expect.TurnKind) || !slices.Contains(agentHarnessHolds, expect.Hold) {
				t.Errorf("%s request %d has labels the replay does not know: %+v", recording.Name, index, expect)
			}
			of.holds[expect.Hold], of.classes[expect.RequestClass], of.roles[expect.Role] = true, true, true
			var body map[string]json.RawMessage
			if err := json.Unmarshal(call.Body, &body); err != nil || body["messages"] == nil && body["input"] == nil {
				t.Errorf("%s request %d is not a Chat Completions, Messages or Responses body: %v", recording.Name, index, err)
			}
		}
	}
	for _, harness := range agentHarnessIDs {
		of, ok := recorded[harness]
		if !ok {
			t.Errorf("no recording of %s", harness)
			continue
		}
		for _, hold := range []string{"tool_loop", "harness_turn", "compaction"} {
			if !of.holds[hold] && (hold != "harness_turn" || !slices.Contains(agentHarnessesWithoutTrailingTurns, harness)) {
				t.Errorf("no recording of %s has a request held as %s", harness, hold)
			}
		}
		if !of.classes["compaction"] {
			t.Errorf("no recording of %s has a compaction", harness)
		}
		if !of.roles["subagent"] && !slices.Contains(agentHarnessesWithoutSubagents, harness) {
			t.Errorf("no recording of %s has a subagent", harness)
		}
	}
}

// The Router's unit tests replay the same recordings, byte for byte.
func TestAgentHarnessRecordingsMatchTheRouterCopies(t *testing.T) {
	names, err := fs.Glob(agentHarnessRecordingFiles, "testdata/agent_clients/sessions/*.json")
	if err != nil {
		t.Fatal(err)
	}
	copies, err := filepath.Glob(filepath.Join(agentHarnessRouterCopies, "*.json"))
	if err != nil {
		t.Fatal(err)
	}
	if len(copies) != len(names) {
		t.Errorf("%d recordings here and %d in %s", len(names), len(copies), agentHarnessRouterCopies)
	}
	for _, name := range names {
		data, readErr := agentHarnessRecordingFiles.ReadFile(name)
		if readErr != nil {
			t.Fatal(readErr)
		}
		routerCopy, readErr := os.ReadFile(filepath.Join(agentHarnessRouterCopies, path.Base(name)))
		if readErr != nil || !bytes.Equal(data, routerCopy) {
			t.Errorf("%s does not match its copy in %s: %v", name, agentHarnessRouterCopies, readErr)
		}
	}
}

// A replayed request is sent buffered, and the ids it names are scoped to the
// run on both its body and its headers.
func TestAgentHarnessReplayIsBufferedAndScopedToTheRun(t *testing.T) {
	raw := json.RawMessage(`{"model":"vllm-sr/auto","stream":true,"stream_options":{"include_usage":true},` +
		`"prompt_cache_key":"openclaw-00000000000000000000000000000001","messages":[{"role":"user","content":"Conversation ID: 00000000-0000-4000-8000-000000000002 ses_fixture03"}]}`)
	body, err := agentHarnessReplayBody(raw, "abcdef01")
	if err != nil {
		t.Fatal(err)
	}
	text := string(body)
	for _, want := range []string{`"stream":false`, "openclaw-abcdef01000000000000000000000001", "abcdef01-0000-4000-8000-000000000002", "ses_abcdef01x03"} {
		if !strings.Contains(text, want) {
			t.Errorf("replayed body %s lacks %s", text, want)
		}
	}
	if strings.Contains(text, "stream_options") || strings.Contains(text, "00000000-0000-4000") {
		t.Errorf("replayed body kept a recorded id or stream_options: %s", text)
	}
	if got := agentHarnessRunScoped("ses_fixture01", "abcdef01"); got != "ses_abcdef01x01" {
		t.Errorf("header id = %q", got)
	}
}

// The decision a request gets names what the Router read from it.
func TestAgentHarnessDecisionNamesTheCall(t *testing.T) {
	for expect, want := range map[agentHarnessExpect]string{
		{Harness: "pi", RequestClass: "compaction"}:                            "pi-housekeeping",
		{Harness: "opencode", Role: "main", RequestClass: "auxiliary"}:         "opencode-housekeeping",
		{Harness: "openclaw", Role: "subagent", RequestClass: "subagent"}:      "openclaw-subagent",
		{Harness: "deepseek_harness", Role: "main", RequestClass: "main"}:      "deepseek_harness-call",
		{Harness: "antigravity", Role: "subagent", RequestClass: "compaction"}: "antigravity-housekeeping",
	} {
		if got := agentHarnessDecision(expect); got != want {
			t.Errorf("%+v: decision %q, want %q", expect, got, want)
		}
	}
}
