package classification

import (
	"reflect"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func evidenceCall(id, name, args string) llmprotocol.Message {
	return llmprotocol.Message{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{
		Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{ID: id, Name: name, Arguments: args},
	}}}
}

func evidenceResult(id, output string) llmprotocol.Message {
	return llmprotocol.Message{Role: llmprotocol.RoleTool, Content: []llmprotocol.Content{{
		Kind: llmprotocol.ContentToolResult, ToolResult: &llmprotocol.ToolResult{CallID: id, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: output}}},
	}}}
}

func TestToolEvidencePairsCompletedCallsInIssueOrder(t *testing.T) {
	msgs := []llmprotocol.Message{
		evidenceCall("a", "read", `{"file_path":"alpha"}`), evidenceCall("b", "read", `{"file_path":"beta"}`),
		evidenceResult("b", "contents of beta"), evidenceResult("a", "contents of alpha"),
		evidenceCall("c", "read", `{"file_path":"pending"}`), evidenceResult("unknown", "orphan"),
	}
	result := RequestToolEvidence(&llmprotocol.Request{Messages: msgs})()
	calls := result.last(2)
	if len(calls) != 2 || calls[0].Target != "alpha" || calls[0].Result != "contents of alpha" ||
		calls[1].Target != "beta" || calls[1].Result != "contents of beta" || len(result.last(1)) != 1 || !reflect.DeepEqual(result.last(1)[0], calls[1]) {
		t.Fatalf("paired calls: %+v", calls)
	}
	if !result.incomplete(config.SystemOneInput{RecentToolCalls: 2}) {
		t.Fatal("orphan result requires incomplete coverage")
	}
	msgs = append(msgs, evidenceResult("b", "duplicate result"), evidenceCall("a", "read", `{"file_path":"duplicate"}`))
	if got := RequestToolEvidence(&llmprotocol.Request{Messages: msgs})(); len(got.calls) != 0 || !got.unpaired {
		t.Fatalf("ambiguous IDs: %+v", got)
	}
}

func TestToolEvidenceRetainsOnlyUnresolvedVerification(t *testing.T) {
	var request llmprotocol.Request
	run := func(id, args, output string) *ToolEvidence {
		request.Messages = append(request.Messages, evidenceCall(id, "bash", args), evidenceResult(id, output))
		return RequestToolEvidence(&request)()
	}
	const a = `{"command":"grep -n Frechet src.py"}`
	run("a", a, `Error: invalid arguments: missing required property "description"`)
	result := run("retry", `{"description":"Locate the definition","command":"grep -n Frechet src.py"}`, "1046:class Frechet")
	if len(result.active) != 0 || result.last(2)[0].Outcome != "recovered" {
		t.Fatalf("successful corrected retry: %+v", result)
	}
	const fail = "1 failed, 2 passed in 0.21s"
	const pass = "3 passed in 0.21s"
	run("test-a", `{"command":"python -m pytest -q test_a.py","cwd":"/one"}`, fail)
	run("test-b", `{"command":"python -m pytest -q test_b.py","cwd":"/one"}`, fail)
	run("read", `{"command":"cat notes","description":"read notes"}`, "***Test Failed*** 23 failures.")
	run("otherdir", `{"command":"python -m pytest -v test_a.py","cwd":"/two"}`, pass)
	result = run("pass-a", `{"command":"python -m pytest -v test_a.py","cwd":"/one"}`, pass)
	if len(result.active) != 1 || result.active[0].Target != "python -m pytest -q test_b.py" {
		t.Fatalf("other test retained: %+v", result.active)
	}
	const doc = `{"command":"python -m doctest module.py | tail -10; echo EXIT: $?"}`
	run("doc", doc, "***Test Failed*** 23 failures.\nEXIT: 0\n")
	result = run("edit", `{"command":"echo edited"}`, "edited")
	if len(result.active) != 2 || result.active[1].Outcome != "test_failed" {
		t.Fatalf("masked doctest: %+v", result.active)
	}
	result = run("doc-pass", doc, "23 passed and 0 failed.\nEXIT: 0\n")
	if len(result.active) != 1 || result.active[0].Outcome != "test_failed" {
		t.Fatalf("targeted doctest pass: %+v", result.active)
	}
}

func TestToolEvidenceConcurrentRetryCannotClearFailure(t *testing.T) {
	const op = `{"command":"grep word file","description":"Locate word"}`
	request := &llmprotocol.Request{Messages: []llmprotocol.Message{
		evidenceCall("first", "bash", op), evidenceCall("parallel", "bash", op),
		evidenceResult("first", "(no output)\n[exit code: 1]"), evidenceResult("parallel", "line"),
	}}
	result := RequestToolEvidence(request)()
	if len(result.active) != 1 {
		t.Fatalf("concurrent success cleared failure: %+v", result)
	}
	request.Messages = append(request.Messages, evidenceCall("retry", "bash", op), evidenceResult("retry", "line"))
	result = RequestToolEvidence(request)()
	if len(result.active) != 0 {
		t.Fatalf("completed retry: %+v", result)
	}
}

func TestToolEvidencePairsListTargets(t *testing.T) {
	r := &llmprotocol.Request{Messages: []llmprotocol.Message{
		evidenceCall("search", "web_search", `{"queries":["integral","limit"],"token":"excluded"}`),
		evidenceCall("todo", "todo_write", `{"todos":[{"content":"verify integral","status":"pending"}]}`),
		evidenceResult("todo", "saved"), evidenceResult("search", "results"),
	}}
	got := RequestToolEvidence(r)().last(2)
	if len(got) != 2 || got[0].Target != `["integral","limit"]` || got[0].Result != "results" ||
		got[1].Target != `[{"content":"verify integral","status":"pending"}]` || got[1].Result != "saved" {
		t.Fatalf("paired list targets: %+v", got)
	}
}

func TestToolEvidencePreservesTheMeaningOfArguments(t *testing.T) {
	call := func(name, args string) toolAction {
		return describeToolCall(&llmprotocol.ToolCall{Name: name, Arguments: args})
	}
	if call("create_issue", `{"description":"A"}`).operation == call("create_issue", `{"description":"B"}`).operation {
		t.Fatal("distinct issue descriptions collapsed")
	}
	if call("bash", `{"command":"make","timeout":30}`).operation != call("bash", `{"command":"make","description":"retry","timeout":60}`).operation {
		t.Fatal("foreground timeout changed the command identity")
	}
	const args = `{"command":"pytest tests/a.py","description":"run verification"}`
	req := &llmprotocol.Request{Messages: []llmprotocol.Message{
		evidenceCall("1", "bash", args), evidenceResult("1", "1 failed in 0.2s"),
		evidenceCall("2", "bash", args), evidenceResult("2", "1 skipped, 1 passed in 0.2s"),
	}}
	if got := RequestToolEvidence(req)(); len(got.active) != 1 || got.active[0].Outcome != "test_failed" {
		t.Fatalf("incomplete rerun: %+v", got)
	}
	const silent = `{"command":"python -m doctest a.py","description":"check doctests"}`
	req.Messages = append(req.Messages, evidenceCall("3", "bash", silent), evidenceResult("3", "***Test Failed*** 1 failure."), evidenceCall("4", "bash", silent), evidenceResult("4", "(no output)"))
	if got := RequestToolEvidence(req)(); len(got.active) != 1 || got.active[0].Target != "pytest tests/a.py" {
		t.Fatalf("silent passing doctest: %+v", got)
	}
}

func TestToolEvidenceExcludesHiddenAndUnselectedInput(t *testing.T) {
	req := &llmprotocol.Request{Messages: []llmprotocol.Message{evidenceCall("1", "read", `{"path":"module"}`), evidenceResult("1", "visible")}}
	result := req.Messages[1].Content[0].ToolResult
	result.Content = append(result.Content, llmprotocol.Content{Kind: llmprotocol.ContentReasoning, Text: "private"})
	view := RequestToolEvidence(req)
	input := config.SystemOneInput{RecentToolCalls: 2}
	if view().calls[0].Result != "visible" || !view().incomplete(input) {
		t.Fatalf("non-text result: %+v", view())
	}
	read := false
	rule := config.SystemOneRule{Input: config.SystemOneInput{Request: &read, ActiveToolFailures: true}}
	reading := systemOneReading{request: "excluded", toolEvidence: view}
	if reading.hasInput(rule) || reading.state(rule).State != "" {
		t.Fatal("a failure-only rule read the current user turn")
	}
}
