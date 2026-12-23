package classification

import (
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestToolTimeoutRequiresExplicitResult(t *testing.T) {
	for _, tc := range []struct {
		text string
		want int
	}{
		{"[timed out after 500ms]", 1},
		{"log\n[timed out after 100ms]\n[killed by signal: KILL]", 1},
		{`{"ok":false,"timed_out":true}`, 1},
		{`{"ok":false,"error":{"code":"timeout"}}`, 1},
		{`Error: {"error":{"status":"DEADLINE_EXCEEDED"}}`, 1},
		{`{"ok":true,"timed_out":true}`, 0},
		{`{"timed_out":true}`, 0},
		{`{"ok":false,"timed_out":false,"error":{"code":"timeout"}}`, 0},
		{`{"ok":false,"timed_out":true,"error":{"status":"UNAVAILABLE"}}`, 0},
		{`{"ok":false,"error":{"message":"timeout"}}`, 0},
		{`{"ok":false,"error":{"code":"timeout"}} trailing log`, 0},
		{`{"ok":false,"records":[{"timed_out":true}]}`, 0},
		{"TimeoutError: in source", 0},
		{"[exit code: 124]", 0},
		{"[timed out after 500ms]\nmore output", 0},
		{"[tool execution: first_exit_code=124 exit_code=0 elapsed_ms=2010]", 0},
	} {
		r := &llmprotocol.Request{Messages: []llmprotocol.Message{
			evidenceCall("q", "search", `{"timeout":5}`), evidenceResult("q", tc.text),
		}}
		p := RequestToolEvidence(r)().Progress()
		if p.ToolTimeouts != tc.want {
			t.Fatalf("%q: %+v", tc.text, p)
		}
		if got := progressRun(r, "r", "timeout 2 build | head", "done").Progress(); got.ToolTimeouts != 0 {
			t.Fatalf("old timeout: %+v", got)
		}
	}
}

func TestToolTimeoutUsesPairedErrorFlag(t *testing.T) {
	for _, tc := range []struct {
		failed, background bool
		want               int
	}{{true, false, 1}, {false, false, 0}, {true, true, 0}} {
		args := "{}"
		if tc.background {
			args = `{"background":true}`
		}
		reply := evidenceResult("q", `{"error":{"status":"DEADLINE_EXCEEDED"}}`)
		reply.Content[0].ToolResult.IsError = &tc.failed
		req := &llmprotocol.Request{Messages: []llmprotocol.Message{evidenceCall("q", "lookup", args), reply}}
		if got := RequestToolEvidence(req)().Progress().ToolTimeouts; got != tc.want {
			t.Fatalf("failed=%v background=%v: %d", tc.failed, tc.background, got)
		}
	}
}

func TestToolTimeoutSurvivesHistoricalOrphan(t *testing.T) {
	r := &llmprotocol.Request{Messages: []llmprotocol.Message{evidenceResult("orphan", "[timed out after 500ms]")}}
	if p := RequestToolEvidence(r)().Progress(); !p.Incomplete || p.ToolTimeouts != 0 {
		t.Fatalf("orphan: %+v", p)
	}
	r.Messages = append(r.Messages, llmprotocol.Message{Role: llmprotocol.RoleUser})
	if p := progressRun(r, "q", "anything", "[timed out after 500ms]").Progress(); p.Incomplete || p.ToolTimeouts != 1 {
		t.Fatalf("timeout: %+v", p)
	}
}
