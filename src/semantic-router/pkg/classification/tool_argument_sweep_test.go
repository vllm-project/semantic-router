package classification

import (
	"fmt"
	"strconv"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestToolArgumentSweep(t *testing.T) {
	var req llmprotocol.Request
	var keys []string
	for i, arg := range []string{
		`{"opts":{"tags":["blue",1]},"q":"find things"}`,
		`{"q":"find things","opts":{"tags":["blue",2]}}`,
		`{"opts":{"tags":["blue",3]},"q":"find things"}`,
		`{"opts":{"tags":["blue",4]},"q":"find things"}`,
	} {
		id := strconv.Itoa(i)
		req.Messages = append(req.Messages, evidenceCall(id, "lookup", arg), evidenceResult(id, "unchanged"))
		e := RequestToolEvidence(&req)()
		p := e.Progress()
		keys = append(keys, p.BatchKey)
		if p.ToolArgumentSweep != i || p.RepeatedToolResults != 0 || p.RepairFailures != 0 {
			t.Fatalf("call %d: %+v", i, p)
		}
	}
	req.Messages = append(req.Messages, evidenceCall("next", "lookup", `{"opts":{"tags":["blue",5]},"q":"find things"}`), evidenceResult("next", "changed"))
	e := RequestToolEvidence(&req)()
	if e.Progress().ToolArgumentSweep != 0 || !e.FeedbackSince(keys[2]).NewObservation {
		t.Fatal("fresh feedback must break the sweep")
	}
}

func TestToolArgumentSweepBoundaries(t *testing.T) {
	arg := func(n int) string { return fmt.Sprintf(`{"query":"range %d"}`, n) }
	for _, tc := range []struct {
		name, a, b string
	}{
		{"one operand", `{"id":1}`, `{"id":2}`},
		{"keys", `{"a":"test x"}`, `{"b":"test y"}`},
		{"number to text", `{"q":"find","n":1}`, `{"q":"find","n":"2"}`},
		{"two fields", `{"q":"find a 1"}`, `{"q":"find b 2"}`},
		{"array boundary", `{"q":["a b","c"]}`, `{"q":["a","b d"]}`},
		{"invalid", arg(1), arg(2) + "{}"},
		{"background", `{"q":"range 1","background":true}`, `{"q":"range 2","background":true}`},
		{"async", `{"q":"range 1","run_in_background":true}`, `{"q":"range 2","run_in_background":true}`},
	} {
		req := llmprotocol.Request{Messages: []llmprotocol.Message{
			evidenceCall("a", "read", tc.a), evidenceResult("a", "ack"),
			evidenceCall("b", "read", tc.b), evidenceResult("b", "ack"),
		}}
		if RequestToolEvidence(&req)().Progress().ToolArgumentSweep != 0 {
			t.Errorf("unexpected sweep: %s", tc.name)
		}
	}
	for _, tc := range []string{"status", "parallel", "blank", "other", "namespace", "kind", "partial", "user", "orphan", "long", "assistant"} {
		msgs := []llmprotocol.Message{
			evidenceCall("a", "read", arg(1)), evidenceResult("a", "ok"),
			evidenceCall("b", "read", arg(2)), evidenceResult("b", "ok"),
		}
		b, result := msgs[2].Content[0].ToolCall, msgs[3].Content[0].ToolResult
		switch tc {
		case "status":
			result.IsError = new(bool)
			*result.IsError = true
		case "parallel":
			msgs[1], msgs[2] = msgs[2], msgs[1]
		case "blank":
			msgs[1], msgs[3] = evidenceResult("a", " "), evidenceResult("b", " ")
		case "other":
			b.Name = "write"
		case "namespace":
			b.Namespace = "other"
		case "kind":
			b.Kind = llmprotocol.ToolKindCustom
		case "partial":
			result.Content = append(result.Content, llmprotocol.Content{})
		case "user":
			msgs = append(msgs[:2:2], append([]llmprotocol.Message{{Role: llmprotocol.RoleUser}}, msgs[2:]...)...)
		case "orphan":
			result.CallID = "missing"
		case "long":
			v := strings.Repeat("x", 2000)
			msgs[1], msgs[3] = evidenceResult("a", v+"1"+v), evidenceResult("b", v+"2"+v)
		case "assistant":
			msgs = append(msgs, llmprotocol.Message{Role: llmprotocol.RoleAssistant})
		}
		if RequestToolEvidence(&llmprotocol.Request{Messages: msgs})().Progress().ToolArgumentSweep != 0 {
			t.Errorf("unexpected sweep: %s", tc)
		}
	}
}

func TestToolArgumentSweepDoesNotCombineSlotsOrRevisits(t *testing.T) {
	var req llmprotocol.Request
	for i, query := range []string{"look x 1", "look x 2", "look x 1", "look y 1", "look y 1"} {
		id := strconv.Itoa(i)
		req.Messages = append(req.Messages, evidenceCall(id, "lookup", `{"text":"`+query+`"}`), evidenceResult(id, "busy"))
		p := RequestToolEvidence(&req)().Progress()
		if p.ToolArgumentSweep > 1 || (i == 4 && (p.ToolArgumentSweep != 0 || p.RepeatedToolResults != 1)) {
			t.Fatalf("at %d: %+v", i, p)
		}
	}
}
