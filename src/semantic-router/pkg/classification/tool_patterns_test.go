package classification

import (
	"slices"
	"strconv"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestToolPatternsRespectProgressAndStrictIdentity(t *testing.T) {
	x := "one two three four five six seven "
	for _, tc := range []struct {
		name, a, b, x, y string
		want             int
	}{
		{"growth", "list the active jobs", "list the active pending jobs", "none", "none", 1},
		{"coordinated", "find active jobs in a left", "find active jobs in b right", "empty", "empty", 1},
		{"ordinary sweep", "list jobs a", "list jobs b", "empty", "empty", 0},
		{"different", "first entry", "second item", "ok", "ok", 0},
		{"new information", "list the active jobs", "list the active pending jobs", "none", "found", 0},
		{"verification", "list the active jobs", "list the active pending jobs", "2 passed in 1s", "2 passed in 1s", 0},
		{"bulk diagnostics", "find active jobs in a left", "find active jobs in b right", x, x, 0},
		{"volatile id", "check", "check", x + "ab123c99", x + "ab456d88", 1},
		{"counter", "check", "check", x + "position=123", x + "position=124", 0},
		{"two changes", "check", "check", x + "a ab123c99", x + "b ab456d88", 0},
		{"status", "check", "check", x + "pending", x + "succeeded", 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var req llmprotocol.Request
			progressRun(&req, "a", tc.a, tc.x)
			p := progressRun(&req, "b", tc.b, tc.y).Progress()
			if p.ToolFeedbackPlateau != tc.want || p.RepeatedToolResults != 0 || p.ToolResultCycle != 0 {
				t.Fatalf("unexpected progress: %+v", p)
			}
		})
	}
}

func TestToolRevisitRunUsesLatestFeedbackNotJustOperationCount(t *testing.T) {
	var req llmprotocol.Request
	for i, tc := range []struct {
		op, output string
		want       int
	}{
		{"a", "ok", 0},
		{"b", "ok", 0},
		{"c", "ok", 0},
		{"b", "ok", 1},
		{"a", "ok", 2},
		{"c", "ok", 3},
		{"new", "ok", 0},
		{"a", "ok", 1},
		{"a", "ok", 0},
		{"b", "changed", 0},
		{"a", "ok", 0},
		{"b", "ok", 0},
		{"c", "ok", 0},
		{"b", "ok", 1},
		{"check", "1 passed in 0.2s", 0},
		{"c", "ok", 0},
		{"b", "ok", 0},
		{"c", "ok", 1},
		{"probe", "Error: failed", 0},
		{"b", "ok", 1},
		{"probe", "recovered", 0},
		{"c", "ok", 0},
	} {
		p := progressRun(&req, strconv.Itoa(i), tc.op, tc.output).Progress()
		if p.ToolRevisitRun != tc.want {
			t.Fatalf("step %d: %+v", i, p)
		}
		if i == 5 && (p.ToolResultCycle != 0 || p.RepeatedToolResults != 0) {
			t.Fatalf("non-periodic revisits changed existing counts: %+v", p)
		}
	}
}

func TestToolRevisitRunBoundedHistory(t *testing.T) {
	var req llmprotocol.Request
	for i := range maxPatternCalls {
		id := strconv.Itoa(i)
		req.Messages = append(req.Messages, evidenceCall(id, "inspect", id), evidenceResult(id, "ok"))
	}
	req.Messages = append(req.Messages, evidenceCall("outside", "inspect", "0"), evidenceResult("outside", "ok"))
	if p := RequestToolEvidence(&req)().Progress(); p.ToolRevisitRun != 0 {
		t.Fatalf("unbounded history: %+v", p)
	}
}

func TestToolResultCycleNeedsTwoCompleteCopies(t *testing.T) {
	var req llmprotocol.Request
	for i, op := range []string{"a", "b", "c", "a", "b", "c", "a", "b", "d"} {
		p := progressRun(&req, strconv.Itoa(i), op, op).Progress()
		if p.ToolResultCycle != []int{0, 0, 0, 0, 0, 1, 2, 3, 0}[i] {
			t.Fatalf("step %d: %+v", i, p)
		}
	}
	for _, mode := range []string{"parallel", "partial", "background", "silent", "new instruction", "changed feedback", "single operation"} {
		req = llmprotocol.Request{}
		for i, op := range []string{"a", "b", "a", "b"} {
			if mode == "single operation" {
				op = "a"
			}
			progressRun(&req, strconv.Itoa(i), op, op)
		}
		m := req.Messages
		switch mode {
		case "parallel":
			m[1], m[2] = m[2], m[1]
		case "partial":
			m[1].Content[0].ToolResult.Content = append(m[1].Content[0].ToolResult.Content, llmprotocol.Content{})
		case "background":
			for _, i := range []int{0, 4} {
				m[i].Content[0].ToolCall.Arguments = `{"background":true}`
			}
		case "silent":
			m[1], m[5] = evidenceResult("0", " "), evidenceResult("2", " ")
		case "new instruction":
			req.Messages = slices.Insert(m, 4, llmprotocol.Message{Role: llmprotocol.RoleUser})
		case "changed feedback":
			m[7] = evidenceResult("3", "ready")
		}
		if p := RequestToolEvidence(&req)().Progress(); p.ToolResultCycle != 0 || p.ToolRevisitRun != 0 {
			t.Fatalf("%s: %+v", mode, p)
		}
	}
}

func TestPlateauAcrossIdenticalInstructionsNeedsFreshCorroboration(t *testing.T) {
	const x = "one two three four five six seven "
	for _, mode := range []string{"same", "different", "extra operation", "duplicate ID", "new feedback"} {
		var req llmprotocol.Request
		for i := 0; i < 2; i++ {
			user, id, op, result := "continue", strconv.Itoa(i), "check", x+"abc12d34"
			if i == 0 {
				switch mode {
				case "different":
					user = "new request"
				case "extra operation":
					op = "other"
				case "duplicate ID":
					id = "1"
				case "new feedback":
					result = "done"
				}
			}
			req.Messages = append(req.Messages, llmprotocol.Message{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: user}}})
			if p := progressRun(&req, "a"+id, "check", result).Progress(); p.ToolFeedbackPlateau != 0 {
				t.Fatalf("no local pair yet: %+v", p)
			}
			progressRun(&req, "b"+id, "check", x+"abc23e56")
			if i == 0 {
				progressRun(&req, "c"+id, op, x+"abc34f67")
			}
		}
		p := RequestToolEvidence(&req)().Progress()
		if p.ToolFeedbackPlateau != 1+conversationBoolCount(mode == "same") || p.CompletedToolCalls != 2 || p.RepeatedToolResults != 0 {
			t.Errorf("%s: %+v", mode, p)
		}
	}
}

func TestOperationCycleSeparatesFeedbackFromActions(t *testing.T) {
	var checks llmprotocol.Request
	for i, op := range []string{"check", "verify", "check", "verify"} {
		id := strconv.Itoa(i)
		got := progressRun(&checks, id, op, "1 passed in 0."+id+"s").Progress()
		if i == 3 && got.ToolOperationCycle != 1 {
			t.Fatalf("repeated verification with unchanged status: %+v", got)
		}
	}
	for _, sequence := range []string{"ABCABCAB", "ABABAB", "ABACABAC"} {
		var req llmprotocol.Request
		for i, op := range sequence {
			id := strconv.Itoa(i)
			got := progressRun(&req, id, string(op), "sample-"+id).Progress()
			if got.ToolResultCycle != 0 || got.ToolRevisitRun != 0 {
				t.Fatalf("varying feedback matched a stable result: %+v", got)
			}
			if i == len(sequence)-1 && got.ToolOperationCycle == 0 {
				t.Fatalf("missed %s: %+v", sequence, got)
			}
		}
		if p := progressRun(&req, "new", "new", "sample").Progress(); p.ToolOperationCycle != 0 {
			t.Fatalf("new operation inherited a cycle: %+v", p)
		}
	}
	for _, mode := range []string{"stable", "verify", "recovery", "new instruction", "parallel", "incomplete", "poll", "partial cycle"} {
		var req llmprotocol.Request
		for i, op := range []string{"read", "inspect", "read", "inspect"} {
			output := "snapshot-" + strconv.Itoa(i)
			switch mode {
			case "stable":
				output = op
			case "verify":
				if i == 2 {
					output = "1 passed in 0.1s"
				}
			case "recovery":
				id := strconv.Itoa(i)
				switch i {
				case 0:
					output = "Exit code: 1\nOutput:\nfailed"
				case 2:
					output = "Exit code: 0\nOutput:\ndone"
				}
				req.Messages = append(req.Messages, evidenceCall(id, "shell", `{"cmd":"`+op+`"}`), evidenceResult(id, output))
				continue
			case "poll":
				op = "read"
			case "partial cycle":
				if i == 0 {
					continue
				}
			}
			progressRun(&req, strconv.Itoa(i), op, output)
		}
		m := req.Messages
		switch mode {
		case "new instruction":
			req.Messages = slices.Insert(m, 4, llmprotocol.Message{Role: llmprotocol.RoleUser})
		case "parallel":
			m[1], m[2] = m[2], m[1]
		case "incomplete":
			req.Messages = m[:len(m)-1]
		}
		if p := RequestToolEvidence(&req)().Progress(); p.ToolOperationCycle != 0 {
			t.Fatalf("%s: %+v", mode, p)
		}
	}
}
