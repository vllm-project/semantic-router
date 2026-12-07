package testcases

import (
	"context"
	"fmt"
	"net/http"
	"strings"
	"time"

	"k8s.io/client-go/kubernetes"

	"github.com/vllm-project/semantic-router/e2e/pkg/fixtures"
	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

// The masking profile's agent-session recipe holds the decision on tool
// turns; a held turn's x-vsr-trace learning member records it.
const (
	toolTurnHoldAction = "action=hold_decision"
	toolTurnHoldReason = "reason=tool_loop_continuation"
)

func init() {
	pkgtestcases.Register("agent-session-holds-decision-on-tool-turns", pkgtestcases.TestCase{
		Priority:    pkgtestcases.P1,
		Description: "On Chat, Responses and Messages, a tool turn of a session keeps the decision and model of the instruction that started the tool loop without evaluating the turn again, and the session's next instruction is evaluated again",
		Tags:        []string{"session", "learning", "agent", "functional"},
		Fn:          testAgentSessionHoldsDecisionOnToolTurns,
	})
}

// toolTurnSession builds the requests of one agent session in a client
// protocol: the instruction, the instruction's tool turn, and a next
// instruction after the loop's answer.
type toolTurnSession struct {
	instruction     func(text string) map[string]interface{}
	toolTurn        func(text string) map[string]interface{}
	nextInstruction func(text, next string) map[string]interface{}
}

var toolTurnReadFile = map[string]interface{}{
	"type":       "object",
	"properties": map[string]interface{}{"path": map[string]interface{}{"type": "string"}},
}

func chatToolTurnMessages(text string) []map[string]interface{} {
	return []map[string]interface{}{
		{"role": "user", "content": text},
		{"role": "assistant", "content": nil, "tool_calls": []map[string]interface{}{{
			"id": "call_1", "type": "function",
			"function": map[string]interface{}{"name": "read_file", "arguments": `{"path":"parser.go"}`},
		}}},
		{"role": "tool", "tool_call_id": "call_1", "content": "parser.go: 120 lines"},
	}
}

func responsesToolTurnInput(text string) []map[string]interface{} {
	return []map[string]interface{}{
		{"type": "message", "role": "user", "content": []map[string]interface{}{{"type": "input_text", "text": text}}},
		{"type": "function_call", "call_id": "call_1", "name": "read_file", "arguments": `{"path":"parser.go"}`},
		{"type": "function_call_output", "call_id": "call_1", "output": "parser.go: 120 lines"},
	}
}

func messagesToolTurnMessages(text string) []map[string]interface{} {
	return []map[string]interface{}{
		{"role": "user", "content": text},
		{"role": "assistant", "content": []map[string]interface{}{{
			"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": map[string]interface{}{"path": "parser.go"},
		}}},
		{"role": "user", "content": []map[string]interface{}{{
			"type": "tool_result", "tool_use_id": "toolu_1", "content": "parser.go: 120 lines",
		}}},
	}
}

var toolTurnSessions = map[string]toolTurnSession{
	"/v1/chat/completions": {
		instruction: agentSessionBodies["/v1/chat/completions"],
		toolTurn: func(text string) map[string]interface{} {
			return chatToolTurnBody(chatToolTurnMessages(text))
		},
		nextInstruction: func(text, next string) map[string]interface{} {
			return chatToolTurnBody(append(chatToolTurnMessages(text),
				map[string]interface{}{"role": "assistant", "content": "parser.go has 120 lines."},
				map[string]interface{}{"role": "user", "content": next}))
		},
	},
	"/v1/responses": {
		instruction: agentSessionBodies["/v1/responses"],
		toolTurn: func(text string) map[string]interface{} {
			return responsesToolTurnBody(responsesToolTurnInput(text))
		},
		nextInstruction: func(text, next string) map[string]interface{} {
			return responsesToolTurnBody(append(responsesToolTurnInput(text),
				map[string]interface{}{"type": "message", "role": "assistant", "content": []map[string]interface{}{{"type": "output_text", "text": "parser.go has 120 lines."}}},
				map[string]interface{}{"type": "message", "role": "user", "content": []map[string]interface{}{{"type": "input_text", "text": next}}}))
		},
	},
	"/v1/messages": {
		instruction: agentSessionBodies["/v1/messages"],
		toolTurn: func(text string) map[string]interface{} {
			return messagesToolTurnBody(messagesToolTurnMessages(text))
		},
		nextInstruction: func(text, next string) map[string]interface{} {
			return messagesToolTurnBody(append(messagesToolTurnMessages(text),
				map[string]interface{}{"role": "assistant", "content": "parser.go has 120 lines."},
				map[string]interface{}{"role": "user", "content": next}))
		},
	},
}

func chatToolTurnBody(messages []map[string]interface{}) map[string]interface{} {
	return map[string]interface{}{
		"model":    agentSessionEntrypoint,
		"messages": messages,
		"tools": []map[string]interface{}{{"type": "function", "function": map[string]interface{}{
			"name": "read_file", "parameters": toolTurnReadFile,
		}}},
	}
}

func responsesToolTurnBody(input []map[string]interface{}) map[string]interface{} {
	return map[string]interface{}{
		"model": agentSessionEntrypoint,
		"input": input,
		"tools": []map[string]interface{}{{"type": "function", "name": "read_file", "parameters": toolTurnReadFile}},
	}
}

func messagesToolTurnBody(messages []map[string]interface{}) map[string]interface{} {
	return map[string]interface{}{
		"model":      agentSessionEntrypoint,
		"max_tokens": 64,
		"messages":   messages,
		"tools":      []map[string]interface{}{{"name": "read_file", "input_schema": toolTurnReadFile}},
	}
}

func testAgentSessionHoldsDecisionOnToolTurns(
	ctx context.Context,
	client *kubernetes.Clientset,
	opts pkgtestcases.TestCaseOptions,
) error {
	session, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer session.Close()

	var seen []string
	for _, path := range []string{"/v1/chat/completions", "/v1/responses", "/v1/messages"} {
		turns, err := runToolTurnHoldSession(ctx, session, path)
		if err != nil {
			return fmt.Errorf("%s: %w", path, err)
		}
		seen = append(seen, turns...)
	}
	if opts.SetDetails != nil {
		opts.SetDetails(map[string]interface{}{"turns": seen})
	}
	return nil
}

func runToolTurnHoldSession(ctx context.Context, session *fixtures.ServiceSession, path string) ([]string, error) {
	bodies := toolTurnSessions[path]
	headers := http.Header{agentSessionHeader: {fmt.Sprintf("tool-turn-hold-%s-%d", strings.TrimPrefix(path, "/v1/"), time.Now().UnixNano())}}
	plan := "e2e-session-plan the parser change"
	turns := []struct {
		name         string
		body         map[string]interface{}
		wantDecision string
		held         bool
	}{
		{name: "instruction", body: bodies.instruction(plan), wantDecision: "session_plan"},
		{name: "tool turn", body: bodies.toolTurn(plan), wantDecision: "session_plan", held: true},
		// A new instruction is evaluated again; session protection still
		// keeps the model, which the edit decision allows.
		{name: "next instruction", body: bodies.nextInstruction(plan, "e2e-session-edit the parser change"), wantDecision: "session_edit"},
	}
	seen := make([]string, 0, len(turns))
	for _, turn := range turns {
		resp, err := runMaskingRawRequest(ctx, session, path, turn.body, headers)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", turn.name, err)
		}
		if resp.StatusCode != http.StatusOK {
			return nil, fmt.Errorf("%s returned HTTP %d: %s", turn.name, resp.StatusCode, truncateString(string(resp.Body), 300))
		}
		decision := resp.Headers.Get("x-vsr-selected-decision")
		model := resp.Headers.Get("x-vsr-selected-model")
		trace := resp.Headers.Get(traceHeader)
		held := strings.Contains(trace, toolTurnHoldAction) && strings.Contains(trace, toolTurnHoldReason)
		if decision != turn.wantDecision || model != agentSessionFirstModel || held != turn.held {
			return nil, fmt.Errorf("%s: decision %q model %q held %t, want %q %q held %t (trace: %s)",
				turn.name, decision, model, held, turn.wantDecision, agentSessionFirstModel, turn.held,
				truncateString(trace, 500))
		}
		seen = append(seen, fmt.Sprintf("%s %s=%s held=%t", path, turn.name, decision, held))
	}
	return seen, nil
}
