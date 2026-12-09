package testcases

import (
	"context"
	"fmt"
	"net/http"
	"time"

	"k8s.io/client-go/kubernetes"

	"github.com/vllm-project/semantic-router/e2e/pkg/fixtures"
	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

// codexCheckpointPrompt opens the last user message of the tool-less call
// Codex compacts a thread with.
const codexCheckpointPrompt = "You are performing a CONTEXT CHECKPOINT COMPACTION."

func init() {
	pkgtestcases.Register("agent-session-codex-side-calls", pkgtestcases.TestCase{
		Priority:    pkgtestcases.P1,
		Description: "A Codex compaction is held under a key of its own class: it gets its decision's own model, not the model its session holds, and the session keeps that model after it",
		Tags:        []string{"session", "learning", "agent", "codex", "functional"},
		Fn:          testAgentSessionCodexSideCalls,
	})
}

func codexResponsesBody(texts ...string) map[string]interface{} {
	input := make([]map[string]interface{}, 0, len(texts))
	for index, text := range texts {
		role, part := "user", "input_text"
		if index%2 == 1 {
			role, part = "assistant", "output_text"
		}
		input = append(input, map[string]interface{}{
			"type": "message", "role": role,
			"content": []map[string]interface{}{{"type": part, "text": text}},
		})
	}
	return map[string]interface{}{"model": agentSessionEntrypoint, "input": input, "store": false}
}

func testAgentSessionCodexSideCalls(
	ctx context.Context,
	client *kubernetes.Clientset,
	opts pkgtestcases.TestCaseOptions,
) error {
	session, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer session.Close()

	id := fmt.Sprintf("codex-side-calls-%d", time.Now().UnixNano())
	// The root thread of a Codex session sends its own id as both session-id
	// and thread-id; the profile keys protection on agentSessionHeader.
	headers := http.Header{agentSessionHeader: {id}, "session-id": {id}, "thread-id": {id}}
	plan := "e2e-session-plan the parser change"
	answer := "Plan: split the tokenizer from the parser."
	turns := []struct {
		name         string
		body         map[string]interface{}
		wantDecision string
		wantModel    string
	}{
		{name: "instruction", body: codexResponsesBody(plan), wantDecision: "session_plan", wantModel: agentSessionFirstModel},
		// The compaction matches the edit decision. Under the session's key it
		// would keep the plan's model; under its own key it gets the edit
		// decision's first model.
		{
			name:         "compaction",
			body:         codexResponsesBody(plan, answer, codexCheckpointPrompt+" e2e-session-edit Summarize the conversation so far."),
			wantDecision: "session_edit", wantModel: agentSessionEditModel,
		},
		{
			name:         "next instruction",
			body:         codexResponsesBody(plan, answer, "e2e-session-edit the parser change"),
			wantDecision: "session_edit", wantModel: agentSessionFirstModel,
		},
	}
	seen := make([]string, 0, len(turns))
	for _, turn := range turns {
		resp, err := runMaskingRawRequest(ctx, session, "/v1/responses", turn.body, headers)
		if err != nil {
			return fmt.Errorf("%s: %w", turn.name, err)
		}
		if resp.StatusCode != http.StatusOK {
			return fmt.Errorf("%s returned HTTP %d: %s", turn.name, resp.StatusCode, truncateString(string(resp.Body), 300))
		}
		decision := resp.Headers.Get("x-vsr-selected-decision")
		model := resp.Headers.Get("x-vsr-selected-model")
		if decision != turn.wantDecision || model != turn.wantModel {
			return fmt.Errorf("%s: decision %q model %q, want %q %q (trace: %s)",
				turn.name, decision, model, turn.wantDecision, turn.wantModel,
				truncateString(resp.Headers.Get(traceHeader), 500))
		}
		seen = append(seen, turn.name+"="+model)
	}
	if opts.SetDetails != nil {
		opts.SetDetails(map[string]interface{}{"turns": seen})
	}
	return nil
}
