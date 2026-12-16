package extproc

import (
	"strconv"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

func TestReplayToolTurnIsolatesPolicyHistories(t *testing.T) {
	progress := toolTurnWindowRouter(t, 2, "progress")
	repair := toolTurnWindowRouter(t, 1, "repair")
	steps := []claudeCodeStep{readPassed, readPassed, editApplied, readPassed}
	for i := range steps {
		body := mustToolLoopJSON(t, map[string]any{
			"model": "vllm-sr/auto", "max_tokens": 64, "messages": claudeCodeMessages(steps[:i+1]),
		})
		req, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.AnthropicMessagesV1, body)
		if err != nil {
			t.Fatal(err)
		}
		for _, tc := range []struct {
			name    string
			router  *OpenAIRouter
			models  []string
			actions []string
		}{
			{"progress", progress, []string{"worker", "premium", "worker", "worker"}, []string{"evaluate", "open", "evaluate", "evaluate"}},
			{"repair", repair, []string{"worker", "premium", "premium", "worker"}, []string{"evaluate", "open", "hold", "evaluate"}},
		} {
			_, model, d, err := tc.router.ReplayToolTurn(req.Model, tc.name, tc.name+strconv.Itoa(i), &req)
			if err != nil || d == nil || !d.Committed || d.Sequence != i+1 || model != tc.models[i] || d.Action != tc.actions[i] {
				t.Fatalf("%s turn %d: model=%s state=%+v err=%v", tc.name, i+1, model, d, err)
			}
			if tc.name == "progress" && i == 2 && d.Exit != "changed_feedback" {
				t.Fatalf("early release was lost: %+v", d)
			}
		}
	}
}
