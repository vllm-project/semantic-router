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

// agentSessionHarnessEntrypoint reaches the agent-session recipe with
// protection.identity: {}, so protection reads Codex's session-id and
// thread-id there, and not the global x-e2e-agent-session.
const agentSessionHarnessEntrypoint = "vllm-sr/agent-session-harness"

func init() {
	pkgtestcases.Register("agent-session-entrypoint-identity", pkgtestcases.TestCase{
		Priority:    pkgtestcases.P0,
		Description: "An entrypoint's protection identity replaces the global one: on the entrypoint with identity: {}, a Codex root thread and its child keep their own models, while the global session header alone is not held; on the entrypoint without one, the same Codex headers are not held",
		Tags:        []string{"session", "learning", "agent", "functional"},
		Fn:          testAgentSessionEntrypointIdentity,
	})
}

type entrypointIdentityTurn struct {
	name, model, keyword, wantModel string
	headers                         map[string]string
}

func testAgentSessionEntrypointIdentity(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	session, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer session.Close()

	run := fmt.Sprintf("entrypoint-identity-%d", time.Now().UnixNano())
	root := map[string]string{"session-id": run, "thread-id": run}
	child := map[string]string{"session-id": run, "thread-id": run + "-child"}
	elsewhere := map[string]string{"session-id": run + "-elsewhere", "thread-id": run + "-elsewhere"}
	global := map[string]string{agentSessionHeader: run + "-global"}
	harness, plain := agentSessionHarnessEntrypoint, agentSessionEntrypoint
	turns := []entrypointIdentityTurn{
		{"codex root first turn", harness, "e2e-session-plan", agentSessionFirstModel, root},
		{"codex root held turn", harness, "e2e-session-edit", agentSessionFirstModel, root},
		{"codex child first turn", harness, "e2e-session-edit", agentSessionEditModel, child},
		{"codex child held turn", harness, "e2e-session-plan", agentSessionEditModel, child},
		{"codex root after its child", harness, "e2e-session-edit", agentSessionFirstModel, root},
		{"global header first turn", harness, "e2e-session-plan", agentSessionFirstModel, global},
		{"global header is not read here", harness, "e2e-session-edit", agentSessionEditModel, global},
		{"codex on the global identity first turn", plain, "e2e-session-plan", agentSessionFirstModel, elsewhere},
		{"codex on the global identity is not held", plain, "e2e-session-edit", agentSessionEditModel, elsewhere},
	}
	seen := make([]string, 0, len(turns))
	for _, turn := range turns {
		headers := http.Header{}
		for name, value := range turn.headers {
			headers.Set(name, value)
		}
		body := map[string]interface{}{"model": turn.model, "messages": []map[string]interface{}{{"role": "user", "content": turn.keyword + " the parser change"}}}
		resp, err := runMaskingRawRequest(ctx, session, "/v1/chat/completions", body, headers)
		if err != nil {
			return fmt.Errorf("%s: %w", turn.name, err)
		}
		if resp.StatusCode != http.StatusOK {
			return fmt.Errorf("%s returned HTTP %d: %s", turn.name, resp.StatusCode, truncateString(string(resp.Body), 300))
		}
		if model := resp.Headers.Get("x-vsr-selected-model"); model != turn.wantModel {
			return fmt.Errorf("%s: model %q, want %q (trace: %s)", turn.name, model, turn.wantModel,
				truncateString(resp.Headers.Get("x-vsr-trace"), 500))
		}
		seen = append(seen, turn.name+"="+turn.wantModel)
	}
	if opts.SetDetails != nil {
		opts.SetDetails(map[string]interface{}{"turns": seen})
	}
	return nil
}
