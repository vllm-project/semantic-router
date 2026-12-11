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

func init() {
	pkgtestcases.Register("protection-conversation-alone", pkgtestcases.TestCase{
		Description: "Under scope conversation a client that sends x-conversation-id and no session id is held like a session: its next turn keeps the held model",
		Tags:        []string{"router-replay", "functional", "session", "learning"},
		Fn:          testProtectionConversationAlone,
	})
}

func testProtectionConversationAlone(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	public, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer public.Close()
	management, err := fixtures.OpenRouterAPISession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer management.Close()
	return runProtectionConversationAlone(ctx, public.BaseURL(), management.BaseURL(), "router-replay-e2e-operator-token")
}

func runProtectionConversationAlone(ctx context.Context, public, management, token string) error {
	client := &http.Client{Timeout: 45 * time.Second}
	conversation := fmt.Sprintf("conversation-alone-e2e-%d", time.Now().UnixNano())
	const held = "openai/gpt-oss-20b"

	turn := func(keyword string) (releaseReplayRecord, error) {
		headers := map[string]string{"x-conversation-id": conversation, "x-authz-user-id": "conversation-e2e-user"}
		body, respHeaders, err := gateHTTPRequest(ctx, client, http.MethodPost, public+"/v1/chat/completions", "", map[string]any{
			"model": "vllm-sr/auto", "max_tokens": 16, "messages": []map[string]string{{"role": "user", "content": keyword}},
		}, headers)
		if err != nil {
			return releaseReplayRecord{}, err
		}
		reply, err := gateBackendReply(body, respHeaders)
		if err != nil {
			return releaseReplayRecord{}, err
		}
		record, err := waitSessionReplay(ctx, client, management, token, conversation, reply.replayID, func(r releaseReplayRecord) string { return r.ID })
		if err != nil {
			return releaseReplayRecord{}, fmt.Errorf("the turn was not filed under its conversation: %w", err)
		}
		if record.SelectedModel != reply.selected || record.ResponseStatus != http.StatusOK {
			return record, fmt.Errorf("routed model %q and replay disagree: %+v", reply.selected, record)
		}
		return record, nil
	}

	seed, err := turn("session-gate-seed")
	if err != nil {
		return err
	}
	if seed.SelectedModel != held {
		return fmt.Errorf("seed selected %q, want %q", seed.SelectedModel, held)
	}
	next, err := turn("session-gate-next")
	if err != nil {
		return err
	}
	if next.SelectedModel != held {
		return fmt.Errorf("the conversation was not held without a session id: %+v", next)
	}
	return nil
}
