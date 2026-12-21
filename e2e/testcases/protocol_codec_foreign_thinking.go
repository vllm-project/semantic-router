package testcases

import (
	"context"
	"fmt"
	"net/http"
	"regexp"
	"strings"
	"time"

	"k8s.io/client-go/kubernetes"

	"github.com/vllm-project/semantic-router/e2e/pkg/fixtures"
	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

func init() {
	pkgtestcases.Register("protocol-codec-foreign-thinking", pkgtestcases.TestCase{
		Description: "A Messages session that moves between two Claude-like models, buffered and streamed, sends each model only the thinking it signed itself in earlier turns: the model that refuses another model's thinking with an empty 500 answers, and the first model gets its own thinking back",
		Tags:        []string{"protocol-codec", "response-api", "streaming", "reasoning"},
		Fn:          testForeignThinking,
	})
}

// The provider simulator's signed-thinking fixture
// (tools/test/services/provider-mocker): each model signs its thinking, counts
// the thinking blocks of its own it gets back, and answers an empty 500 to a
// block another model signed.
const (
	foreignThinkingMarker = "__mock_signed_thinking__"
	foreignThinkingOpus   = "mock/claude-opus"
	foreignThinkingFable  = "mock/claude-fable"
)

var foreignThinkingSignatureRef = regexp.MustCompile(`"signature":"(mock-signature-[^"]+)"`)

type foreignThinkingTurn struct {
	signature, text string
}

func foreignThinkingRequest(model string, stream bool, history []foreignThinkingTurn, instruction string) map[string]any {
	messages := []any{map[string]any{"role": "user", "content": "Price the deal. " + foreignThinkingMarker}}
	for _, turn := range history {
		messages = append(messages,
			map[string]any{"role": "assistant", "content": []any{
				map[string]any{"type": "thinking", "thinking": "Checking the answer.", "signature": turn.signature},
				map[string]any{"type": "text", "text": turn.text},
			}},
			map[string]any{"role": "user", "content": instruction + " " + foreignThinkingMarker},
		)
	}
	return map[string]any{"model": model, "max_tokens": 256, "stream": stream, "messages": messages}
}

func testForeignThinking(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	session, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer session.Close()

	details := map[string]any{}
	for _, stream := range []bool{false, true} {
		name := fmt.Sprintf("stream=%t", stream)
		headers := map[string]string{"x-vsr-session-id": fmt.Sprintf("foreign-thinking-%d", time.Now().UnixNano())}
		send := func(model string, history []foreignThinkingTurn, instruction, want string) (foreignThinkingTurn, error) {
			response, err := sendProtocolMatrixRaw(ctx, session, "/v1/messages", foreignThinkingRequest(model, stream, history, instruction), stream, headers)
			if err != nil {
				return foreignThinkingTurn{}, err
			}
			body := string(response.Body)
			if response.StatusCode != http.StatusOK || !strings.Contains(body, want) {
				return foreignThinkingTurn{}, fmt.Errorf("%s returned HTTP %d, want 200 with %q: %s", model, response.StatusCode, want, truncateString(body, 400))
			}
			match := foreignThinkingSignatureRef.FindStringSubmatch(body)
			if match == nil {
				return foreignThinkingTurn{}, fmt.Errorf("%s's answer carries no signed thinking: %s", model, truncateString(body, 400))
			}
			return foreignThinkingTurn{signature: match[1], text: want}, nil
		}
		opus, err := send(foreignThinkingOpus, nil, "", "thinking verified: 0 own block(s)")
		if err != nil {
			return fmt.Errorf("%s first turn: %w", name, err)
		}
		fable, err := send(foreignThinkingFable, []foreignThinkingTurn{opus}, "That's wrong. Try again.", "thinking verified: 0 own block(s)")
		if err != nil {
			return fmt.Errorf("%s escalation to the second model: %w", name, err)
		}
		if _, err = send(foreignThinkingOpus, []foreignThinkingTurn{opus, fable}, "Once more.", "thinking verified: 1 own block(s)"); err != nil {
			return fmt.Errorf("%s back to the first model: %w", name, err)
		}
		details[name] = []string{opus.signature, fable.signature}
	}
	if opts.SetDetails != nil {
		opts.SetDetails(map[string]any{"signatures": details})
	}
	return nil
}
