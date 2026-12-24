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
	pkgtestcases.Register("protocol-codec-tool-call-extra-content", pkgtestcases.TestCase{
		Description: "Gemini's thought signature in a tool call's extra_content comes back to the model that gave it: a Chat client receives the field and may return it, and Chat, Responses and Messages clients that do not have it, buffered and streamed, continue because the Router restores it for their session",
		Tags:        []string{"protocol-codec", "response-api", "streaming", "tools"},
		Fn:          testToolCallExtraContent,
	})
}

// The provider simulator's signed tool-call fixture with this marker puts the
// signature in extra_content, and answers a later request without it with 400.
const extraContentMarker = "__mock_extra_content__"

var extraContentToolCallIDRef = regexp.MustCompile(`"(?:id|call_id)":\s*"((?:call_|toolu_)[0-9A-Za-z_-]+)"`)

func testToolCallExtraContent(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	session, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer session.Close()

	for _, protocol := range signedToolCallClients(signedToolCallMarker + " " + extraContentMarker) {
		for _, stream := range []bool{false, true} {
			if err := checkToolCallExtraContent(ctx, session, protocol, stream); err != nil {
				return fmt.Errorf("%s stream=%t: %w", protocol.path, stream, err)
			}
		}
	}
	return nil
}

func checkToolCallExtraContent(ctx context.Context, session *fixtures.ServiceSession, protocol signedToolCallClient, stream bool) error {
	newSession := func() map[string]string {
		return map[string]string{"x-vsr-session-id": fmt.Sprintf("extra-content-%d", time.Now().UnixNano())}
	}
	send := func(body map[string]any, headers map[string]string, status int, want string) (string, error) {
		response, err := sendProtocolMatrixRaw(ctx, session, protocol.path, body, stream, headers)
		if err != nil {
			return "", err
		}
		if response.StatusCode != status || !strings.Contains(string(response.Body), want) {
			return "", fmt.Errorf("got HTTP %d, want %d with %q: %s", response.StatusCode, status, want, truncateString(string(response.Body), 400))
		}
		return string(response.Body), nil
	}

	headers := newSession()
	first, err := send(protocol.first(stream), headers, http.StatusOK, "read")
	if err != nil {
		return fmt.Errorf("first turn: %w", err)
	}
	match := extraContentToolCallIDRef.FindStringSubmatch(first)
	if match == nil {
		return fmt.Errorf("no tool-call id in the reply: %s", truncateString(first, 500))
	}
	if _, err = send(protocol.followUp(stream, match[1]), headers, http.StatusOK, signedToolCallAnswer); err != nil {
		return fmt.Errorf("follow-up without extra_content: %w", err)
	}
	if _, err = send(protocol.followUp(stream, match[1]), newSession(), http.StatusBadRequest, signedToolCallRefusal); err != nil {
		return fmt.Errorf("follow-up of an unknown session: %w", err)
	}
	if protocol.path != "/v1/chat/completions" {
		return nil
	}
	if !strings.Contains(first, signedToolCallSignature) {
		return fmt.Errorf("the Chat client did not receive extra_content: %s", truncateString(first, 500))
	}
	followUp := protocol.followUp(stream, match[1])
	call := followUp["messages"].([]any)[1].(map[string]any)["tool_calls"].([]any)[0].(map[string]any)
	call["extra_content"] = map[string]any{"google": map[string]any{"thought_signature": "CiQBjz1rX+9yT/v2=="}}
	if _, err = send(followUp, headers, http.StatusOK, signedToolCallAnswer); err != nil {
		return fmt.Errorf("follow-up with extra_content: %w", err)
	}
	return nil
}
