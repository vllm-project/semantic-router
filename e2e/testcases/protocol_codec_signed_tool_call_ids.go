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
	pkgtestcases.Register("protocol-codec-signed-tool-call-ids", pkgtestcases.TestCase{
		Description: "A gateway that carries a thought signature in a tool-call id of 441 or 4,101 characters gets it back: Chat, Responses and Messages clients, buffered and streamed, receive a short id (letters and digits for Chat and Responses), send it back with the call's result, also in its other form, and the gateway receives its own id; an id the Router never gave goes as sent and the gateway refuses it",
		Tags:        []string{"protocol-codec", "response-api", "streaming", "tools"},
		Fn:          testSignedToolCallIDs,
	})
}

// The provider simulator's signed tool-call fixture
// (tools/test/services/provider-mocker): its tool call's id carries a
// signature, longer with the long-signature marker, and a later request with
// any other id gets the gateway's 400.
const (
	signedToolCallMarker    = "__mock_signed_tool_call__"
	longSignatureMarker     = "__mock_long_signature__"
	signedToolCallAnswer    = "signature verified"
	signedToolCallSignature = "CiQBjz1rX"
	signedToolCallRefusal   = "missing a thought_signature"
)

var (
	signedToolCallIDs = []struct{ markers, id string }{
		{signedToolCallMarker, "call_" + strings.Repeat("CiQBjz1rX+9yT/v2", 28)[:434] + "=="},
		{signedToolCallMarker + " " + longSignatureMarker, "call_" + strings.Repeat("CiQBjz1rX+9yT/v2", 256)[:4094] + "=="},
	}
	shortToolCallIDRef = regexp.MustCompile(`"(?:id|call_id)":\s*"((?:call|toolu_)[0-9a-f]{24})"`)
)

// rewrittenToolCallID is a signed id as a harness that keeps ids within its
// own limits rewrites it.
func rewrittenToolCallID(signed string) string {
	rewritten := regexp.MustCompile(`[^A-Za-z0-9_-]`).ReplaceAllString(signed, "_")
	return rewritten[:64]
}

type signedToolCallClient struct {
	path     string
	first    func(stream bool) map[string]any
	followUp func(stream bool, id string) map[string]any
}

func signedToolCallClients(markers string) []signedToolCallClient {
	prompt := "Price the deal. " + markers
	return []signedToolCallClient{
		{
			path: "/v1/chat/completions",
			first: func(stream bool) map[string]any {
				return map[string]any{
					"model": chatBackendModel, "stream": stream,
					"tools":    []any{map[string]any{"type": "function", "function": map[string]any{"name": "read", "parameters": map[string]any{"type": "object"}}}},
					"messages": []any{map[string]any{"role": "user", "content": prompt}},
				}
			},
			followUp: func(stream bool, id string) map[string]any {
				return map[string]any{
					"model": chatBackendModel, "stream": stream,
					"tools": []any{map[string]any{"type": "function", "function": map[string]any{"name": "read", "parameters": map[string]any{"type": "object"}}}},
					"messages": []any{
						map[string]any{"role": "user", "content": prompt},
						map[string]any{"role": "assistant", "content": nil, "tool_calls": []any{map[string]any{
							"id": id, "type": "function", "function": map[string]any{"name": "read", "arguments": `{"path":"deal.md"}`},
						}}},
						map[string]any{"role": "tool", "tool_call_id": id, "content": "list price 120"},
					},
				}
			},
		},
		{
			path: "/v1/responses",
			first: func(stream bool) map[string]any {
				return map[string]any{
					"model": chatBackendModel, "stream": stream, "store": false, "input": prompt,
					"tools": []any{map[string]any{"type": "function", "name": "read", "parameters": map[string]any{"type": "object"}}},
				}
			},
			followUp: func(stream bool, id string) map[string]any {
				return map[string]any{
					"model": chatBackendModel, "stream": stream, "store": false,
					"tools": []any{map[string]any{"type": "function", "name": "read", "parameters": map[string]any{"type": "object"}}},
					"input": []any{
						map[string]any{"type": "message", "role": "user", "content": []any{map[string]any{"type": "input_text", "text": prompt}}},
						map[string]any{"type": "function_call", "call_id": id, "name": "read", "arguments": `{"path":"deal.md"}`},
						map[string]any{"type": "function_call_output", "call_id": id, "output": "list price 120"},
					},
				}
			},
		},
		{
			path: "/v1/messages",
			first: func(stream bool) map[string]any {
				return map[string]any{
					"model": chatBackendModel, "stream": stream, "max_tokens": 256,
					"tools":    []any{map[string]any{"name": "read", "input_schema": map[string]any{"type": "object"}}},
					"messages": []any{map[string]any{"role": "user", "content": prompt}},
				}
			},
			followUp: func(stream bool, id string) map[string]any {
				return map[string]any{
					"model": chatBackendModel, "stream": stream, "max_tokens": 256,
					"tools": []any{map[string]any{"name": "read", "input_schema": map[string]any{"type": "object"}}},
					"messages": []any{
						map[string]any{"role": "user", "content": prompt},
						map[string]any{"role": "assistant", "content": []any{map[string]any{
							"type": "tool_use", "id": id, "name": "read", "input": map[string]any{"path": "deal.md"},
						}}},
						map[string]any{"role": "user", "content": []any{map[string]any{"type": "tool_result", "tool_use_id": id, "content": "list price 120"}}},
					},
				}
			},
		},
	}
}

func testSignedToolCallIDs(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	session, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer session.Close()

	var seen []string
	for _, signed := range signedToolCallIDs {
		for _, protocol := range signedToolCallClients(signed.markers) {
			for _, stream := range []bool{false, true} {
				name := fmt.Sprintf("%s stream=%t id=%d", protocol.path, stream, len(signed.id))
				short, err := checkSignedToolCallID(ctx, session, protocol, stream, signed.id)
				if err != nil {
					return fmt.Errorf("%s: %w", name, err)
				}
				seen = append(seen, name+" "+short)
			}
		}
	}
	if opts.SetDetails != nil {
		opts.SetDetails(map[string]any{"short_ids": seen})
	}
	return nil
}

// checkSignedToolCallID runs one conversation of a session: the first turn
// gives the client a short id for the signed one, the follow-up with that id
// reaches the gateway with the signed id, and a rewritten id still gets the
// gateway's 400. It returns the short id.
func checkSignedToolCallID(ctx context.Context, session *fixtures.ServiceSession, protocol signedToolCallClient, stream bool, signed string) (string, error) {
	headers := map[string]string{"x-vsr-session-id": fmt.Sprintf("signed-tool-call-%d", time.Now().UnixNano())}
	first, err := sendProtocolMatrixRaw(ctx, session, protocol.path, protocol.first(stream), stream, headers)
	if err != nil {
		return "", err
	}
	if first.StatusCode != http.StatusOK {
		return "", fmt.Errorf("first turn returned HTTP %d: %s", first.StatusCode, truncateString(string(first.Body), 300))
	}
	if strings.Contains(string(first.Body), signedToolCallSignature) {
		return "", fmt.Errorf("the client received the signed id: %s", truncateString(string(first.Body), 300))
	}
	match := shortToolCallIDRef.FindSubmatch(first.Body)
	if match == nil {
		return "", fmt.Errorf("no short tool-call id in the reply: %s", truncateString(string(first.Body), 500))
	}
	short := string(match[1])

	kept, err := sendProtocolMatrixRaw(ctx, session, protocol.path, protocol.followUp(stream, short), stream, headers)
	if err != nil {
		return "", err
	}
	if kept.StatusCode != http.StatusOK || !strings.Contains(string(kept.Body), signedToolCallAnswer) {
		return "", fmt.Errorf("the follow-up with %s returned HTTP %d: %s", short, kept.StatusCode, truncateString(string(kept.Body), 400))
	}
	// The other form a client or a proxy may send: with the "_" an earlier
	// build gave Chat and Responses ids, or a Messages id stripped of its "_".
	other := "call_" + strings.TrimPrefix(short, "call")
	if digest, ok := strings.CutPrefix(short, "toolu_"); ok {
		other = "toolu" + digest
	}
	again, err := sendProtocolMatrixRaw(ctx, session, protocol.path, protocol.followUp(stream, other), stream, headers)
	if err != nil {
		return "", err
	}
	if again.StatusCode != http.StatusOK || !strings.Contains(string(again.Body), signedToolCallAnswer) {
		return "", fmt.Errorf("the follow-up with %s returned HTTP %d: %s", other, again.StatusCode, truncateString(string(again.Body), 400))
	}

	rewritten, err := sendProtocolMatrixRaw(ctx, session, protocol.path, protocol.followUp(stream, rewrittenToolCallID(signed)), stream, headers)
	if err != nil {
		return "", err
	}
	if rewritten.StatusCode != http.StatusBadRequest || !strings.Contains(string(rewritten.Body), signedToolCallRefusal) {
		return "", fmt.Errorf("a rewritten id returned HTTP %d, want the gateway's 400: %s", rewritten.StatusCode, truncateString(string(rewritten.Body), 400))
	}
	return short, nil
}
