package testcases

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"

	"k8s.io/client-go/kubernetes"

	"github.com/vllm-project/semantic-router/e2e/pkg/fixtures"
	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

// A coding agent's tool reads a file that holds a credential, and the harness
// resends that tool result on every later turn (#5539). These cases send such
// a tool loop through each client protocol and read what provider-mocker
// recorded at /debug/last-request, the dispatched Chat body itself.
const (
	keyLeakEntrypoint      = "vllm-sr/credentials"
	keyLeakRouteEntrypoint = "vllm-sr/credentials-route"
	keyLeakBlockEntrypoint = "vllm-sr/credentials-block"
	keyLeakGeneralDecision = "credentials_general"
	keyLeakRouteDecision   = "credentials_self_hosted"
	keyLeakFirstModel      = "openai/mock-model"
	keyLeakRouteModel      = "openai/mock-model-b"
	keyLeakNotice          = "The router withheld this tool result because it contains a credential. Tell the user."
	withheldWarning        = "tool_result_withheld"
	keyLeakBlockMessage    = "Rewind past the command that printed it"
	// AKIAIOSFODNN7EXAMPLE is the example access key id from the AWS
	// documentation, not a live credential.
	//nolint:gosec // G101: a documentation example, not a credential.
	keyLeakCloudKey  = "AKIAIOSFODNN7EXAMPLE"
	keyLeakEnvCall   = "call_env"
	keyLeakPEMCall   = "call_key"
	keyLeakPortCall  = "call_port"
	keyLeakPortValue = "PORT=8080"
)

// keyLeakPEMBody stands in for a private key's base64 body; it decodes to
// the word "fakekey" repeated, not to key material.
var keyLeakPEMBody = strings.Repeat("ZmFrZWtleQ", 8)

func init() {
	pkgtestcases.Register("credential-withhold-cross-protocol", pkgtestcases.TestCase{
		Priority:    pkgtestcases.P0,
		Description: "A tool loop whose tool results hold a cloud key and a private key reaches the backend, through Chat, Responses and Anthropic, with the notice in place of each such result, the clean result and every call ID as sent, the withheld warning on the response, and the same messages on a later turn",
		Tags:        []string{"withhold", "keyword", "cross-protocol", "agent", "functional"},
		Fn:          testCredentialWithholdCrossProtocol,
	})
	pkgtestcases.Register("credential-route-inside-tool-loop", pkgtestcases.TestCase{
		Priority:    pkgtestcases.P0,
		Description: "A bypass decision on a credential in a tool result moves a held agent session to the second model inside the tool loop, which receives the tool result, and the loop stays there",
		Tags:        []string{"withhold", "keyword", "agent", "protection", "functional"},
		Fn:          testCredentialRouteInsideToolLoop,
	})
	pkgtestcases.Register("credential-block-fast-response", pkgtestcases.TestCase{
		Priority:    pkgtestcases.P0,
		Description: "A fast_response decision on a credential in a tool result answers the turn with its message and dispatches nothing, while a turn without the credential is dispatched",
		Tags:        []string{"withhold", "keyword", "agent", "functional"},
		Fn:          testCredentialBlockFastResponse,
	})
}

// keyLeakToolLoop is one agent transcript in each client protocol: the
// agent read three files, and each tool result holds the given output.
func keyLeakToolLoop(model, envOutput, keyOutput, portOutput string) []maskingWireCase {
	const ask = "Read the deployment configuration."
	calls := []struct{ id, path, output string }{
		{keyLeakEnvCall, ".env", envOutput},
		{keyLeakPEMCall, "deploy.pem", keyOutput},
		{keyLeakPortCall, "ports.conf", portOutput},
	}
	chat := []map[string]interface{}{{"role": "user", "content": ask}}
	responses := []map[string]interface{}{{"role": "user", "content": []map[string]interface{}{{"type": "input_text", "text": ask}}}}
	anthropic := []map[string]interface{}{{"role": "user", "content": ask}}
	for _, call := range calls {
		arguments := fmt.Sprintf(`{"path":%q}`, call.path)
		chat = append(chat,
			map[string]interface{}{"role": "assistant", "tool_calls": []map[string]interface{}{{
				"id": call.id, "type": "function", "function": map[string]interface{}{"name": "read_file", "arguments": arguments},
			}}},
			map[string]interface{}{"role": "tool", "tool_call_id": call.id, "content": call.output},
		)
		responses = append(responses,
			map[string]interface{}{"type": "function_call", "call_id": call.id, "name": "read_file", "arguments": arguments},
			map[string]interface{}{"type": "function_call_output", "call_id": call.id, "output": call.output},
		)
		anthropic = append(anthropic,
			map[string]interface{}{"role": "assistant", "content": []map[string]interface{}{{
				"type": "tool_use", "id": call.id, "name": "read_file", "input": map[string]interface{}{"path": call.path},
			}}},
			map[string]interface{}{"role": "user", "content": []map[string]interface{}{{
				"type": "tool_result", "tool_use_id": call.id, "content": call.output,
			}}},
		)
	}
	parameters := map[string]interface{}{"type": "object"}
	return []maskingWireCase{
		{
			name: "chat completions", path: "/v1/chat/completions",
			body: map[string]interface{}{
				"model": model, "messages": chat,
				"tools": []map[string]interface{}{{"type": "function", "function": map[string]interface{}{"name": "read_file", "parameters": parameters}}},
			},
		},
		{
			name: "responses", path: "/v1/responses",
			body: map[string]interface{}{
				"model": model, "store": false, "input": responses,
				"tools": []map[string]interface{}{{"type": "function", "name": "read_file", "parameters": parameters}},
			},
		},
		{
			name: "anthropic messages", path: "/v1/messages",
			body: map[string]interface{}{
				"model": model, "max_tokens": 64, "messages": anthropic,
				"tools": []map[string]interface{}{{"name": "read_file", "input_schema": parameters}},
			},
		},
	}
}

func keyLeakOutputs() (env, key string) {
	env = "# .env\nAWS_ACCESS_KEY_ID=" + keyLeakCloudKey + "\nAWS_REGION=us-east-1\n"
	key = "-----BEGIN PRIVATE KEY-----\n" + keyLeakPEMBody + "\n-----END PRIVATE KEY-----\n"
	return env, key
}

// keyLeakDispatchedTools returns the tool messages of a dispatched Chat
// body by call ID, and the IDs of the tool calls its assistant messages made.
func keyLeakDispatchedTools(body []byte) (results map[string]string, calls []string, messages []byte, err error) {
	var dispatched maskingDispatchedChat
	if err = json.Unmarshal(body, &dispatched); err != nil {
		return nil, nil, nil, fmt.Errorf("dispatched body is not a Chat request: %w", err)
	}
	results = map[string]string{}
	for _, message := range dispatched.Messages {
		for _, call := range message.ToolCalls {
			calls = append(calls, call.ID)
		}
		if message.Role != "tool" {
			continue
		}
		text, textErr := maskingMessageText(message.Content)
		if textErr != nil {
			return nil, nil, nil, textErr
		}
		results[message.ToolCallID] = text
	}
	var raw struct {
		Messages json.RawMessage `json:"messages"`
	}
	if err = json.Unmarshal(body, &raw); err != nil {
		return nil, nil, nil, err
	}
	var compact bytes.Buffer
	if err = json.Compact(&compact, raw.Messages); err != nil {
		return nil, nil, nil, err
	}
	return results, calls, compact.Bytes(), nil
}

// requireMaskingDispatch is lookupMaskingDispatch for a turn that must have
// reached the backend: the body it recorded, or an error when it recorded
// none.
func requireMaskingDispatch(ctx context.Context, backend *fixtures.ServiceSession, sessionID string) ([]byte, error) {
	body, found, err := lookupMaskingDispatch(ctx, backend, sessionID)
	if err != nil {
		return nil, err
	}
	if !found {
		return nil, errors.New("the backend recorded no request")
	}
	return body, nil
}

// checkWithheldTurn sends one turn of a tool loop whose first two tool results
// hold a credential. It fails unless the response reports the withhold and
// the backend received the notice in place of both, the third result and
// every call ID as sent; it returns the dispatched messages.
func checkWithheldTurn(ctx context.Context, session, backend *fixtures.ServiceSession, tc maskingWireCase, sessionID string) ([]byte, error) {
	resp, err := runMaskingRawRequest(ctx, session, tc.path, tc.body, http.Header{maskingAgentSessionHeader: {sessionID}})
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("HTTP %d: %s", resp.StatusCode, truncateString(string(resp.Body), 500))
	}
	// Without this the case can pass vacuously: a request that bypasses the
	// recipe never runs the plugin.
	if decision := resp.Headers.Get("x-vsr-selected-decision"); decision != keyLeakGeneralDecision {
		return nil, fmt.Errorf("selected decision = %q, want %q", decision, keyLeakGeneralDecision)
	}
	if warnings := resp.Headers.Get("x-vsr-warnings"); !strings.Contains(warnings, withheldWarning) {
		return nil, fmt.Errorf("x-vsr-warnings = %q, want it to report %s", warnings, withheldWarning)
	}
	body, err := requireMaskingDispatch(ctx, backend, sessionID)
	if err != nil {
		return nil, err
	}
	if bytes.Contains(body, []byte(keyLeakCloudKey)) || bytes.Contains(body, []byte(keyLeakPEMBody)) {
		return nil, fmt.Errorf("the backend received a credential: %s", truncateString(string(body), 800))
	}
	results, calls, messages, err := keyLeakDispatchedTools(body)
	if err != nil {
		return nil, err
	}
	for id, want := range map[string]string{
		keyLeakEnvCall: keyLeakNotice, keyLeakPEMCall: keyLeakNotice, keyLeakPortCall: keyLeakPortValue,
	} {
		if got, ok := results[id]; !ok || got != want {
			return nil, fmt.Errorf("tool result %s reached the backend as %q (present=%v), want %q", id, got, ok, want)
		}
	}
	if len(calls) != 3 || len(results) != 3 {
		return nil, fmt.Errorf("the backend received %d tool calls and %d tool results, want 3 of each", len(calls), len(results))
	}
	for _, id := range calls {
		if _, paired := results[id]; !paired {
			return nil, fmt.Errorf("tool call %s reached the backend without its result", id)
		}
	}
	return messages, nil
}

func testCredentialWithholdCrossProtocol(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	session, backend, err := openMaskingAgentSessions(ctx, client, opts)
	if err != nil {
		return err
	}
	defer session.Close()
	defer backend.Close()

	runID := time.Now().UnixNano()
	env, key := keyLeakOutputs()
	received := map[string]string{}
	for _, tc := range keyLeakToolLoop(keyLeakEntrypoint, env, key, keyLeakPortValue) {
		var turns [][]byte
		// The harness resends the same history on the next turn.
		for turn := 0; turn < 2; turn++ {
			sessionID := fmt.Sprintf("credential-withhold-%d-%s-%d", runID, strings.ReplaceAll(tc.name, " ", "-"), turn)
			messages, turnErr := checkWithheldTurn(ctx, session, backend, tc, sessionID)
			if turnErr != nil {
				return fmt.Errorf("%s: %w", tc.name, turnErr)
			}
			turns = append(turns, messages)
		}
		if !bytes.Equal(turns[0], turns[1]) {
			return fmt.Errorf("%s: two turns of one history reached the backend differently:\n%s\n%s", tc.name, turns[0], turns[1])
		}
		received[tc.name] = string(turns[0])
	}

	// A tool loop without a credential is sent as it is, with no warning.
	clean := keyLeakToolLoop(keyLeakEntrypoint, "AWS_REGION=us-east-1", "no key here", keyLeakPortValue)[0]
	sessionID := fmt.Sprintf("credential-withhold-%d-clean", runID)
	resp, err := runMaskingRawRequest(ctx, session, clean.path, clean.body, http.Header{maskingAgentSessionHeader: {sessionID}})
	if err != nil {
		return fmt.Errorf("clean tool loop: %w", err)
	}
	if resp.StatusCode != http.StatusOK || strings.Contains(resp.Headers.Get("x-vsr-warnings"), withheldWarning) {
		return fmt.Errorf("clean tool loop: HTTP %d with x-vsr-warnings %q, want 200 and no %s",
			resp.StatusCode, resp.Headers.Get("x-vsr-warnings"), withheldWarning)
	}
	body, err := requireMaskingDispatch(ctx, backend, sessionID)
	if err != nil {
		return fmt.Errorf("clean tool loop: %w", err)
	}
	results, _, _, err := keyLeakDispatchedTools(body)
	if err != nil {
		return fmt.Errorf("clean tool loop: %w", err)
	}
	if results[keyLeakEnvCall] != "AWS_REGION=us-east-1" || results[keyLeakPEMCall] != "no key here" {
		return fmt.Errorf("clean tool loop: the backend received %v, want the tool results as sent", results)
	}
	if opts.SetDetails != nil {
		opts.SetDetails(map[string]interface{}{"received": received})
	}
	return nil
}

func testCredentialRouteInsideToolLoop(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	session, backend, err := openMaskingAgentSessions(ctx, client, opts)
	if err != nil {
		return err
	}
	defer session.Close()
	defer backend.Close()

	runID := time.Now().UnixNano()
	agentSession := fmt.Sprintf("credential-route-%d", runID)
	env, _ := keyLeakOutputs()
	loop := keyLeakToolLoop(keyLeakRouteEntrypoint, env, "no key here", keyLeakPortValue)[0]
	turns := []struct {
		name, wantDecision, wantModel string
		body                          map[string]interface{}
	}{
		// The session starts on the first model, which protection then holds.
		{"first turn", keyLeakGeneralDecision, keyLeakFirstModel, map[string]interface{}{
			"model":    keyLeakRouteEntrypoint,
			"messages": []map[string]interface{}{{"role": "user", "content": "Read the deployment configuration."}},
		}},
		{"tool result with a credential", keyLeakRouteDecision, keyLeakRouteModel, loop.body},
		// The history still holds the credential, so the loop stays there.
		{"next turn of the tool loop", keyLeakRouteDecision, keyLeakRouteModel, loop.body},
	}
	seen := make([]string, 0, len(turns))
	for i, turn := range turns {
		sessionID := fmt.Sprintf("credential-route-%d-%d", runID, i)
		resp, sendErr := runMaskingRawRequest(ctx, session, loop.path, turn.body,
			http.Header{agentSessionHeader: {agentSession}, maskingAgentSessionHeader: {sessionID}})
		if sendErr != nil {
			return fmt.Errorf("%s: %w", turn.name, sendErr)
		}
		if resp.StatusCode != http.StatusOK {
			return fmt.Errorf("%s returned HTTP %d: %s", turn.name, resp.StatusCode, truncateString(string(resp.Body), 300))
		}
		decision, model := resp.Headers.Get("x-vsr-selected-decision"), resp.Headers.Get("x-vsr-selected-model")
		if decision != turn.wantDecision || model != turn.wantModel {
			return fmt.Errorf("%s: decision %q model %q, want %q %q (trace: %s)", turn.name, decision, model,
				turn.wantDecision, turn.wantModel, truncateString(resp.Headers.Get("x-vsr-trace"), 500))
		}
		seen = append(seen, turn.name+"="+model)
		if turn.wantDecision != keyLeakRouteDecision {
			continue
		}
		// The decision turns the recipe's withhold off: the model it names
		// is the one allowed to read the tool result.
		body, dispatchErr := requireMaskingDispatch(ctx, backend, sessionID)
		if dispatchErr != nil {
			return fmt.Errorf("%s: %w", turn.name, dispatchErr)
		}
		if !bytes.Contains(body, []byte(keyLeakCloudKey)) {
			return fmt.Errorf("%s: the routed model did not receive the tool result: %s", turn.name, truncateString(string(body), 500))
		}
		if strings.Contains(resp.Headers.Get("x-vsr-warnings"), withheldWarning) {
			return fmt.Errorf("%s: x-vsr-warnings reports %s on a decision that withholds nothing", turn.name, withheldWarning)
		}
	}
	if opts.SetDetails != nil {
		opts.SetDetails(map[string]interface{}{"turns": seen})
	}
	return nil
}

// checkBlockedTurn sends a turn the block decision answers. It fails unless
// the answer is the decision's message on the fast_response path and nothing
// reached the backend.
func checkBlockedTurn(ctx context.Context, session, backend *fixtures.ServiceSession, blocked maskingWireCase, sessionID string) error {
	resp, err := runMaskingRawRequest(ctx, session, blocked.path, blocked.body, http.Header{maskingAgentSessionHeader: {sessionID}})
	if err != nil {
		return err
	}
	if resp.StatusCode != http.StatusOK || resp.Headers.Get("x-vsr-response-path") != "fast_response" {
		return fmt.Errorf("HTTP %d on response path %q, want 200 on fast_response: %s",
			resp.StatusCode, resp.Headers.Get("x-vsr-response-path"), truncateString(string(resp.Body), 300))
	}
	answer, err := extractAssistantText(blocked.path, resp.Body)
	if err != nil {
		return fmt.Errorf("%w (body: %s)", err, truncateString(string(resp.Body), 300))
	}
	if !strings.Contains(answer, keyLeakBlockMessage) || bytes.Contains(resp.Body, []byte(keyLeakCloudKey)) {
		return fmt.Errorf("answered %q, want the decision's message without the credential", answer)
	}
	_, found, err := lookupMaskingDispatch(ctx, backend, sessionID)
	if err != nil {
		return err
	}
	if found {
		return errors.New("the turn still reached the backend")
	}
	return nil
}

func testCredentialBlockFastResponse(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	session, backend, err := openMaskingAgentSessions(ctx, client, opts)
	if err != nil {
		return err
	}
	defer session.Close()
	defer backend.Close()

	runID := time.Now().UnixNano()
	env, _ := keyLeakOutputs()
	blocked := keyLeakToolLoop(keyLeakBlockEntrypoint, env, "no key here", keyLeakPortValue)[0]
	// The history holds the credential on every later turn, so each is blocked.
	for turn := 0; turn < 2; turn++ {
		sessionID := fmt.Sprintf("credential-block-%d-%d", runID, turn)
		if turnErr := checkBlockedTurn(ctx, session, backend, blocked, sessionID); turnErr != nil {
			return fmt.Errorf("blocked turn %d: %w", turn, turnErr)
		}
	}

	clean := keyLeakToolLoop(keyLeakBlockEntrypoint, "AWS_REGION=us-east-1", "no key here", keyLeakPortValue)[0]
	sessionID := fmt.Sprintf("credential-block-%d-clean", runID)
	resp, err := runMaskingRawRequest(ctx, session, clean.path, clean.body, http.Header{maskingAgentSessionHeader: {sessionID}})
	if err != nil {
		return fmt.Errorf("clean tool loop: %w", err)
	}
	if resp.StatusCode != http.StatusOK || resp.Headers.Get("x-vsr-selected-decision") != keyLeakGeneralDecision {
		return fmt.Errorf("clean tool loop: HTTP %d on decision %q, want 200 on %q", resp.StatusCode,
			resp.Headers.Get("x-vsr-selected-decision"), keyLeakGeneralDecision)
	}
	if _, err = requireMaskingDispatch(ctx, backend, sessionID); err != nil {
		return fmt.Errorf("clean tool loop: %w", err)
	}
	if opts.SetDetails != nil {
		opts.SetDetails(map[string]interface{}{"blocked_turns": 2})
	}
	return nil
}
