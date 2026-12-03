package testcases

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"

	"k8s.io/client-go/kubernetes"

	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

// A coding agent's tool reads a file that holds a credential, and the harness
// resends that tool result on every later turn (#5539). These cases send such
// a tool loop through each client protocol and read what provider-mocker
// recorded at /debug/last-request, the dispatched Chat body itself.
const (
	credentialEntrypoint      = "vllm-sr/credentials"
	credentialRouteEntrypoint = "vllm-sr/credentials-route"
	credentialBlockEntrypoint = "vllm-sr/credentials-block"
	credentialGeneralDecision = "credentials_general"
	credentialRouteDecision   = "credentials_self_hosted"
	credentialFirstModel      = "openai/mock-model"
	credentialRouteModel      = "openai/mock-model-b"
	credentialNotice          = "The router withheld this tool result because it contains a credential. Tell the user."
	credentialWithheldWarning = "tool_result_withheld"
	credentialBlockMessage    = "Rewind past the command that printed it"
	// AKIAIOSFODNN7EXAMPLE is the example access key id from the AWS
	// documentation, not a live credential.
	credentialCloudKey  = "AKIAIOSFODNN7EXAMPLE"
	credentialEnvCall   = "call_env"
	credentialKeyCall   = "call_key"
	credentialPortCall  = "call_port"
	credentialPortValue = "PORT=8080"
)

// credentialKeyBody stands in for a private key's base64 body; it decodes to
// the word "fakekey" repeated, not to key material.
var credentialKeyBody = strings.Repeat("ZmFrZWtleQ", 8)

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

// credentialToolLoop is one agent transcript in each client protocol: the
// agent read three files, and each tool result holds the given output.
func credentialToolLoop(model, envOutput, keyOutput, portOutput string) []maskingWireCase {
	const ask = "Read the deployment configuration."
	calls := []struct{ id, path, output string }{
		{credentialEnvCall, ".env", envOutput},
		{credentialKeyCall, "deploy.pem", keyOutput},
		{credentialPortCall, "ports.conf", portOutput},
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

func credentialOutputs() (env, key string) {
	env = "# .env\nAWS_ACCESS_KEY_ID=" + credentialCloudKey + "\nAWS_REGION=us-east-1\n"
	key = "-----BEGIN PRIVATE KEY-----\n" + credentialKeyBody + "\n-----END PRIVATE KEY-----\n"
	return env, key
}

// credentialDispatchedTools returns the tool messages of a dispatched Chat
// body by call ID, and the IDs of the tool calls its assistant messages made.
func credentialDispatchedTools(body []byte) (results map[string]string, calls []string, messages []byte, err error) {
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

func testCredentialWithholdCrossProtocol(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	session, backend, err := openMaskingAgentSessions(ctx, client, opts)
	if err != nil {
		return err
	}
	defer session.Close()
	defer backend.Close()

	runID := time.Now().UnixNano()
	env, key := credentialOutputs()
	received := map[string]string{}
	for _, tc := range credentialToolLoop(credentialEntrypoint, env, key, credentialPortValue) {
		var turns [][]byte
		// The harness resends the same history on the next turn.
		for turn := 0; turn < 2; turn++ {
			sessionID := fmt.Sprintf("credential-withhold-%d-%s-%d", runID, strings.ReplaceAll(tc.name, " ", "-"), turn)
			resp, err := runMaskingRawRequest(ctx, session, tc.path, tc.body, http.Header{maskingAgentSessionHeader: {sessionID}})
			if err != nil {
				return fmt.Errorf("%s: %w", tc.name, err)
			}
			if resp.StatusCode != http.StatusOK {
				return fmt.Errorf("%s returned HTTP %d: %s", tc.name, resp.StatusCode, truncateString(string(resp.Body), 500))
			}
			// Without this the case can pass vacuously: a request that
			// bypasses the recipe never runs the plugin.
			if decision := resp.Headers.Get("x-vsr-selected-decision"); decision != credentialGeneralDecision {
				return fmt.Errorf("%s: selected decision = %q, want %q", tc.name, decision, credentialGeneralDecision)
			}
			if warnings := resp.Headers.Get("x-vsr-warnings"); !strings.Contains(warnings, credentialWithheldWarning) {
				return fmt.Errorf("%s: x-vsr-warnings = %q, want it to report %s", tc.name, warnings, credentialWithheldWarning)
			}
			body, found, err := lookupMaskingDispatch(ctx, backend, sessionID)
			if err != nil {
				return fmt.Errorf("%s: %w", tc.name, err)
			}
			if !found {
				return fmt.Errorf("%s: the backend recorded no request", tc.name)
			}
			if bytes.Contains(body, []byte(credentialCloudKey)) || bytes.Contains(body, []byte(credentialKeyBody)) {
				return fmt.Errorf("%s: the backend received a credential: %s", tc.name, truncateString(string(body), 800))
			}
			results, calls, messages, err := credentialDispatchedTools(body)
			if err != nil {
				return fmt.Errorf("%s: %w", tc.name, err)
			}
			for id, want := range map[string]string{
				credentialEnvCall: credentialNotice, credentialKeyCall: credentialNotice, credentialPortCall: credentialPortValue,
			} {
				if got, ok := results[id]; !ok || got != want {
					return fmt.Errorf("%s: tool result %s reached the backend as %q (present=%v), want %q", tc.name, id, got, ok, want)
				}
			}
			if len(calls) != 3 || len(results) != 3 {
				return fmt.Errorf("%s: the backend received %d tool calls and %d tool results, want 3 of each", tc.name, len(calls), len(results))
			}
			for _, id := range calls {
				if _, paired := results[id]; !paired {
					return fmt.Errorf("%s: tool call %s reached the backend without its result", tc.name, id)
				}
			}
			turns = append(turns, messages)
		}
		if !bytes.Equal(turns[0], turns[1]) {
			return fmt.Errorf("%s: two turns of one history reached the backend differently:\n%s\n%s", tc.name, turns[0], turns[1])
		}
		received[tc.name] = string(turns[0])
	}

	// A tool loop without a credential is sent as it is, with no warning.
	clean := credentialToolLoop(credentialEntrypoint, "AWS_REGION=us-east-1", "no key here", credentialPortValue)[0]
	sessionID := fmt.Sprintf("credential-withhold-%d-clean", runID)
	resp, err := runMaskingRawRequest(ctx, session, clean.path, clean.body, http.Header{maskingAgentSessionHeader: {sessionID}})
	if err != nil {
		return fmt.Errorf("clean tool loop: %w", err)
	}
	if resp.StatusCode != http.StatusOK || strings.Contains(resp.Headers.Get("x-vsr-warnings"), credentialWithheldWarning) {
		return fmt.Errorf("clean tool loop: HTTP %d with x-vsr-warnings %q, want 200 and no %s",
			resp.StatusCode, resp.Headers.Get("x-vsr-warnings"), credentialWithheldWarning)
	}
	body, found, err := lookupMaskingDispatch(ctx, backend, sessionID)
	if err != nil || !found {
		return fmt.Errorf("clean tool loop: the backend recorded no request (found=%v): %v", found, err)
	}
	results, _, _, err := credentialDispatchedTools(body)
	if err != nil {
		return fmt.Errorf("clean tool loop: %w", err)
	}
	if results[credentialEnvCall] != "AWS_REGION=us-east-1" || results[credentialKeyCall] != "no key here" {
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
	env, _ := credentialOutputs()
	loop := credentialToolLoop(credentialRouteEntrypoint, env, "no key here", credentialPortValue)[0]
	turns := []struct {
		name, wantDecision, wantModel string
		body                          map[string]interface{}
	}{
		// The session starts on the first model, which protection then holds.
		{"first turn", credentialGeneralDecision, credentialFirstModel, map[string]interface{}{
			"model":    credentialRouteEntrypoint,
			"messages": []map[string]interface{}{{"role": "user", "content": "Read the deployment configuration."}},
		}},
		{"tool result with a credential", credentialRouteDecision, credentialRouteModel, loop.body},
		// The history still holds the credential, so the loop stays there.
		{"next turn of the tool loop", credentialRouteDecision, credentialRouteModel, loop.body},
	}
	seen := make([]string, 0, len(turns))
	for i, turn := range turns {
		sessionID := fmt.Sprintf("credential-route-%d-%d", runID, i)
		resp, err := runMaskingRawRequest(ctx, session, loop.path, turn.body,
			http.Header{agentSessionHeader: {agentSession}, maskingAgentSessionHeader: {sessionID}})
		if err != nil {
			return fmt.Errorf("%s: %w", turn.name, err)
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
		if turn.wantDecision != credentialRouteDecision {
			continue
		}
		// The decision turns the recipe's withhold off: the model it names
		// is the one allowed to read the tool result.
		body, found, err := lookupMaskingDispatch(ctx, backend, sessionID)
		if err != nil || !found {
			return fmt.Errorf("%s: the backend recorded no request (found=%v): %v", turn.name, found, err)
		}
		if !bytes.Contains(body, []byte(credentialCloudKey)) {
			return fmt.Errorf("%s: the routed model did not receive the tool result: %s", turn.name, truncateString(string(body), 500))
		}
		if strings.Contains(resp.Headers.Get("x-vsr-warnings"), credentialWithheldWarning) {
			return fmt.Errorf("%s: x-vsr-warnings reports %s on a decision that withholds nothing", turn.name, credentialWithheldWarning)
		}
	}
	if opts.SetDetails != nil {
		opts.SetDetails(map[string]interface{}{"turns": seen})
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
	env, _ := credentialOutputs()
	blocked := credentialToolLoop(credentialBlockEntrypoint, env, "no key here", credentialPortValue)[0]
	// The history holds the credential on every later turn, so each is blocked.
	for turn := 0; turn < 2; turn++ {
		sessionID := fmt.Sprintf("credential-block-%d-%d", runID, turn)
		resp, err := runMaskingRawRequest(ctx, session, blocked.path, blocked.body, http.Header{maskingAgentSessionHeader: {sessionID}})
		if err != nil {
			return fmt.Errorf("blocked turn %d: %w", turn, err)
		}
		if resp.StatusCode != http.StatusOK || resp.Headers.Get("x-vsr-response-path") != "fast_response" {
			return fmt.Errorf("blocked turn %d: HTTP %d on response path %q, want 200 on fast_response: %s", turn,
				resp.StatusCode, resp.Headers.Get("x-vsr-response-path"), truncateString(string(resp.Body), 300))
		}
		answer, err := extractAssistantText(blocked.path, resp.Body)
		if err != nil {
			return fmt.Errorf("blocked turn %d: %w (body: %s)", turn, err, truncateString(string(resp.Body), 300))
		}
		if !strings.Contains(answer, credentialBlockMessage) || bytes.Contains(resp.Body, []byte(credentialCloudKey)) {
			return fmt.Errorf("blocked turn %d answered %q, want the decision's message without the credential", turn, answer)
		}
		_, found, err := lookupMaskingDispatch(ctx, backend, sessionID)
		if err != nil {
			return fmt.Errorf("blocked turn %d: %w", turn, err)
		}
		if found {
			return fmt.Errorf("blocked turn %d still reached the backend", turn)
		}
	}

	clean := credentialToolLoop(credentialBlockEntrypoint, "AWS_REGION=us-east-1", "no key here", credentialPortValue)[0]
	sessionID := fmt.Sprintf("credential-block-%d-clean", runID)
	resp, err := runMaskingRawRequest(ctx, session, clean.path, clean.body, http.Header{maskingAgentSessionHeader: {sessionID}})
	if err != nil {
		return fmt.Errorf("clean tool loop: %w", err)
	}
	if resp.StatusCode != http.StatusOK || resp.Headers.Get("x-vsr-selected-decision") != credentialGeneralDecision {
		return fmt.Errorf("clean tool loop: HTTP %d on decision %q, want 200 on %q", resp.StatusCode,
			resp.Headers.Get("x-vsr-selected-decision"), credentialGeneralDecision)
	}
	if _, found, err := lookupMaskingDispatch(ctx, backend, sessionID); err != nil || !found {
		return fmt.Errorf("clean tool loop: the backend recorded no request (found=%v): %v", found, err)
	}
	if opts.SetDetails != nil {
		opts.SetDetails(map[string]interface{}{"blocked_turns": 2})
	}
	return nil
}
