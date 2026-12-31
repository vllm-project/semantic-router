package testcases

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"

	"github.com/google/uuid"
	"k8s.io/client-go/kubernetes"

	"github.com/vllm-project/semantic-router/e2e/pkg/fixtures"
	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

func init() {
	pkgtestcases.Register("protocol-codec-responses-input-compat", pkgtestcases.TestCase{
		Description: "Chat and Copilot tool turns reach Responses without item IDs, echoed status, input_text assistant history, or zero-penalty rejection, and a nonzero penalty is left out with a dropped warning",
		Tags:        []string{"protocol-codec", "response-api", "agents", "tools"},
		Fn:          testProtocolCodecResponsesInputCompat,
	})
}

func testProtocolCodecResponsesInputCompat(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	session, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer session.Close()
	provider, err := openProtocolCodecProviderSession(ctx, client, opts, "openai.responses.v1")
	if err != nil {
		return err
	}
	defer provider.Close()

	for _, check := range []struct {
		name, path string
		body       map[string]any
		wantItems  int
		wantCall   bool
		wantText   []string
	}{
		{
			name: "chat-zero-penalties", path: "/v1/chat/completions", wantItems: 2,
			body: map[string]any{
				"model": nativeResponsesBackendModel, "frequency_penalty": 0, "presence_penalty": 0,
				"messages": []map[string]string{
					{"role": "system", "content": "Responses input ID probe"},
					{"role": "user", "content": "Replies should work without fabricated IDs"},
				},
			},
		},
		{
			name: "copilot-completed-tool-turn", path: "/v1/responses", wantItems: 3, wantCall: true,
			body: map[string]any{
				"model": nativeResponsesBackendModel, "store": false,
				"input": []map[string]any{
					{"type": "function_call", "id": "fc_1", "name": "bash", "arguments": `{}`, "call_id": "call_1", "status": "completed"},
					{"type": "function_call_output", "call_id": "call_1", "output": "ok", "status": "completed"},
					{"type": "message", "role": "user", "content": []map[string]string{{"type": "input_text", "text": "Copilot completed tool turn probe"}}, "status": "completed"},
				},
			},
		},
		{
			name: "chat-assistant-history", path: "/v1/chat/completions", wantItems: 3,
			wantText: []string{"input_text", "output_text", "input_text"},
			body: map[string]any{
				"model": nativeResponsesBackendModel,
				"messages": []map[string]string{
					{"role": "user", "content": "Assistant history probe"},
					{"role": "assistant", "content": "First answer"},
					{"role": "user", "content": "Continue"},
				},
			},
		},
	} {
		sessionID := "responses-input-compat-" + uuid.NewString()
		result, requestErr := sendProtocolMatrixRaw(ctx, session, check.path, check.body, false,
			map[string]string{"x-vsr-test-session-id": sessionID})
		if requestErr != nil {
			return fmt.Errorf("%s request: %w", check.name, requestErr)
		}
		if result.StatusCode != http.StatusOK {
			return fmt.Errorf("%s returned HTTP %d: %s", check.name, result.StatusCode, truncateString(string(result.Body), 500))
		}
		raw, observationErr := lastProviderSimulatorRequest(ctx, provider, sessionID)
		if observationErr != nil {
			return fmt.Errorf("%s provider observation: %w", check.name, observationErr)
		}
		var observation struct {
			Body struct {
				Input []map[string]json.RawMessage `json:"input"`
			} `json:"body"`
		}
		if decodeErr := json.Unmarshal(raw, &observation); decodeErr != nil {
			return fmt.Errorf("%s provider observation decode: %w", check.name, decodeErr)
		}
		if len(observation.Body.Input) != check.wantItems {
			return fmt.Errorf("%s provider received %d items, want %d: %s", check.name,
				len(observation.Body.Input), check.wantItems, truncateString(string(raw), 500))
		}
		for index, item := range observation.Body.Input {
			if _, found := item["status"]; found {
				return fmt.Errorf("%s input[%d] forwarded historical status: %s", check.name, index, truncateString(string(raw), 500))
			}
			// The Router gives a Chat request no item IDs, and leaves out the
			// model's when a Responses request isn't stored.
			if _, found := item["id"]; found {
				return fmt.Errorf("%s input[%d] has an item ID: %s", check.name, index, truncateString(string(raw), 500))
			}
			if check.wantText != nil {
				var content []struct {
					Type string `json:"type"`
				}
				if decodeErr := json.Unmarshal(item["content"], &content); decodeErr != nil || len(content) != 1 ||
					content[0].Type != check.wantText[index] {
					return fmt.Errorf("%s input[%d] content is not %s: %s", check.name, index, check.wantText[index],
						truncateString(string(raw), 500))
				}
			}
		}
		if check.wantCall && (string(observation.Body.Input[0]["call_id"]) != `"call_1"` ||
			string(observation.Body.Input[1]["call_id"]) != `"call_1"`) {
			return fmt.Errorf("%s lost the echoed tool call: %s", check.name, truncateString(string(raw), 500))
		}
	}

	anthropicID := "responses-anthropic-tool-result-" + uuid.NewString()
	anthropic, requestErr := sendProtocolMatrixRaw(ctx, session, "/v1/messages", map[string]any{
		"model": nativeResponsesBackendModel, "max_tokens": 64,
		"tools": []map[string]any{{"name": "bash", "input_schema": map[string]any{"type": "object", "properties": map[string]any{}}}},
		"messages": []map[string]any{
			{"role": "user", "content": "Call bash"},
			{"role": "assistant", "content": []map[string]any{{"type": "tool_use", "id": "call_2", "name": "bash", "input": map[string]any{}}}},
			{"role": "user", "content": []map[string]any{{"type": "tool_result", "tool_use_id": "call_2", "content": "ok"}}},
			{"role": "user", "content": "Summarize"},
		},
	}, false, map[string]string{"x-vsr-test-session-id": anthropicID})
	if requestErr != nil {
		return fmt.Errorf("anthropic tool-result request: %w", requestErr)
	}
	if anthropic.StatusCode != http.StatusOK {
		return fmt.Errorf("anthropic tool-result returned HTTP %d: %s", anthropic.StatusCode,
			truncateString(string(anthropic.Body), 500))
	}
	raw, observationErr := lastProviderSimulatorRequest(ctx, provider, anthropicID)
	if observationErr != nil {
		return fmt.Errorf("anthropic tool-result provider observation: %w", observationErr)
	}
	var observation struct {
		Body struct {
			Input []map[string]json.RawMessage `json:"input"`
		} `json:"body"`
	}
	if decodeErr := json.Unmarshal(raw, &observation); decodeErr != nil {
		return fmt.Errorf("anthropic tool-result provider observation decode: %w", decodeErr)
	}
	if len(observation.Body.Input) != 4 {
		return fmt.Errorf("anthropic tool-result produced %d input items, want 4: %s",
			len(observation.Body.Input), truncateString(string(raw), 500))
	}
	for index, item := range observation.Body.Input {
		if _, found := item["id"]; found {
			return fmt.Errorf("anthropic tool-result input[%d] invented an item ID: %s", index, truncateString(string(raw), 500))
		}
	}
	if string(observation.Body.Input[1]["call_id"]) != `"call_2"` ||
		string(observation.Body.Input[2]["call_id"]) != `"call_2"` {
		return fmt.Errorf("anthropic tool-result lost its call ID: %s", truncateString(string(raw), 500))
	}

	penaltyID := "responses-nonzero-penalty-" + uuid.NewString()
	penalty, requestErr := sendProtocolMatrixRaw(ctx, session, "/v1/chat/completions", map[string]any{
		"model": nativeResponsesBackendModel, "frequency_penalty": 0.25,
		"messages": []map[string]string{{"role": "user", "content": "A nonzero penalty is left out toward Responses"}},
	}, false, map[string]string{"x-vsr-test-session-id": penaltyID})
	if requestErr != nil {
		return fmt.Errorf("nonzero penalty request: %w", requestErr)
	}
	warnings := penalty.Headers.Get(warningsHeader)
	if penalty.StatusCode != http.StatusOK || !hasProtocolFieldDiagnostic(warnings, "dropped", "frequency_penalty") {
		return fmt.Errorf("nonzero penalty returned HTTP %d with x-vsr-warnings %q, want 200 with frequency_penalty dropped: %s",
			penalty.StatusCode, warnings, truncateString(string(penalty.Body), 500))
	}
	raw, observationErr = lastProviderSimulatorRequest(ctx, provider, penaltyID)
	if observationErr != nil {
		return fmt.Errorf("nonzero penalty provider observation: %w", observationErr)
	}
	var sent struct {
		Body map[string]json.RawMessage `json:"body"`
	}
	if decodeErr := json.Unmarshal(raw, &sent); decodeErr != nil {
		return fmt.Errorf("nonzero penalty provider observation decode: %w", decodeErr)
	}
	if _, found := sent.Body["frequency_penalty"]; found || len(sent.Body) == 0 {
		return fmt.Errorf("the Responses provider did not receive the request without frequency_penalty: %s", truncateString(string(raw), 500))
	}
	return nil
}
