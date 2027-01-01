package testcases

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"reflect"
	"strings"

	"k8s.io/client-go/kubernetes"

	"github.com/vllm-project/semantic-router/e2e/pkg/fixtures"
	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

const (
	openRouterReplyMarker     = "__mock_openrouter_reply__"
	openRouterReplyAnswer     = "OpenRouter fixture answer"
	openRouterReasoningMarker = "__mock_openrouter_reply_reasoning__"
	openRouterReasoningText   = "Look up the result. Use the lookup tool."
	openRouterOpaqueData      = "opaque-continuity-fixture"
)

func init() {
	pkgtestcases.Register("protocol-codec-openrouter-reply", pkgtestcases.TestCase{
		Description: "OpenRouter Chat response decorations, repeated finish chunks, and reasoning details translate to every client format",
		Tags:        []string{"protocol-codec", "response-api", "provider", "streaming"},
		Fn:          testProtocolCodecOpenRouterReply,
	})
}

func testProtocolCodecOpenRouterReply(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	session, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer session.Close()
	provider, err := openProtocolCodecProviderSession(ctx, client, opts, "openai.chat.v1")
	if err != nil {
		return err
	}
	defer provider.Close()

	results := make(map[string]string, 2*len(protocolCodecE2EClients))
	for _, clientContract := range protocolCodecE2EClients {
		for _, streamed := range []bool{false, true} {
			mode := "buffered"
			if streamed {
				mode = "streamed"
			}
			cell := clientContract.name + "/" + mode
			sessionID := "openrouter-reply-" + clientContract.name + "-" + mode
			result, requestErr := sendProtocolMatrixRaw(ctx, session, clientContract.path,
				clientContract.request(chatBackendModel, openRouterReplyMarker, streamed), streamed,
				map[string]string{"x-vsr-test-session-id": sessionID})
			if requestErr != nil {
				return fmt.Errorf("%s request: %w", cell, requestErr)
			}
			if result.StatusCode != http.StatusOK {
				return fmt.Errorf("%s returned HTTP %d: %s", cell, result.StatusCode, truncateString(string(result.Body), 500))
			}
			if streamed {
				if err := clientContract.validateStream(result.Body, openRouterReplyAnswer); err != nil {
					return fmt.Errorf("%s stream: %w", cell, err)
				}
				text, err := extractProtocolStructuredOutputStreamText(clientContract.path, result.Body)
				if err != nil {
					return fmt.Errorf("%s stream text: %w", cell, err)
				}
				if text != openRouterReplyAnswer {
					return fmt.Errorf("%s duplicated or changed output after repeated terminal chunks: %q", cell, text)
				}
				if clientContract.path == "/v1/chat/completions" &&
					(strings.Count(string(result.Body), `"finish_reason":"stop"`) != 1 ||
						strings.Count(string(result.Body), "data: [DONE]") != 1) {
					return fmt.Errorf("%s emitted repeated Chat terminal chunks: %s", cell, truncateString(string(result.Body), 600))
				}
			} else {
				if err := clientContract.validateBuffered(result.Body, openRouterReplyAnswer); err != nil {
					return fmt.Errorf("%s response: %w", cell, err)
				}
				// Who served a reply and what it cost is no loss.
				warnings := result.Headers.Get(warningsHeader)
				for _, field := range []string{
					"provider", "choices.native_finish_reason", "usage.cost", "usage.is_byok",
					"usage.cost_details", "usage.server_tool_use", "usage.prompt_tokens_details.video_tokens",
					"usage.completion_tokens_details.image_tokens",
				} {
					if hasProtocolFieldDiagnostic(warnings, "dropped", field) {
						return fmt.Errorf("%s reported %s as a loss: %q", cell, field, warnings)
					}
				}
			}
			forbiddenFields := []string{
				`"provider":`, `"native_finish_reason":`, `"cost":`, `"cost_details":`, `"is_byok":`,
				`"video_tokens":`, `"image_tokens":`,
			}
			if clientContract.path != "/v1/messages" {
				forbiddenFields = append(forbiddenFields, `"server_tool_use":`)
			}
			for _, field := range forbiddenFields {
				if strings.Contains(string(result.Body), field) {
					return fmt.Errorf("%s leaked OpenRouter-only field %s: %s", cell, field, truncateString(string(result.Body), 600))
				}
			}
			if err := verifyProviderSimulatorRequest(ctx, provider, sessionID, "openai.chat.v1", openRouterReplyMarker); err != nil {
				return fmt.Errorf("%s provider dispatch: %w", cell, err)
			}
			results[cell] = "passed"
		}
	}
	if opts.SetDetails != nil {
		opts.SetDetails(map[string]interface{}{"matrix_cells": results, "backend_format": "openai.chat.v1"})
	}
	if err := testOpenRouterReasoningToolContinuity(ctx, session, provider); err != nil {
		return err
	}
	return nil
}

// The mock provider refuses a follow-up unless it receives the original blocks
// and tool call. This tests continuity through dispatch, not just response text.
func testOpenRouterReasoningToolContinuity(ctx context.Context, session, provider *fixtures.ServiceSession) error {
	for _, streamed := range []bool{false, true} {
		sessionID := fmt.Sprintf("openrouter-reasoning-%t", streamed)
		headers := map[string]string{"x-vsr-test-session-id": sessionID}
		request := map[string]any{"model": chatBackendModel, "messages": []map[string]any{{"role": "user", "content": openRouterReasoningMarker}}, "stream": streamed}
		first, err := sendProtocolMatrixRaw(ctx, session, "/v1/chat/completions", request, streamed, headers)
		if err != nil {
			return err
		}
		if first.StatusCode != http.StatusOK {
			return fmt.Errorf("OpenRouter reasoning stream=%t returned %d: %s", streamed, first.StatusCode, truncateString(string(first.Body), 500))
		}
		assistant, reasoning, err := openRouterReasoningAssistant(first.Body, streamed)
		if err != nil {
			return err
		}
		if reasoning != openRouterReasoningText {
			return fmt.Errorf("OpenRouter reasoning stream=%t lost the display text: %q", streamed, reasoning)
		}
		if details, ok := assistant["reasoning_details"].([]any); !ok || len(details) == 0 {
			return fmt.Errorf("OpenRouter reasoning stream=%t lost typed blocks", streamed)
		}
		request["messages"] = []map[string]any{{"role": "user", "content": openRouterReasoningMarker}, assistant, {"role": "tool", "tool_call_id": "openrouter-call-1", "content": "result"}}
		second, err := sendProtocolMatrixRaw(ctx, session, "/v1/chat/completions", request, streamed, headers)
		if err != nil {
			return err
		}
		if second.StatusCode != http.StatusOK || !strings.Contains(string(second.Body), openRouterReplyAnswer) {
			return fmt.Errorf("OpenRouter reasoning follow-up stream=%t failed: HTTP %d %s", streamed, second.StatusCode, truncateString(string(second.Body), 500))
		}
		observed, err := lastProviderSimulatorRequest(ctx, provider, sessionID)
		if err != nil {
			return err
		}
		var wire struct {
			Body struct {
				Messages []map[string]any `json:"messages"`
			} `json:"body"`
		}
		if err := json.Unmarshal(observed, &wire); err != nil {
			return err
		}
		if len(wire.Body.Messages) != 3 {
			return fmt.Errorf("OpenRouter follow-up lost conversation messages")
		}
		forwarded := wire.Body.Messages[1]
		want, _ := json.Marshal(assistant["reasoning_details"])
		got, _ := json.Marshal(forwarded["reasoning_details"])
		if string(want) != string(got) {
			return fmt.Errorf("OpenRouter follow-up changed reasoning details: want %s got %s", want, got)
		}
		if !reflect.DeepEqual(assistant["tool_calls"], forwarded["tool_calls"]) {
			return fmt.Errorf("OpenRouter follow-up changed the tool call")
		}
		for _, alias := range []string{"reasoning", "reasoning_content"} {
			if _, found := forwarded[alias]; found {
				return fmt.Errorf("OpenRouter follow-up stream=%t forwarded the reasoning text twice as %s", streamed, alias)
			}
		}
	}
	if err := testOpenRouterReasoningForMessagesClient(ctx, session); err != nil {
		return err
	}
	return testOpenRouterClaudeToolLoop(ctx, session)
}

// Mixed and Gemini replies still diagnose unmapped details. Only the
// buffered mixed reply contains a Claude signature.
func testOpenRouterReasoningForMessagesClient(ctx context.Context, session *fixtures.ServiceSession) error {
	client := protocolCodecE2EClient{name: "anthropic_messages", path: "/v1/messages"}
	for _, streamed := range []bool{false, true} {
		headers := map[string]string{"x-vsr-test-session-id": fmt.Sprintf("openrouter-reasoning-messages-%t", streamed)}
		result, err := sendProtocolMatrixRaw(ctx, session, client.path, client.request(chatBackendModel, openRouterReasoningMarker, streamed), streamed, headers)
		if err != nil {
			return err
		}
		if result.StatusCode != http.StatusOK {
			return fmt.Errorf("a Messages client of OpenRouter reasoning stream=%t returned %d: %s", streamed, result.StatusCode, truncateString(string(result.Body), 500))
		}
		body := string(result.Body)
		if !strings.Contains(body, "Use the lookup tool.") || strings.Contains(body, openRouterOpaqueData) || strings.Contains(body, "reasoning_details") {
			return fmt.Errorf("a Messages client of OpenRouter reasoning stream=%t did not degrade to the reasoning text: %s", streamed, truncateString(body, 600))
		}
		// A stream has sent its headers before the drop is known, so only a
		// buffered reply can report it in x-vsr-warnings.
		if strings.Contains(body, "fixture-signature") == streamed {
			return fmt.Errorf("unexpected Claude signature in mixed-provider reply, stream=%t", streamed)
		}
		if !streamed && !hasProtocolFieldDiagnostic(result.Headers.Get(warningsHeader), "dropped", "reasoning_details") {
			return fmt.Errorf("a Messages client dropped continuity blocks without a diagnostic: %q", result.Headers.Get(warningsHeader))
		}
	}
	return nil
}

// openRouterReasoningAssistant rebuilds the assistant message a client returns
// with tool results, and the reasoning text it renders. Stream fragments of one
// block share a type and index and are concatenated in order.
func openRouterReasoningAssistant(body []byte, streamed bool) (map[string]any, string, error) {
	if !streamed {
		var wire struct {
			Choices []struct {
				Message map[string]any `json:"message"`
			} `json:"choices"`
		}
		if err := json.Unmarshal(body, &wire); err != nil {
			return nil, "", err
		}
		if len(wire.Choices) != 1 {
			return nil, "", fmt.Errorf("OpenRouter reasoning response must contain one choice")
		}
		message := wire.Choices[0].Message
		reasoning, _ := message["reasoning_content"].(string)
		return message, reasoning, nil
	}
	var reasoning strings.Builder
	details := make([]any, 0, 2)
	calls := make([]any, 0, 1)
	finished, done := false, false
	for _, line := range strings.Split(string(body), "\n") {
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		data := strings.TrimPrefix(line, "data: ")
		if data == "[DONE]" {
			done = true
			continue
		}
		var chunk struct {
			Error   json.RawMessage `json:"error"`
			Choices []struct {
				Delta struct {
					Reasoning        *string          `json:"reasoning"`
					ReasoningContent *string          `json:"reasoning_content"`
					Details          []map[string]any `json:"reasoning_details"`
					Calls            []map[string]any `json:"tool_calls"`
				} `json:"delta"`
				Finish *string `json:"finish_reason"`
			} `json:"choices"`
		}
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			return nil, "", err
		}
		if len(chunk.Error) > 0 {
			return nil, "", fmt.Errorf("OpenRouter reasoning stream emitted an error: %s", chunk.Error)
		}
		for _, choice := range chunk.Choices {
			// A same-format Chat stream passes the provider's deltas through, so
			// the text keeps OpenRouter's field name.
			if choice.Delta.ReasoningContent != nil {
				return nil, "", fmt.Errorf("a Chat stream renamed the provider's reasoning field")
			}
			if choice.Delta.Reasoning != nil {
				reasoning.WriteString(*choice.Delta.Reasoning)
			}
			for _, fragment := range choice.Delta.Details {
				details = appendReasoningFragment(details, fragment)
			}
			for _, call := range choice.Delta.Calls {
				delete(call, "index")
				calls = append(calls, call)
			}
			if choice.Finish != nil {
				if *choice.Finish != "tool_calls" || finished {
					return nil, "", fmt.Errorf("OpenRouter reasoning stream has an invalid terminal")
				}
				finished = true
			}
		}
	}
	if !finished || !done || len(calls) != 1 {
		return nil, "", fmt.Errorf("OpenRouter reasoning stream did not complete one tool call")
	}
	assistant := map[string]any{"role": "assistant", "content": nil, "reasoning": reasoning.String(), "reasoning_details": details, "tool_calls": calls}
	return assistant, reasoning.String(), nil
}

func appendReasoningFragment(details []any, fragment map[string]any) []any {
	for _, existing := range details {
		block := existing.(map[string]any)
		if block["type"] != fragment["type"] || block["index"] != fragment["index"] {
			continue
		}
		for _, field := range []string{"text", "signature", "summary", "data"} {
			if value, ok := fragment[field].(string); ok {
				previous, _ := block[field].(string)
				block[field] = previous + value
			}
		}
		return details
	}
	return append(details, fragment)
}

// The simulator accepts the tool result only with all original Claude
// payloads in order, without the OpenRouter ids or indices Messages lacks.
func testOpenRouterClaudeToolLoop(ctx context.Context, session *fixtures.ServiceSession) error {
	client := protocolCodecE2EClient{path: "/v1/messages"}
	for _, streamed := range []bool{false, true} {
		headers := map[string]string{"x-vsr-session-id": fmt.Sprintf("openrouter-claude-%t", streamed)}
		request := client.request("mock/openrouter-claude", openRouterReasoningMarker, streamed)
		request["tools"] = []map[string]any{{"name": "lookup", "input_schema": map[string]string{"type": "object"}}}
		first, err := sendProtocolMatrixRaw(ctx, session, client.path, request, streamed, headers)
		if err != nil {
			return err
		}
		if first.StatusCode != http.StatusOK || hasProtocolFieldDiagnostic(first.Headers.Get(warningsHeader), "dropped", "reasoning_details") {
			return fmt.Errorf("initial Claude tool turn stream=%t returned HTTP %d, warnings %q", streamed, first.StatusCode, first.Headers.Get(warningsHeader))
		}
		blocks, err := openRouterClaudeBlocks(first.Body, streamed)
		if err != nil {
			return err
		}
		if len(blocks) != 4 || blocks[0]["type"] != "thinking" || blocks[0]["thinking"] != openRouterReasoningText ||
			blocks[0]["signature"] != "fixture-signature" || blocks[1]["type"] != "redacted_thinking" || blocks[1]["data"] != openRouterOpaqueData ||
			blocks[2]["type"] != "thinking" || blocks[2]["thinking"] != "" || blocks[2]["signature"] != "fixture-hidden-signature" ||
			blocks[3]["type"] != "tool_use" || blocks[3]["name"] != "lookup" || blocks[3]["id"] != "toolu_fixture" {
			return fmt.Errorf("initial Claude tool turn stream=%t lost or reordered thinking or tool blocks", streamed)
		}
		request["messages"] = []map[string]any{
			{"role": "user", "content": openRouterReasoningMarker},
			{"role": "assistant", "content": blocks},
			{"role": "user", "content": []map[string]any{{"type": "tool_result", "tool_use_id": blocks[3]["id"], "content": "result"}}},
		}
		second, err := sendProtocolMatrixRaw(ctx, session, client.path, request, streamed, headers)
		if err != nil {
			return err
		}
		if second.StatusCode != http.StatusOK {
			return fmt.Errorf("follow-up with Claude reasoning stream=%t failed: HTTP %d %s", streamed, second.StatusCode, truncateString(string(second.Body), 500))
		}
		answer, err := openRouterClaudeBlocks(second.Body, streamed)
		if err != nil {
			return fmt.Errorf("follow-up with Claude reasoning stream=%t: %w", streamed, err)
		}
		if len(answer) != 1 || answer[0]["type"] != "text" || answer[0]["text"] != openRouterReplyAnswer {
			return fmt.Errorf("unexpected Claude follow-up answer stream=%t: %s", streamed, truncateString(string(second.Body), 500))
		}
	}
	return nil
}

func openRouterClaudeBlocks(body []byte, streamed bool) ([]map[string]any, error) {
	if !streamed {
		var reply struct{ Content []map[string]any }
		err := json.Unmarshal(body, &reply)
		return reply.Content, err
	}
	// An SSE error can be named only in the event field, outside the JSON.
	for line := range strings.Lines(string(body)) {
		if name, ok := strings.CutPrefix(line, "event:"); ok && strings.TrimSpace(name) == "error" {
			return nil, fmt.Errorf("unexpected error event in Claude stream")
		}
	}
	var blocks []map[string]any
	var args strings.Builder
	stopped := false
	for _, data := range protocolSSEDataFrames(body) {
		var event struct {
			Type  string
			Index int
			Block map[string]any `json:"content_block"`
			Delta struct {
				Type, Thinking, Signature, Text string
				PartialJSON                     string `json:"partial_json"`
			}
		}
		if err := json.Unmarshal([]byte(data), &event); err != nil {
			return nil, err
		}
		if stopped {
			return nil, fmt.Errorf("unexpected %q after Claude message_stop", event.Type)
		}
		switch event.Type {
		case "error":
			return nil, fmt.Errorf("error in Claude stream: %s", truncateString(data, 500))
		case "message_stop":
			stopped = true
		case "content_block_start":
			if event.Index != len(blocks) || event.Block == nil {
				return nil, fmt.Errorf("unexpected Claude block start %d", event.Index)
			}
			blocks = append(blocks, event.Block)
		case "content_block_delta":
			if event.Index < 0 || event.Index >= len(blocks) {
				return nil, fmt.Errorf("unexpected Claude block delta %d", event.Index)
			}
			block := blocks[event.Index]
			switch event.Delta.Type {
			case "thinking_delta", "signature_delta", "text_delta":
				field := strings.TrimSuffix(event.Delta.Type, "_delta")
				text, _ := block[field].(string)
				block[field] = text + event.Delta.Thinking + event.Delta.Signature + event.Delta.Text
			case "input_json_delta":
				args.WriteString(event.Delta.PartialJSON)
			}
		case "content_block_stop":
			if args.Len() > 0 {
				var input map[string]any
				if err := json.Unmarshal([]byte(args.String()), &input); err != nil {
					return nil, err
				}
				blocks[len(blocks)-1]["input"] = input
				args.Reset()
			}
		}
	}
	if !stopped {
		return nil, fmt.Errorf("missing Claude message_stop")
	}
	return blocks, nil
}
