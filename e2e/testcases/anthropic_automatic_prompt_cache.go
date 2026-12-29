package testcases

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"time"

	"k8s.io/client-go/kubernetes"

	"github.com/vllm-project/semantic-router/e2e/pkg/fixtures"
	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

const automaticPromptCacheProbe = "__AUTO_PROMPT_CACHE__"

func init() {
	pkgtestcases.Register("anthropic-automatic-prompt-cache", pkgtestcases.TestCase{
		Description: "A model with automatic prompt caching gets breakpoints on its system prompt and conversation when the client sent none",
		Tags:        []string{"anthropic", "cache", "protocol-codec", "streaming"},
		Fn:          testAnthropicAutomaticPromptCache,
	})
}

func testAnthropicAutomaticPromptCache(
	ctx context.Context,
	client *kubernetes.Clientset,
	opts pkgtestcases.TestCaseOptions,
) error {
	session, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer session.Close()
	backendSession, err := openProtocolCodecProviderSession(ctx, client, opts, "anthropic.messages.v1")
	if err != nil {
		return err
	}
	defer backendSession.Close()

	// A tool loop's second request: the task, a call and its result. The
	// Router marks the system prompt, the task (where the first request
	// ended) and the result (where this one ends), never the tools.
	loopMarks := []string{
		"system You are a coding agent.",
		"user text " + automaticPromptCacheProbe + " fix the failing test",
		"user tool_result call_1",
	}
	for _, check := range []struct {
		name   string
		path   string
		body   map[string]any
		stream bool
		want   []string
	}{
		{"chat", "/v1/chat/completions", automaticPromptCacheChatLoop(false), false, loopMarks},
		{"chat stream", "/v1/chat/completions", automaticPromptCacheChatLoop(true), true, loopMarks},
		{"responses", "/v1/responses", automaticPromptCacheResponsesLoop(), false, loopMarks},
		{"chat first turn", "/v1/chat/completions", automaticPromptCacheFirstTurn(), false, []string{
			"system You are a coding agent.",
			"user text " + automaticPromptCacheProbe + " fix the failing test",
		}},
	} {
		if err := validateAutomaticPromptCache(ctx, session, backendSession, check.path, check.body, check.stream, check.want, opts.Verbose); err != nil {
			return fmt.Errorf("%s: %w", check.name, err)
		}
	}
	if err := validateAutomaticPromptCacheLeavesCallerMarkers(ctx, session, backendSession); err != nil {
		return err
	}
	if err := validateAutomaticPromptCacheReads(ctx, session); err != nil {
		return err
	}
	if opts.SetDetails != nil {
		opts.SetDetails(map[string]interface{}{
			"chat_marked": true, "stream_marked": true, "responses_marked": true,
			"first_turn_marked": true, "caller_preserved": true, "repeat_read": true,
		})
	}
	return nil
}

func validateAutomaticPromptCache(
	ctx context.Context,
	session *fixtures.ServiceSession,
	backendSession *fixtures.ServiceSession,
	path string,
	body map[string]any,
	stream bool,
	want []string,
	verbose bool,
) error {
	sessionID := fmt.Sprintf("auto-prompt-cache-%d", time.Now().UnixNano())
	result, err := sendProtocolMatrixRaw(ctx, session, path, body, stream, map[string]string{
		"x-vsr-debug": "true", "x-vsr-test-session-id": sessionID,
	})
	if err != nil {
		return err
	}
	if result.StatusCode != http.StatusOK {
		return fmt.Errorf("HTTP %d: %s", result.StatusCode, truncateString(string(result.Body), 600))
	}
	if stream && !bytes.Contains(result.Body, []byte("data: ")) {
		return fmt.Errorf("the stream is invalid: %s", truncateString(string(result.Body), 600))
	}
	if receiptErr := expectPromptCacheReceipt(result.Headers, "inserted", "automatic", fmt.Sprint(len(want)), ""); receiptErr != nil {
		return receiptErr
	}
	forwarded, err := lastProviderSimulatorRequest(ctx, backendSession, sessionID)
	if err != nil {
		return err
	}
	marks, err := automaticPromptCacheMarks(forwarded)
	if err != nil {
		return err
	}
	if !slices.Equal(marks, want) {
		return fmt.Errorf("breakpoints = %q, want %q: %s", marks, want, truncateString(string(forwarded), 1200))
	}
	if verbose {
		fmt.Printf("[AutoPromptCache] path=%s stream=%t action=%q reason=%q inserted=%q breakpoints=%q\n",
			path, stream, traceValue(result.Headers, "prompt_cache"), traceParam(result.Headers, "prompt_cache", "reason"),
			traceParam(result.Headers, "prompt_cache", "inserted"), marks)
	}
	return nil
}

// A client that places its own breakpoint keeps it, and gets no other.
func validateAutomaticPromptCacheLeavesCallerMarkers(
	ctx context.Context,
	session *fixtures.ServiceSession,
	backendSession *fixtures.ServiceSession,
) error {
	sessionID := fmt.Sprintf("auto-prompt-cache-caller-%d", time.Now().UnixNano())
	body := automaticPromptCacheChatLoop(false)
	messages := body["messages"].([]any)
	messages[1] = map[string]any{"role": "user", "content": []any{map[string]any{
		"type": "text", "text": automaticPromptCacheProbe + " fix the failing test",
		"cache_control": map[string]any{"type": "ephemeral", "ttl": "1h"},
	}}}
	result, err := sendProtocolMatrixRaw(ctx, session, "/v1/chat/completions", body, false, map[string]string{
		"x-vsr-debug": "true", "x-vsr-test-session-id": sessionID,
	})
	if err != nil {
		return err
	}
	if result.StatusCode != http.StatusOK {
		return fmt.Errorf("caller marker request returned HTTP %d: %s", result.StatusCode, truncateString(string(result.Body), 600))
	}
	if receiptErr := expectPromptCacheReceipt(result.Headers, "preserved", "caller_markers", "", "1"); receiptErr != nil {
		return fmt.Errorf("caller marker receipt: %w", receiptErr)
	}
	forwarded, err := lastProviderSimulatorRequest(ctx, backendSession, sessionID)
	if err != nil {
		return err
	}
	marks, err := automaticPromptCacheMarks(forwarded)
	if err != nil {
		return err
	}
	if want := []string{"user text " + automaticPromptCacheProbe + " fix the failing test"}; !slices.Equal(marks, want) {
		return fmt.Errorf("caller marker changed: breakpoints = %q, want %q", marks, want)
	}
	return nil
}

// The breakpoints make the provider cache: the same request again reads what
// the first one wrote.
func validateAutomaticPromptCacheReads(ctx context.Context, session *fixtures.ServiceSession) error {
	sessionID := fmt.Sprintf("auto-prompt-cache-read-%d", time.Now().UnixNano())
	var cached int64
	for attempt := 0; attempt < 2; attempt++ {
		body, err := sendChatCacheRequest(ctx, session, automaticPromptCacheChatLoop(false), sessionID)
		if err != nil {
			return err
		}
		if cached, err = chatCachedInputTokens(body); err != nil {
			return err
		}
		if attempt == 0 && cached != 0 {
			return fmt.Errorf("the first request read %d cached tokens", cached)
		}
	}
	if cached <= 0 {
		return fmt.Errorf("the repeated request read no cached tokens")
	}
	return nil
}

// automaticPromptCacheMarks lists the blocks of a forwarded Messages request
// that carry cache_control, by where they are and what they hold.
func automaticPromptCacheMarks(forwarded []byte) ([]string, error) {
	type block struct {
		Type         string                 `json:"type"`
		Text         string                 `json:"text"`
		ToolUseID    string                 `json:"tool_use_id"`
		CacheControl *forwardedCacheControl `json:"cache_control"`
	}
	var debug struct {
		Body struct {
			System []block `json:"system"`
			Tools  []struct {
				Name         string                 `json:"name"`
				CacheControl *forwardedCacheControl `json:"cache_control"`
			} `json:"tools"`
			Messages []struct {
				Role    string  `json:"role"`
				Content []block `json:"content"`
			} `json:"messages"`
		} `json:"body"`
	}
	if err := json.Unmarshal(forwarded, &debug); err != nil {
		return nil, fmt.Errorf("decode provider request: %w", err)
	}
	var marks []string
	for _, tool := range debug.Body.Tools {
		if tool.CacheControl != nil {
			marks = append(marks, "tool "+tool.Name)
		}
	}
	for _, system := range debug.Body.System {
		if system.CacheControl != nil {
			marks = append(marks, "system "+system.Text)
		}
	}
	for _, message := range debug.Body.Messages {
		for _, content := range message.Content {
			if content.CacheControl != nil {
				marks = append(marks, message.Role+" "+content.Type+" "+content.Text+content.ToolUseID)
			}
		}
	}
	return marks, nil
}

func automaticPromptCacheTools() []any {
	return []any{promptCachePolicyTool("read", "Read a file"), promptCachePolicyTool("write", "Write a file")}
}

func automaticPromptCacheFirstTurn() map[string]any {
	return map[string]any{
		"model": "vllm-sr/auto", "max_tokens": 16,
		"messages": []any{
			map[string]any{"role": "system", "content": "You are a coding agent."},
			map[string]any{"role": "user", "content": automaticPromptCacheProbe + " fix the failing test"},
		},
		"tools": automaticPromptCacheTools(),
	}
}

func automaticPromptCacheChatLoop(stream bool) map[string]any {
	return map[string]any{
		"model": "vllm-sr/auto", "max_tokens": 16, "stream": stream,
		"messages": []any{
			map[string]any{"role": "system", "content": "You are a coding agent."},
			map[string]any{"role": "user", "content": automaticPromptCacheProbe + " fix the failing test"},
			map[string]any{"role": "assistant", "content": nil, "tool_calls": []any{map[string]any{
				"id": "call_1", "type": "function",
				"function": map[string]any{"name": "read", "arguments": `{"path":"cache_test.go"}`},
			}}},
			map[string]any{"role": "tool", "tool_call_id": "call_1", "content": "package cache"},
		},
		"tools": automaticPromptCacheTools(),
	}
}

func automaticPromptCacheResponsesLoop() map[string]any {
	return map[string]any{
		"model": "vllm-sr/auto", "max_output_tokens": 16, "store": false,
		"instructions": "You are a coding agent.",
		"input": []any{
			map[string]any{"type": "message", "role": "user", "content": []any{
				map[string]any{"type": "input_text", "text": automaticPromptCacheProbe + " fix the failing test"},
			}},
			map[string]any{"type": "function_call", "call_id": "call_1", "name": "read", "arguments": `{"path":"cache_test.go"}`},
			map[string]any{"type": "function_call_output", "call_id": "call_1", "output": "package cache"},
		},
		"tools": []any{
			map[string]any{"type": "function", "name": "read", "parameters": map[string]any{"type": "object", "properties": map[string]any{}}},
			map[string]any{"type": "function", "name": "write", "parameters": map[string]any{"type": "object", "properties": map[string]any{}}},
		},
	}
}
