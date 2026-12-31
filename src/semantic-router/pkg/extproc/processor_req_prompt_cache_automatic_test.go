package extproc

import (
	"encoding/json"
	"fmt"
	"slices"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

const automaticPromptCacheModel = "claude-model"

func automaticPromptCacheRouter(settings config.ModelPromptCache) *OpenAIRouter {
	return &OpenAIRouter{Config: &config.RouterConfig{BackendModels: config.BackendModels{
		ModelConfig: map[string]config.ModelParams{
			automaticPromptCacheModel: {APIFormat: config.APIFormatMessages, PromptCache: settings},
		},
	}}}
}

// automaticPromptCacheRequest is a Chat client's tool loop: its system prompt
// and tools, the task, a call and the call's result.
func automaticPromptCacheRequest() *llmprotocol.Request {
	request := promptCacheTestRequest()
	request.Messages = append(request.Messages,
		llmprotocol.Message{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{
			Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{ID: "call_1", Name: "lookup", Arguments: "{}"},
		}}},
		llmprotocol.Message{Role: llmprotocol.RoleTool, Content: []llmprotocol.Content{{
			Kind: llmprotocol.ContentToolResult, ToolResult: &llmprotocol.ToolResult{
				CallID: "call_1", Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "found"}},
			},
		}}},
	)
	return request
}

func automaticPromptCacheContext(request *llmprotocol.Request, target llmprotocol.WireFormat) *RequestContext {
	return &RequestContext{
		SourceFormat:    llmprotocol.OpenAIChatV1,
		TargetFormat:    target,
		RequestModel:    automaticPromptCacheModel,
		SemanticRequest: request,
	}
}

type automaticPromptCacheWire struct {
	System []struct {
		CacheControl *struct {
			Type string `json:"type"`
			TTL  string `json:"ttl"`
		} `json:"cache_control"`
	} `json:"system"`
	Tools []struct {
		CacheControl json.RawMessage `json:"cache_control"`
	} `json:"tools"`
	Messages []struct {
		Role    string `json:"role"`
		Content []struct {
			Type         string `json:"type"`
			CacheControl *struct {
				Type string `json:"type"`
				TTL  string `json:"ttl"`
			} `json:"cache_control"`
		} `json:"content"`
	} `json:"messages"`
}

// automaticPromptCacheMarks is where the encoded request carries breakpoints,
// each with its TTL.
func automaticPromptCacheMarks(t *testing.T, body []byte) []string {
	t.Helper()
	var wire automaticPromptCacheWire
	if err := json.Unmarshal(body, &wire); err != nil {
		t.Fatalf("decode Messages request: %v", err)
	}
	var marks []string
	for index, tool := range wire.Tools {
		if len(tool.CacheControl) > 0 {
			marks = append(marks, fmt.Sprintf("tools[%d]", index))
		}
	}
	for index, block := range wire.System {
		if block.CacheControl != nil {
			marks = append(marks, fmt.Sprintf("system[%d] %s", index, block.CacheControl.TTL))
		}
	}
	for index, message := range wire.Messages {
		for _, block := range message.Content {
			if block.CacheControl != nil {
				marks = append(marks, fmt.Sprintf("messages[%d] %s %s", index, block.Type, block.CacheControl.TTL))
			}
		}
	}
	return marks
}

func requireMarks(t *testing.T, got []string, want ...string) {
	t.Helper()
	if !slices.Equal(got, want) {
		t.Fatalf("breakpoints = %q, want %q", got, want)
	}
}

func TestEncodeDispatchRequestPlacesAutomaticPromptCacheBreakpoints(t *testing.T) {
	request := automaticPromptCacheRequest()
	ctx := automaticPromptCacheContext(request, llmprotocol.AnthropicMessagesV1)

	body, err := automaticPromptCacheRouter(config.ModelPromptCache{Automatic: true}).encodeDispatchRequest(ctx)
	if err != nil {
		t.Fatalf("encode dispatch request: %v", err)
	}
	requireMarks(t, automaticPromptCacheMarks(t, body),
		"system[1] 5m", "messages[0] text 5m", "messages[2] tool_result 5m")
	if ctx.PromptCacheAction != promptCacheActionInserted || ctx.PromptCacheReason != promptCacheReasonAutomatic ||
		ctx.PromptCacheInserted != 3 || ctx.PromptCachePreserved != 0 {
		t.Fatalf("prompt cache receipt = %q %q inserted %d preserved %d",
			ctx.PromptCacheAction, ctx.PromptCacheReason, ctx.PromptCacheInserted, ctx.PromptCachePreserved)
	}
	if countPromptCacheMarkers(*request) != 0 || request.Generation != 1 {
		t.Fatalf("breakpoints leaked into the request routing holds: generation %d, %d markers",
			request.Generation, countPromptCacheMarkers(*request))
	}

	again, err := automaticPromptCacheRouter(config.ModelPromptCache{Automatic: true}).encodeDispatchRequest(ctx)
	if err != nil || string(again) != string(body) {
		t.Fatalf("a second encode changed the provider request (%v)", err)
	}
}

func TestAutomaticPromptCacheTakesOverFromTheRoutesPlugin(t *testing.T) {
	request := automaticPromptCacheRequest()
	ctx := automaticPromptCacheContext(request, llmprotocol.AnthropicMessagesV1)
	ctx.VSRSelectedDecision = promptCacheTestDecision(map[string]interface{}{"enabled": true, "ttl": "5m"})

	body, err := automaticPromptCacheRouter(config.ModelPromptCache{Automatic: true, TTL: "1h"}).encodeDispatchRequest(ctx)
	if err != nil {
		t.Fatalf("encode dispatch request: %v", err)
	}
	requireMarks(t, automaticPromptCacheMarks(t, body),
		"system[1] 1h", "messages[0] text 1h", "messages[2] tool_result 1h")
	if ctx.PromptCacheReason != promptCacheReasonAutomatic || ctx.PromptCacheInserted != 3 {
		t.Fatalf("prompt cache receipt = %q inserted %d", ctx.PromptCacheReason, ctx.PromptCacheInserted)
	}
}

func TestAutomaticPromptCacheLeavesTheClientsBreakpoints(t *testing.T) {
	request := automaticPromptCacheRequest()
	request.Messages[0].Content[0].Cache = &llmprotocol.CacheDirective{Type: "ephemeral"}
	ctx := automaticPromptCacheContext(request, llmprotocol.AnthropicMessagesV1)

	body, err := automaticPromptCacheRouter(config.ModelPromptCache{Automatic: true}).encodeDispatchRequest(ctx)
	if err != nil {
		t.Fatalf("encode dispatch request: %v", err)
	}
	requireMarks(t, automaticPromptCacheMarks(t, body), "messages[0] text ")
	if ctx.PromptCacheAction != promptCacheActionPreserved || ctx.PromptCacheReason != promptCacheReasonCallerMarkers ||
		ctx.PromptCacheInserted != 0 || ctx.PromptCachePreserved != 1 {
		t.Fatalf("prompt cache receipt = %q %q inserted %d preserved %d",
			ctx.PromptCacheAction, ctx.PromptCacheReason, ctx.PromptCacheInserted, ctx.PromptCachePreserved)
	}
}

func TestAutomaticPromptCacheNeedsTheModelsSwitchAndMessages(t *testing.T) {
	for _, check := range []struct {
		name     string
		settings config.ModelPromptCache
		target   llmprotocol.WireFormat
		model    string
	}{
		{"switch off", config.ModelPromptCache{TTL: "1h"}, llmprotocol.AnthropicMessagesV1, automaticPromptCacheModel},
		{"another model", config.ModelPromptCache{Automatic: true}, llmprotocol.AnthropicMessagesV1, "other-model"},
		{"Chat Completions backend", config.ModelPromptCache{Automatic: true}, llmprotocol.OpenAIChatV1, automaticPromptCacheModel},
		{"Responses backend", config.ModelPromptCache{Automatic: true}, llmprotocol.OpenAIResponsesV1, automaticPromptCacheModel},
	} {
		t.Run(check.name, func(t *testing.T) {
			request := automaticPromptCacheRequest()
			ctx := automaticPromptCacheContext(request, check.target)
			ctx.RequestModel = check.model

			body, err := automaticPromptCacheRouter(check.settings).encodeDispatchRequest(ctx)
			if err != nil {
				t.Fatalf("encode dispatch request: %v", err)
			}
			if check.target == llmprotocol.AnthropicMessagesV1 {
				requireMarks(t, automaticPromptCacheMarks(t, body))
			}
			if ctx.PromptCacheAction != "" {
				t.Fatalf("prompt cache receipt = %q", ctx.PromptCacheAction)
			}
		})
	}
}
