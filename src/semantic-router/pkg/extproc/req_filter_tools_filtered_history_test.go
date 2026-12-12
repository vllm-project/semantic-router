package extproc

import (
	"encoding/json"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func filteredHistoryRequest(withHistory bool, names ...string) *llmprotocol.Request {
	request := &llmprotocol.Request{Messages: []llmprotocol.Message{
		{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "go"}}},
	}}
	for _, name := range names {
		request.Tools = append(request.Tools, llmprotocol.Tool{Name: name, InputSchema: json.RawMessage(`{"type":"object"}`)})
	}
	if withHistory {
		request.Messages = append(request.Messages,
			llmprotocol.Message{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{
				{Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{ID: "c1", Name: "admin", Arguments: `{}`}},
			}},
			llmprotocol.Message{Role: llmprotocol.RoleTool, Content: []llmprotocol.Content{
				{Kind: llmprotocol.ContentToolResult, ToolResult: &llmprotocol.ToolResult{CallID: "c1"}},
			}})
	}
	return request
}

func TestFilteredPolicyDropsToolHistoryWhenNoToolRemains(t *testing.T) {
	request := filteredHistoryRequest(true, "admin")
	applyToolsPolicy(request, &config.ToolsPolicyConfig{Mode: config.ToolsPolicyModeFiltered, BlockTools: []string{"admin"}})
	if len(request.Tools) != 0 || len(request.Messages) != 1 {
		t.Fatalf("tools=%d messages=%d, want 0 and 1", len(request.Tools), len(request.Messages))
	}
}

func TestFilteredPolicyKeepsToolHistoryWhileAToolRemains(t *testing.T) {
	request := filteredHistoryRequest(true, "admin", "lookup")
	applyToolsPolicy(request, &config.ToolsPolicyConfig{Mode: config.ToolsPolicyModeFiltered, BlockTools: []string{"admin"}})
	if len(request.Tools) != 1 || len(request.Messages) != 3 {
		t.Fatalf("tools=%d messages=%d, want 1 and 3", len(request.Tools), len(request.Messages))
	}
}

func TestFilteredPolicyLeavesAToollessRequestAlone(t *testing.T) {
	request := filteredHistoryRequest(true)
	generation := request.Generation
	applyToolsPolicy(request, &config.ToolsPolicyConfig{Mode: config.ToolsPolicyModeFiltered, BlockTools: []string{"admin"}})
	if len(request.Messages) != 3 || request.Generation != generation {
		t.Fatalf("messages=%d generation %d to %d, want 3 and unchanged", len(request.Messages), generation, request.Generation)
	}
}
