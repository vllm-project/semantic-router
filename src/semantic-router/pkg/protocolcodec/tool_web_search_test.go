package protocolcodec

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// codexWebSearchRequest is a Codex call with web search on: its function tools
// and the hosted web search tool, as Codex 0.176 declares it in cached mode.
const codexWebSearchRequest = `{"model":"m","input":"What changed in the latest kernel?","tool_choice":"auto","tools":[
	{"type":"function","name":"exec_command","parameters":{"type":"object"}},
	{"type":"%s","external_web_access":false,"search_context_size":"medium"}]}`

// OpenAI's hosted web search, whatever its name, reaches a Responses backend
// as written. Any other format refuses it, naming the setting that accepts
// the loss; with tools.web_search accepted, the request reaches it without the
// tool, whether the Router re-encodes it or not, and the loss is reported once.
func TestWebSearchToolOptIn(t *testing.T) {
	for _, toolType := range []string{"web_search", "web_search_2025_08_26", "web_search_preview", "web_search_preview_2025_03_11"} {
		body := strings.Replace(codexWebSearchRequest, "%s", toolType, 1)
		t.Run(toolType+"->responses", func(t *testing.T) {
			result, err := NewBuiltinEngine().TranslateRequest(llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIResponsesV1, []byte(body),
				func(request *llmprotocol.Request) error { request.Model = "routed"; return nil })
			if err != nil {
				t.Fatal(err)
			}
			var sent struct {
				Tools []json.RawMessage `json:"tools"`
			}
			if err := json.Unmarshal(result.Body, &sent); err != nil || len(sent.Tools) != 2 {
				t.Fatalf("backend body = %s (%v), want both tools", result.Body, err)
			}
			requireJSONEqual(t, "web search tool", sent.Tools[1], `{"type":"`+toolType+`","external_web_access":false,"search_context_size":"medium"}`)
		})
		for _, target := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1} {
			t.Run(toolType+"->"+string(target), func(t *testing.T) {
				_, err := NewBuiltinEngine().TranslateRequest(llmprotocol.OpenAIResponsesV1, target, []byte(body), nil)
				assertProtocolError(t, err, llmprotocol.ErrorUnsupportedFeature, "unsupported_tool")
				if !strings.Contains(err.Error(), "tools.web_search in global.router.allow_lossy_translation") {
					t.Fatalf("the refusal names no setting that accepts the loss: %v", err)
				}

				policy := llmprotocol.DefaultPolicy()
				policy.AllowedLossyFields = []string{llmprotocol.LossyFieldWebSearchTool}
				engine, err := NewEngine(NewBuiltinRegistry(), policy)
				if err != nil {
					t.Fatal(err)
				}
				for name, mutate := range map[string]func(*llmprotocol.Request) error{
					"untouched": nil,
					"routed":    func(request *llmprotocol.Request) error { request.Model = "routed"; return nil },
				} {
					result, err := engine.TranslateRequest(llmprotocol.OpenAIResponsesV1, target, []byte(body), mutate)
					if err != nil {
						t.Fatalf("%s: opted-in translation failed: %v", name, err)
					}
					if bytes.Contains(result.Body, []byte("web_search")) || bytes.Contains(result.Body, []byte("external_web_access")) {
						t.Fatalf("%s: backend body still carries web search: %s", name, result.Body)
					}
					if !bytes.Contains(result.Body, []byte("exec_command")) {
						t.Fatalf("%s: backend body lost the function tool: %s", name, result.Body)
					}
					var dropped []llmprotocol.Diagnostic
					for _, diagnostic := range result.Diagnostics {
						if diagnostic.Field == llmprotocol.LossyFieldWebSearchTool {
							dropped = append(dropped, diagnostic)
						}
					}
					if len(dropped) != 1 || dropped[0].Action != llmprotocol.DiagnosticDropped {
						t.Fatalf("%s: want one dropped tools.web_search diagnostic, got %+v", name, result.Diagnostics)
					}
				}
			})
		}
	}
}

// A tool choice that forces web search is still refused, since the Router
// does not carry it.
func TestWebSearchToolChoiceIsRefused(t *testing.T) {
	_, err := NewBuiltinEngine().TranslateRequest(llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIResponsesV1,
		[]byte(`{"model":"m","input":"hi","tool_choice":{"type":"web_search_preview"},"tools":[{"type":"web_search_preview"}]}`), nil)
	assertProtocolError(t, err, llmprotocol.ErrorUnsupportedFeature, "unsupported_tool_choice")
}
