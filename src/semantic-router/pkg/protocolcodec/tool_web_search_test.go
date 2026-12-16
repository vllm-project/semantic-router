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
// as written and a Messages one as Anthropic's web search, without the
// settings Anthropic's lacks.
func TestWebSearchToolReachesEitherVendor(t *testing.T) {
	for _, toolType := range []string{"web_search", "web_search_2025_08_26", "web_search_preview", "web_search_preview_2025_03_11"} {
		body := strings.Replace(codexWebSearchRequest, "%s", toolType, 1)
		for target, want := range map[llmprotocol.WireFormat]string{
			llmprotocol.OpenAIResponsesV1:   `{"type":"` + toolType + `","external_web_access":false,"search_context_size":"medium"}`,
			llmprotocol.AnthropicMessagesV1: `{"type":"web_search_20250305","name":"web_search"}`,
		} {
			t.Run(toolType+"->"+string(target), func(t *testing.T) {
				result, err := NewBuiltinEngine().TranslateRequest(llmprotocol.OpenAIResponsesV1, target, []byte(body),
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
				requireJSONEqual(t, "web search tool", sent.Tools[1], want)
			})
		}
	}
}

// The tools carry the allowed domains and approximate location both have.
func TestWebSearchToolSettingsCrossVendors(t *testing.T) {
	responses := `{"model":"m","input":"hi","tools":[{"type":"web_search","search_context_size":"high",
		"filters":{"allowed_domains":["kernel.org"]},
		"user_location":{"type":"approximate","country":"US","city":"Austin","region":"","timezone":null}}]}`
	result, err := NewBuiltinEngine().TranslateRequest(llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1, []byte(responses), nil)
	if err != nil {
		t.Fatal(err)
	}
	var messages struct {
		Tools []json.RawMessage `json:"tools"`
	}
	if err = json.Unmarshal(result.Body, &messages); err != nil || len(messages.Tools) != 1 {
		t.Fatalf("Messages body = %s (%v)", result.Body, err)
	}
	requireJSONEqual(t, "Anthropic tool", messages.Tools[0], `{"type":"web_search_20250305","name":"web_search",
		"allowed_domains":["kernel.org"],"user_location":{"type":"approximate","country":"US","city":"Austin"}}`)

	anthropic := `{"model":"m","max_tokens":64,"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"web_search_20250305",
		"name":"web_search","max_uses":8,"allowed_domains":["go.dev"],"user_location":{"type":"approximate","timezone":"Europe/Berlin"}}]}`
	result, err = NewBuiltinEngine().TranslateRequest(llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIResponsesV1, []byte(anthropic), nil)
	if err != nil {
		t.Fatal(err)
	}
	var hosted struct {
		Tools []json.RawMessage `json:"tools"`
	}
	if err = json.Unmarshal(result.Body, &hosted); err != nil || len(hosted.Tools) != 1 {
		t.Fatalf("Responses body = %s (%v)", result.Body, err)
	}
	requireJSONEqual(t, "Responses tool", hosted.Tools[0], `{"type":"web_search","filters":{"allowed_domains":["go.dev"]},
		"user_location":{"type":"approximate","timezone":"Europe/Berlin"}}`)
	var approximated int
	for _, diagnostic := range result.Diagnostics {
		if diagnostic.Field == llmprotocol.LossyFieldWebSearchTool && diagnostic.Action == llmprotocol.DiagnosticApproximated {
			approximated++
		}
	}
	if approximated != 1 {
		t.Fatalf("want one approximated tools.web_search diagnostic, got %+v", result.Diagnostics)
	}
}

// A backend that runs neither vendor's search, such as a Chat one, refuses
// either tool, naming the setting that accepts the loss. With tools.web_search
// accepted, the request reaches it without the tool, whether the Router
// re-encodes it or not, and the loss is reported once.
func TestWebSearchToolOptIn(t *testing.T) {
	bodies := map[string]llmprotocol.WireFormat{
		strings.Replace(codexWebSearchRequest, "%s", "web_search", 1): llmprotocol.OpenAIResponsesV1,
		`{"model":"m","max_tokens":64,"messages":[{"role":"user","content":"What changed in the latest kernel?"}],
			"tools":[{"name":"exec_command","input_schema":{"type":"object"}},` + webSearchTool + `]}`: llmprotocol.AnthropicMessagesV1,
	}
	for body, source := range bodies {
		t.Run(string(source), func(t *testing.T) {
			_, err := NewBuiltinEngine().TranslateRequest(source, llmprotocol.OpenAIChatV1, []byte(body), nil)
			if err == nil {
				t.Fatal("a Chat backend accepted web search")
			}
			if source == llmprotocol.OpenAIResponsesV1 && !strings.Contains(err.Error(), "tools.web_search in global.router.allow_lossy_translation") {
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
				result, err := engine.TranslateRequest(source, llmprotocol.OpenAIChatV1, []byte(body), mutate)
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

// A tool choice that forces web search is still refused, since the Router
// does not carry it, so a forced search is never answered without searching.
func TestWebSearchToolChoiceIsRefused(t *testing.T) {
	_, err := NewBuiltinEngine().TranslateRequest(llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIResponsesV1,
		[]byte(`{"model":"m","input":"hi","tool_choice":{"type":"web_search_preview"},"tools":[{"type":"web_search_preview"}]}`), nil)
	assertProtocolError(t, err, llmprotocol.ErrorUnsupportedFeature, "unsupported_tool_choice")

	_, err = NewBuiltinEngine().TranslateRequest(llmprotocol.AnthropicMessagesV1, llmprotocol.AnthropicMessagesV1,
		[]byte(`{"model":"m","max_tokens":64,"tool_choice":{"type":"tool","name":"web_search"},"tools":[{"name":"lookup","input_schema":{"type":"object"}},`+
			webSearchTool+`],"messages":[{"role":"user","content":"hi"}]}`), nil)
	if err == nil {
		t.Fatal("a tool choice forcing Anthropic's web search was accepted")
	}
}

// A request made for its web search, whose only tool it is, never reaches a
// backend without it, even with the loss accepted: its answer would be made
// up. The refusal says the setting does not drop it.
func TestAWebSearchRequestIsNeverSentWithoutTheSearch(t *testing.T) {
	policy := llmprotocol.DefaultPolicy()
	policy.AllowedLossyFields = []string{llmprotocol.LossyFieldWebSearchTool}
	engine, err := NewEngine(NewBuiltinRegistry(), policy)
	if err != nil {
		t.Fatal(err)
	}
	_, err = engine.TranslateRequest(llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIChatV1,
		[]byte(`{"model":"m","input":"What changed in the latest kernel?","tools":[{"type":"web_search"}]}`), nil)
	assertProtocolError(t, err, llmprotocol.ErrorUnsupportedFeature, "unsupported_tool")
	if !strings.Contains(err.Error(), "never drops a tool the request is made for") {
		t.Fatalf("the refusal does not say the setting keeps the search: %v", err)
	}
	_, err = engine.TranslateRequest(llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIChatV1,
		[]byte(`{"model":"m","max_tokens":64,"tools":[`+webSearchTool+`],"messages":[{"role":"user","content":"Perform a web search for the query: latest kernel"}]}`), nil)
	if err == nil {
		t.Fatal("a Chat backend got Claude Code's web search call without the search")
	}
}
