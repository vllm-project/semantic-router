package extproc

import (
	"encoding/json"
	"testing"

	"github.com/tidwall/gjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// A Looper hop and a context recovery follow-up are rebuilt from the SDK
// params, which have no reasoning budget field. The budget must survive so the
// hop's own dispatch projects or refuses it like the client's request.
func TestParseOpenAIRequestKeepsTheReasoningBudget(t *testing.T) {
	engine := protocolcodec.NewBuiltinEngine()
	request, _, _, err := engine.DecodeRequest(llmprotocol.AnthropicMessagesV1, []byte(
		`{"model":"m","max_tokens":2048,"thinking":{"type":"enabled","budget_tokens":1024},"messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	encoded, err := engine.EncodeRequest(llmprotocol.OpenAIChatV1, request, llmprotocol.Envelope{})
	if err != nil {
		t.Fatal(err)
	}
	parsed, err := parseOpenAIRequest(encoded.Body)
	if err != nil {
		t.Fatal(err)
	}
	hop := *parsed
	hop.Model = "worker"
	body, err := json.Marshal(hop)
	if err != nil {
		t.Fatal(err)
	}
	if got := gjson.GetBytes(body, "reasoning_budget_tokens").Int(); got != 1024 {
		t.Fatalf("hop body lost the reasoning budget: %s", body)
	}
}

func TestParseOpenAIRequestAddsNoBudgetWhenNoneWasSent(t *testing.T) {
	parsed, err := parseOpenAIRequest([]byte(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	body, err := json.Marshal(parsed)
	if err != nil {
		t.Fatal(err)
	}
	if gjson.GetBytes(body, "reasoning_budget_tokens").Exists() {
		t.Fatalf("a budget appeared on a request without one: %s", body)
	}
}
