package protocolcodec

import (
	"encoding/json"
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestOpenAIChatReasoningControlsRoundTripThroughNeutralIR(t *testing.T) {
	codec := OpenAIChatCodec{}
	policy := llmprotocol.DefaultPolicy()
	request, envelope, _, err := codec.DecodeRequest([]byte(`{
		"model":"reasoning-model",
		"messages":[{"role":"user","content":"solve this"}],
		"reasoning_effort":"high",
		"reasoning_budget_tokens":512
	}`), policy)
	if err != nil {
		t.Fatalf("decode reasoning request: %v", err)
	}
	if request.ReasoningEffort != "high" || request.ReasoningBudgetTokens == nil || *request.ReasoningBudgetTokens != 512 {
		t.Fatalf("neutral reasoning controls = effort %q budget %v", request.ReasoningEffort, request.ReasoningBudgetTokens)
	}

	request.Generation++
	body, _, err := codec.EncodeRequest(request, envelope, policy)
	if err != nil {
		t.Fatalf("encode reasoning request: %v", err)
	}
	var wire map[string]interface{}
	if err := json.Unmarshal(body, &wire); err != nil {
		t.Fatalf("decode encoded wire: %v", err)
	}
	if wire["reasoning_effort"] != "high" || wire["reasoning_budget_tokens"] != float64(512) {
		t.Fatalf("encoded reasoning controls = %#v", wire)
	}
}

// A Chat client's reasoning display, alone or beside a budget, reaches a
// Messages backend as thinking that shows the model's reasoning.
func TestOpenAIChatReasoningDisplayReachesMessagesThinking(t *testing.T) {
	policy := llmprotocol.DefaultPolicy()
	for extra, want := range map[string]string{
		`"reasoning_display":"summarized"`:                                `{"display":"summarized","type":"adaptive"}`,
		`"reasoning_display":"summarized","reasoning_budget_tokens":2048`: `{"budget_tokens":2048,"display":"summarized","type":"enabled"}`,
	} {
		request, _, _, err := (OpenAIChatCodec{}).DecodeRequest([]byte(`{"model":"m","messages":[{"role":"user","content":"solve this"}],`+extra+`}`), policy)
		if err != nil {
			t.Fatalf("decode %s: %v", extra, err)
		}
		if request.ReasoningDisplay != "summarized" {
			t.Fatalf("decode %s: display = %q", extra, request.ReasoningDisplay)
		}
		request.Generation++
		body, _, err := (AnthropicMessagesCodec{}).EncodeRequest(request, llmprotocol.Envelope{}, policy)
		if err != nil {
			t.Fatalf("encode %s for Messages: %v", extra, err)
		}
		var wire, expected struct {
			Thinking map[string]any `json:"thinking"`
		}
		if err := json.Unmarshal(body, &wire); err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal([]byte(`{"thinking":`+want+`}`), &expected); err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(wire.Thinking, expected.Thinking) {
			t.Fatalf("%s: Messages thinking = %v, want %s", extra, wire.Thinking, want)
		}
	}
}

func TestOpenAIChatRejectsProviderNativeThinkingBudget(t *testing.T) {
	body := []byte(`{"model":"reasoning-model","messages":[{"role":"user","content":"solve this"}],"thinking_token_budget":512}`)
	_, _, _, err := (OpenAIChatCodec{}).DecodeRequest(body, llmprotocol.DefaultPolicy())
	var protocolErr *llmprotocol.ProtocolError
	if !errors.As(err, &protocolErr) || protocolErr.Category != llmprotocol.ErrorInvalidRequest ||
		!strings.Contains(err.Error(), "thinking_token_budget") {
		t.Fatalf("decode provider-native thinking budget error = %v, want an unknown-field rejection", err)
	}
}

func TestOpenAIChatEncodesRouterSelectedReasoningEffort(t *testing.T) {
	request := llmprotocol.Request{
		Generation:      2,
		Model:           "reasoning-model",
		ReasoningEffort: "medium",
		Messages: []llmprotocol.Message{{
			Role: llmprotocol.RoleUser,
			Content: []llmprotocol.Content{{
				Kind: llmprotocol.ContentText,
				Text: "solve this",
			}},
		}},
	}
	body, _, err := (OpenAIChatCodec{}).EncodeRequest(request, llmprotocol.Envelope{}, llmprotocol.DefaultPolicy())
	if err != nil {
		t.Fatalf("encode neutral reasoning request: %v", err)
	}
	var wire struct {
		ReasoningEffort string `json:"reasoning_effort"`
	}
	if err := json.Unmarshal(body, &wire); err != nil {
		t.Fatalf("decode encoded wire: %v", err)
	}
	if wire.ReasoningEffort != "medium" {
		t.Fatalf("reasoning_effort = %q", wire.ReasoningEffort)
	}
}

func TestOpenAIChatDecodesSupportedReasoningAliases(t *testing.T) {
	for _, field := range []string{"reasoning_content", "reasoning"} {
		t.Run(field, func(t *testing.T) {
			body := []byte(`{"id":"response-1","model":"model-a","choices":[{"index":0,"message":{"role":"assistant","content":"answer","` + field + `":"analysis"},"finish_reason":"stop"}]}`)
			response, _, _, err := (OpenAIChatCodec{}).DecodeResponse(body, llmprotocol.DefaultPolicy())
			if err != nil {
				t.Fatalf("decode response: %v", err)
			}
			var reasoning string
			for _, content := range response.Output[0].Content {
				if content.Kind == llmprotocol.ContentReasoning {
					reasoning += content.Text
				}
			}
			if reasoning != "analysis" {
				t.Fatalf("reasoning = %q", reasoning)
			}
		})
	}
}

func TestOpenAIChatStrictDecoderAcceptsClosedLogprobEvidence(t *testing.T) {
	body := []byte(`{
		"id":"response-1",
		"model":"model-a",
		"choices":[{
			"index":0,
			"message":{"role":"assistant","content":"answer"},
			"finish_reason":"stop",
			"logprobs":{"content":[{
				"token":"answer",
				"bytes":[97],
				"logprob":-0.1,
				"top_logprobs":[{"token":"answer","bytes":[97],"logprob":-0.1}]
			}]}
		}]
	}`)
	response, _, _, err := (OpenAIChatCodec{}).DecodeResponse(body, llmprotocol.DefaultPolicy())
	if err != nil {
		t.Fatalf("decode response with logprob evidence: %v", err)
	}
	if len(response.Evidence.TokenLogprobs) != 1 ||
		len(response.Evidence.TokenLogprobs[0].Alternatives) != 1 {
		t.Fatalf("neutral logprob evidence = %+v", response.Evidence.TokenLogprobs)
	}
}
