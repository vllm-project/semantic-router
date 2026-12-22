package protocolcodec

import (
	"context"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// A charge the Router cannot use never fails the reply: the call is priced
// from its tokens instead.
func TestUnusableBilledCostIsIgnored(t *testing.T) {
	body := `{"id":"c","object":"chat.completion","created":1,"model":"m",` +
		`"choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"hi"}}],` +
		`"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,"total_cost":-0.5}}`
	response, _, _, err := OpenAIChatCodec{}.DecodeResponse([]byte(body), llmprotocol.DefaultPolicy())
	if err != nil {
		t.Fatalf("DecodeResponse() error = %v", err)
	}
	if response.Usage.BilledCost != nil || response.Usage.InputTotal.Value == nil || *response.Usage.InputTotal.Value != 10 {
		t.Fatalf("usage = %+v, want the tokens and no billed cost", response.Usage)
	}
	encoded, _, err := OpenAIChatCodec{}.EncodeResponse(response, llmprotocol.Envelope{}, llmprotocol.DefaultPolicy())
	if err != nil || strings.Contains(string(encoded), "total_cost") {
		t.Fatalf("EncodeResponse() = %s, %v", encoded, err)
	}
}

// A stream keeps the last charge it was told: message_start's stands when
// message_delta reports none.
func TestStreamKeepsTheLastBilledCost(t *testing.T) {
	stream := strings.Replace(string(anthropicGatewayStream()), `"usage":{"output_tokens":4,"total_cost":3e-05}`, `"usage":{"output_tokens":4}`, 1)
	decoder := AnthropicMessagesCodec{}.NewDecoder(llmprotocol.StreamContext{Context: context.Background()}, llmprotocol.DefaultPolicy())
	events, _, err := decoder.Push([]byte(stream))
	if err != nil {
		t.Fatal(err)
	}
	final, _, err := decoder.Finalize(nil)
	if err != nil {
		t.Fatal(err)
	}
	var usage *llmprotocol.Usage
	for _, event := range append(events, final...) {
		if event.Type == llmprotocol.EventResponseCompleted {
			usage = event.Usage
		}
	}
	if usage == nil || usage.BilledCost == nil || *usage.BilledCost != 1e-06 {
		t.Fatalf("settled usage = %+v, want message_start's 1e-06", usage)
	}
}
