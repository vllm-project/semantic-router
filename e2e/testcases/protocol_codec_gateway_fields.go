package testcases

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"k8s.io/client-go/kubernetes"

	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

func init() {
	pkgtestcases.Register("protocol-codec-anthropic-gateway-fields", pkgtestcases.TestCase{
		Description: "Gateway fields need no setting: the gateway's charge (usage.total_cost) reaches every client and is the reply's billed cost, and a field no contract declares is dropped, buffered and streamed, for Messages, Chat, and Responses clients",
		Tags:        []string{"protocol-codec", "anthropic", "response-api", "streaming"},
		Fn:          testAnthropicGatewayFields,
	})
}

// The provider simulator adds usage.total_cost, the gateway's charge for the
// call, and a top-level gateway_trace_id, the shape an enterprise gateway in
// front of Claude sends.
func testAnthropicGatewayFields(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	return runResponseDecorationMatrix(ctx, client, opts, "vllm-sr/auto", "anthropic.messages.v1",
		"__mock_gateway_fields__ __mock_protocol_matrix__", protocolCodecAnthropicReply,
		assertAnthropicGatewayFields)
}

// gatewayBilledCost is the simulator's usage.total_cost, 3e-05, as the
// Router writes it.
const gatewayBilledCost = "0.00003"

func assertAnthropicGatewayFields(client protocolCodecE2EClient, streamed bool, result protocolMatrixHTTPResult) error {
	body := string(result.Body)
	if client.path == "/v1/messages" {
		// A same-format client receives the gateway's fields unchanged.
		for _, field := range []string{`"total_cost":`, `"gateway_trace_id":`} {
			if !strings.Contains(body, field) {
				return fmt.Errorf("native Messages reply lost %s: %s", field, truncateString(body, 600))
			}
		}
		if streamed {
			return nil
		}
		return assertGatewayBilledCost(result)
	}
	if strings.Contains(body, `"gateway_trace_id"`) {
		return fmt.Errorf("%s reply leaked the gateway's trace id: %s", client.name, truncateString(body, 600))
	}
	// Another format's client receives the charge in its own usage; a Chat
	// stream carries usage only when the client asks for it.
	chatStream := streamed && client.path == "/v1/chat/completions"
	if !chatStream && !strings.Contains(body, `"total_cost":`+gatewayBilledCost) {
		return fmt.Errorf("%s reply lost the gateway's charge: %s", client.name, truncateString(body, 600))
	}
	if streamed {
		return nil
	}
	warnings := result.Headers.Get(warningsHeader)
	if !hasProtocolFieldDiagnostic(warnings, "dropped", "gateway_trace_id") {
		return fmt.Errorf("gateway field gateway_trace_id omitted without a warning: %q", warnings)
	}
	if hasProtocolFieldDiagnostic(warnings, "dropped", "usage.total_cost") {
		return fmt.Errorf("the gateway's charge was reported dropped: %q", warnings)
	}
	if err := assertGatewayBilledCost(result); err != nil {
		return err
	}
	if client.path == "/v1/chat/completions" {
		var reply struct {
			Usage struct {
				PromptTokens     int `json:"prompt_tokens"`
				CompletionTokens int `json:"completion_tokens"`
			} `json:"usage"`
		}
		if err := json.Unmarshal(result.Body, &reply); err != nil {
			return err
		}
		if reply.Usage.PromptTokens != 6 || reply.Usage.CompletionTokens != 3 {
			return fmt.Errorf("chat usage = %d/%d, want the provider's 6/3", reply.Usage.PromptTokens, reply.Usage.CompletionTokens)
		}
	}
	return nil
}

// assertGatewayBilledCost requires a buffered reply's cost to be the
// gateway's charge, not its tokens at the model's pricing.
func assertGatewayBilledCost(result protocolMatrixHTTPResult) error {
	cost, source := result.Headers.Get("x-vsr-cost"), result.Headers.Get("x-vsr-cost-source")
	if cost != gatewayBilledCost || source != "billed" {
		return fmt.Errorf("x-vsr-cost = %q (source %q), want the gateway's %s billed", cost, source, gatewayBilledCost)
	}
	return nil
}
