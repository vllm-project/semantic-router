package testcases

import (
	"context"
	"fmt"
	"strings"

	"k8s.io/client-go/kubernetes"

	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

func init() {
	pkgtestcases.Register("protocol-codec-chat-backend-billed-cost", pkgtestcases.TestCase{
		Description: "A Chat Completions backend's per-call charge (usage.total_cost) reaches Chat, Responses, and Messages clients in their own usage and is the billed cost of a buffered reply",
		Tags:        []string{"protocol-codec", "response-api", "streaming", "cost"},
		Fn:          testChatBackendBilledCost,
	})
}

// The provider simulator adds usage.total_cost to a Chat reply whose request
// carries the gateway marker, as a gateway that bills per call does.
func testChatBackendBilledCost(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	return runResponseDecorationMatrix(ctx, client, opts, chatBackendModel, "openai.chat.v1",
		"__mock_gateway_fields__", protocolCodecChatReply, assertChatBackendBilledCost)
}

func assertChatBackendBilledCost(client protocolCodecE2EClient, streamed bool, result protocolMatrixHTTPResult) error {
	// A Chat stream carries usage only when the client asks for it. A Chat
	// client receives the backend's bytes, the simulator's 3e-05; every other
	// client the Router's encoding of it.
	chatStream := streamed && client.path == "/v1/chat/completions"
	body := string(result.Body)
	carried := strings.Contains(body, `"total_cost":`+gatewayBilledCost) || strings.Contains(body, `"total_cost":3e-05`)
	if !chatStream && !carried {
		return fmt.Errorf("%s reply lost the backend's charge: %s", client.name, truncateString(body, 600))
	}
	if streamed {
		return nil
	}
	if hasProtocolFieldDiagnostic(result.Headers.Get(warningsHeader), "dropped", "usage.total_cost") {
		return fmt.Errorf("the backend's charge was reported dropped: %q", result.Headers.Get(warningsHeader))
	}
	return assertGatewayBilledCost(result)
}
