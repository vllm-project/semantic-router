package testcases

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"

	"github.com/google/uuid"
	"k8s.io/client-go/kubernetes"

	"github.com/vllm-project/semantic-router/e2e/pkg/fixtures"
	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

const reasoningEffortRouteMarker = "__mock_reasoning_effort_route__"

func init() {
	pkgtestcases.Register("protocol-codec-reasoning-effort-policy", pkgtestcases.TestCase{
		Description: "A route's reasoning effort reaches a gateway that reads OpenAI's reasoning_effort as that field and replaces a client's own, except through an entrypoint whose policy keeps the client's, and the response names the effort it was sent with",
		Tags:        []string{"protocol-codec", "reasoning"},
		Fn:          testReasoningEffortPolicy,
	})
}

func testReasoningEffortPolicy(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	session, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer session.Close()
	provider, err := openProtocolCodecProviderSession(ctx, client, opts, "openai.chat.v1")
	if err != nil {
		return err
	}
	defer provider.Close()

	sent := map[string]string{}
	for _, tc := range []struct {
		name, model, clientEffort, want string
	}{
		{"route effort", "vllm-sr/auto", "", "high"},
		{"client effort replaced", "vllm-sr/auto", "low", "high"},
		{"client effort kept", "vllm-sr/auto-own-effort", "low", "low"},
	} {
		sessionID := "reasoning-effort-policy-" + uuid.NewString()
		request := map[string]any{
			"model":    tc.model,
			"messages": []map[string]string{{"role": "user", "content": "Price the deal. " + reasoningEffortRouteMarker}},
		}
		if tc.clientEffort != "" {
			request["reasoning_effort"] = tc.clientEffort
		}
		result, err := sendProtocolMatrixRaw(ctx, session, "/v1/chat/completions", request, false,
			map[string]string{"x-vsr-test-session-id": sessionID})
		if err != nil {
			return fmt.Errorf("%s: %w", tc.name, err)
		}
		if result.StatusCode != http.StatusOK {
			return fmt.Errorf("%s returned HTTP %d: %s", tc.name, result.StatusCode, truncateString(string(result.Body), 500))
		}
		if decision := result.Headers.Get("x-vsr-selected-decision"); decision != "reasoning_effort_route_decision" {
			return fmt.Errorf("%s selected decision %q, want reasoning_effort_route_decision", tc.name, decision)
		}
		if effort := result.Headers.Get("x-vsr-selected-reasoning-effort"); effort != tc.want {
			return fmt.Errorf("%s: x-vsr-selected-reasoning-effort %q, want %q", tc.name, effort, tc.want)
		}
		raw, err := lastProviderSimulatorRequest(ctx, provider, sessionID)
		if err != nil {
			return fmt.Errorf("%s provider observation: %w", tc.name, err)
		}
		var observed struct {
			Body map[string]json.RawMessage `json:"body"`
		}
		if err := json.Unmarshal(raw, &observed); err != nil {
			return fmt.Errorf("%s: decode the provider request: %w", tc.name, err)
		}
		if string(observed.Body["reasoning_effort"]) != `"`+tc.want+`"` {
			return fmt.Errorf("%s: the gateway got reasoning_effort %s, want %q: %s",
				tc.name, observed.Body["reasoning_effort"], tc.want, truncateString(string(raw), 700))
		}
		if kwargs := observed.Body["chat_template_kwargs"]; len(kwargs) > 0 && string(kwargs) != "null" {
			return fmt.Errorf("%s: the gateway got chat_template_kwargs %s, which it does not read", tc.name, kwargs)
		}
		sent[tc.name] = tc.want
	}
	if opts.SetDetails != nil {
		opts.SetDetails(map[string]any{"reasoning_effort": sent})
	}
	return nil
}
