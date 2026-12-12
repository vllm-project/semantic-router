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

func init() {
	pkgtestcases.Register("protocol-codec-optional-sampling-anthropic", pkgtestcases.TestCase{
		Description: "A Chat request with seed and nonzero penalties is answered by an Anthropic Messages model, which receives it without them, and a buffered reply reports each as dropped",
		Tags:        []string{"protocol-codec", "anthropic", "agents"},
		Fn:          testProtocolCodecOptionalSamplingAnthropic,
	})
}

// optionalSamplingFields are the Chat sampling controls Anthropic Messages has
// no field for.
var optionalSamplingFields = []string{"seed", "frequency_penalty", "presence_penalty"}

func testProtocolCodecOptionalSamplingAnthropic(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	session, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer session.Close()
	provider, err := openProtocolCodecProviderSession(ctx, client, opts, "anthropic.messages.v1")
	if err != nil {
		return err
	}
	defer provider.Close()

	for _, streamed := range []bool{false, true} {
		mode := map[bool]string{false: "buffered", true: "streamed"}[streamed]
		sessionID := "anthropic-optional-sampling-" + mode + "-" + uuid.NewString()
		result, requestErr := sendProtocolMatrixRaw(ctx, session, "/v1/chat/completions", map[string]any{
			"model": "vllm-sr/auto", "max_tokens": 32, "seed": 7, "frequency_penalty": 0.5, "presence_penalty": 0.25,
			"messages": []map[string]string{{"role": "user", "content": "Anthropic optional sampling probe"}},
		}, streamed, map[string]string{"x-vsr-test-session-id": sessionID})
		if requestErr != nil {
			return fmt.Errorf("%s optional sampling request: %w", mode, requestErr)
		}
		if result.StatusCode != http.StatusOK {
			return fmt.Errorf("%s optional sampling returned HTTP %d, want the Messages model's answer: %s", mode, result.StatusCode,
				truncateString(string(result.Body), 500))
		}
		upstream, observationErr := lastProviderSimulatorRequest(ctx, provider, sessionID)
		if observationErr != nil {
			return fmt.Errorf("%s optional sampling provider observation: %w", mode, observationErr)
		}
		var observation struct {
			Body map[string]json.RawMessage `json:"body"`
		}
		if decodeErr := json.Unmarshal(upstream, &observation); decodeErr != nil {
			return fmt.Errorf("decode %s optional sampling observation: %w", mode, decodeErr)
		}
		if len(observation.Body["messages"]) == 0 {
			return fmt.Errorf("%s optional sampling request never reached the Messages backend: %s", mode, truncateString(string(upstream), 500))
		}
		for _, field := range optionalSamplingFields {
			if _, leaked := observation.Body[field]; leaked {
				return fmt.Errorf("the Messages backend received %s: %s", field, truncateString(string(upstream), 500))
			}
		}
		if streamed {
			continue
		}
		warnings := result.Headers.Get(warningsHeader)
		for _, field := range optionalSamplingFields {
			if !hasProtocolFieldDiagnostic(warnings, "dropped", field) {
				return fmt.Errorf("%s was left out without a dropped warning: %q", field, warnings)
			}
		}
	}
	return nil
}
