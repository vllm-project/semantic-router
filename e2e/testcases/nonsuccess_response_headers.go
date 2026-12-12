package testcases

import (
	"context"
	"fmt"
	"net/http"
	"net/textproto"
	"strings"
	"time"

	"k8s.io/client-go/kubernetes"

	"github.com/vllm-project/semantic-router/e2e/pkg/fixtures"
	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

func init() {
	pkgtestcases.Register("non-success-response-headers", pkgtestcases.TestCase{
		Priority:    pkgtestcases.P0,
		Description: "A non-success response keeps the response-header contract: an upstream error carries the keystone pair and the recorded routing facts on every protocol, and a request refused before routing carries the error keystones, no routing fact, and no dispatch (issue #3182)",
		Tags:        []string{"kubernetes", "routing", "headers", "errors"},
		Fn:          testNonSuccessResponseHeaders,
	})
}

const (
	// nonSuccessErrorPrompt carries the e2e-plugins keyword gate and the
	// simulator's error marker together. The keyword keeps the decision
	// deterministic (e2e/profiles/ai-gateway/values.yaml, decision
	// plugin_request_mutations_decision, one modelRef, so no fallback), and
	// the marker makes the simulator record the dispatch and then answer 429
	// (tools/test/services/provider-mocker/provider_mocker/workflow_chat.py).
	nonSuccessErrorPrompt = "__PLUGIN_REQUEST_MUTATIONS__ this dispatch fails upstream __mock_provider_error__"

	// nonSuccessErrorMessage is the simulator's rate-limit message. Every
	// client protocol must keep it through error translation, which ties the
	// 429 the client sees to the dispatch the simulator recorded. The
	// per-protocol error envelopes themselves stay pinned by the
	// protocol-codec-*-backend-error-matrix cases.
	nonSuccessErrorMessage = "mock provider rate limit"

	// nonSuccessUnknownModel is the unknown-model probe unknown-model-error-codes
	// already pins to the Router's own 404 with code model_not_found.
	nonSuccessUnknownModel = "e2e-no-such-model"

	// nonSuccessSelectedModel is the backend every 429 must report. The
	// decision's one modelRef is base-model behind the general-expert adapter
	// (e2e/profiles/ai-gateway/values.yaml), and the Router reports a
	// LoRA-backed selection by its lora_name
	// (src/semantic-router/pkg/extproc/req_filter_classification_runtime.go).
	// Pinning the exact alias is the one-backend parity rule of #5289 applied
	// to errors: agreement between the protocols alone would also pass three
	// responses that all carry the same wrong backend.
	nonSuccessSelectedModel = "general-expert"
)

// nonSuccessRoutingFactHeaders are the final routing facts of the public set
// (src/semantic-router/pkg/headers/headers.go). A response answered before
// routing selected anything must carry none of them, absent rather than
// present with an empty value.
var nonSuccessRoutingFactHeaders = []string{
	"x-vsr-selected-recipe",
	"x-vsr-selected-decision",
	"x-vsr-selected-model",
}

// testNonSuccessResponseHeaders pins the response-header contract on the
// non-success paths the baseline profile can reach without a config change,
// the failure diagnostics line of #3182. The codec error matrix pins the typed
// error bodies; routing-error-codes pins the Router's own statuses and codes;
// neither reads the x-vsr headers a failed request answers with.
//
// Two halves, matching how the Router builds them:
//
// An upstream error is a provider response, so buildResponseHeaderMutation
// writes the public set on it, success or error: the keystone pair and the
// routing facts the request recorded (#5886). A regression that dropped the
// facts on a 429, or answered it on another path, would strand clients
// debugging exactly the requests that failed.
//
// A request refused before routing (an unknown model) is the Router's own
// immediate response: the error keystones ride on it and no routing fact
// exists to report, so none may appear. A selected-model header on a request
// that selected nothing would be a forged routing fact.
//
// The upstream matrix runs first and proves on every protocol that the
// session header survives the hop upstream, following the control in #3356,
// so the missing observation asserted for the unknown model is evidence of no
// dispatch rather than of a dropped header.
func testNonSuccessResponseHeaders(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	if opts.Verbose {
		fmt.Println("[Test] Testing the response-header contract on non-success responses")
	}

	session, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer session.Close()

	// The same simulator observation seam the short-circuit and parity cases
	// use (e2e/testcases/plugin_short_circuit_dispatch.go).
	backend, err := fixtures.OpenServiceEndpointSession(
		ctx, client, opts,
		shortCircuitBackendNamespace,
		shortCircuitBackendService,
		shortCircuitBackendPort,
	)
	if err != nil {
		return fmt.Errorf("failed to reach the upstream simulator: %w", err)
	}
	defer backend.Close()

	runID := fmt.Sprintf("%d", time.Now().UnixNano())
	details := map[string]interface{}{}

	for _, protocol := range parityProtocols {
		sessionID := fmt.Sprintf("nonsuccess-upstream-%s-%s", protocol.name, runID)
		result, probeErr := runNonSuccessUpstreamErrorProbe(ctx, session, backend, protocol, sessionID)
		if probeErr != nil {
			return probeErr
		}
		details["upstream_error/"+protocol.name] = result
		if opts.Verbose {
			fmt.Printf("[Test]   upstream error via %s: 429 with the routing facts kept\n", protocol.name)
		}
	}

	result, err := runNonSuccessUnroutedProbe(ctx, session, backend, fmt.Sprintf("nonsuccess-unrouted-%s", runID))
	if err != nil {
		return err
	}
	details["pre_routing/unknown_model"] = result
	if opts.Verbose {
		fmt.Println("[Test]   unknown model: the Router's own 404 with the error keystones, no routing fact, no dispatch")
		fmt.Println("[Test] Non-success response-header contract verified")
	}

	if opts.SetDetails != nil {
		opts.SetDetails(details)
	}
	return nil
}

// runNonSuccessUpstreamErrorProbe drives the error marker through one
// protocol and reads the headers of the passed-through 429.
func runNonSuccessUpstreamErrorProbe(
	ctx context.Context,
	session *fixtures.ServiceSession,
	backend *fixtures.ServiceSession,
	protocol parityProtocol,
	sessionID string,
) (map[string]interface{}, error) {
	label := "upstream error via " + protocol.name
	response, err := sendProtocolMatrixRaw(
		ctx,
		session,
		protocol.path,
		parityRequestBody(protocol, parityPluginEntrypoint, nonSuccessErrorPrompt, false),
		false,
		map[string]string{shortCircuitSessionHeader: sessionID},
	)
	if err != nil {
		return nil, fmt.Errorf("%s: request failed: %w", label, err)
	}
	if response.StatusCode != http.StatusTooManyRequests {
		return nil, fmt.Errorf("%s: status = %d, want the provider's 429 passed through: %s",
			label, response.StatusCode, truncateString(string(response.Body), 500))
	}
	if !strings.Contains(string(response.Body), nonSuccessErrorMessage) {
		return nil, fmt.Errorf("%s: the answer lost the provider's message %q, so this 429 cannot be tied to the recorded dispatch: %s",
			label, nonSuccessErrorMessage, truncateString(string(response.Body), 500))
	}

	// The keystone pair and the pinned routing facts. The response was
	// produced by the upstream, so the path must say so, and the keyword-gated
	// recipe, decision, and backend must still be reported on the failure.
	expected := []struct{ name, want string }{
		{"x-vsr-schema-version", routerSchemaVersion},
		{responsePathHeader, "upstream"},
		{"x-vsr-selected-recipe", parityPluginRecipe},
		{"x-vsr-selected-decision", parityPluginDecision},
		{"x-vsr-selected-model", nonSuccessSelectedModel},
	}
	for _, header := range expected {
		if got := response.Headers.Get(header.name); got != header.want {
			return nil, fmt.Errorf("%s: expected %s=%s, got %q\n%s",
				label, header.name, header.want, got, formatResponseHeaders(response.Headers))
		}
	}

	observed, observation, err := lookupParityDispatch(ctx, backend, sessionID)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", label, err)
	}
	if !observed {
		return nil, fmt.Errorf(
			"%s: the simulator never saw session %q, so the 429 did not come from the recorded dispatch and x-vsr-response-path=upstream cannot be trusted",
			label, sessionID)
	}
	if observation.Path != parityUpstreamPath {
		return nil, fmt.Errorf("%s: the failed dispatch reached %q, expected %s",
			label, observation.Path, parityUpstreamPath)
	}

	return map[string]interface{}{
		"status":             response.StatusCode,
		"response_path":      response.Headers.Get(responsePathHeader),
		"recipe":             response.Headers.Get("x-vsr-selected-recipe"),
		"decision":           response.Headers.Get("x-vsr-selected-decision"),
		"selected_model":     response.Headers.Get("x-vsr-selected-model"),
		"dispatched":         true,
		"session_identifier": sessionID,
	}, nil
}

// runNonSuccessUnroutedProbe sends the pinned unknown model and reads the
// headers of the Router's own 404.
func runNonSuccessUnroutedProbe(
	ctx context.Context,
	session *fixtures.ServiceSession,
	backend *fixtures.ServiceSession,
	sessionID string,
) (map[string]interface{}, error) {
	label := "unknown model via chat"
	response, err := sendProtocolMatrixRaw(
		ctx,
		session,
		"/v1/chat/completions",
		map[string]any{
			"model":    nonSuccessUnknownModel,
			"messages": []map[string]string{{"role": "user", "content": "Say hello."}},
		},
		false,
		map[string]string{shortCircuitSessionHeader: sessionID},
	)
	if err != nil {
		return nil, fmt.Errorf("%s: request failed: %w", label, err)
	}
	if response.StatusCode != http.StatusNotFound {
		return nil, fmt.Errorf("%s: status = %d, want the Router's own 404: %s",
			label, response.StatusCode, truncateString(string(response.Body), 500))
	}

	expected := []struct{ name, want string }{
		{"x-vsr-schema-version", routerSchemaVersion},
		{responsePathHeader, "error"},
	}
	for _, header := range expected {
		if got := response.Headers.Get(header.name); got != header.want {
			return nil, fmt.Errorf("%s: expected %s=%s, got %q\n%s",
				label, header.name, header.want, got, formatResponseHeaders(response.Headers))
		}
	}
	// Absence is asserted on the canonical key itself: Header.Get answers ""
	// for a present-but-empty header too, and an empty routing fact on a
	// request that selected nothing is still a forged routing fact.
	for _, name := range nonSuccessRoutingFactHeaders {
		if values, present := response.Headers[textproto.CanonicalMIMEHeaderKey(name)]; present {
			return nil, fmt.Errorf("%s: %s present with %q on a request that selected nothing; a pre-routing refusal must carry no routing fact\n%s",
				label, name, values, formatResponseHeaders(response.Headers))
		}
	}

	observed, observation, err := lookupParityDispatch(ctx, backend, sessionID)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", label, err)
	}
	if observed {
		upstreamModel, _ := observation.Body["model"].(string)
		return nil, fmt.Errorf(
			"%s: the Router answered its own 404 but the simulator still received the request (upstream model %q); a request refused before routing must never dispatch",
			label, upstreamModel)
	}

	return map[string]interface{}{
		"status":             response.StatusCode,
		"response_path":      response.Headers.Get(responsePathHeader),
		"dispatched":         false,
		"session_identifier": sessionID,
	}, nil
}
