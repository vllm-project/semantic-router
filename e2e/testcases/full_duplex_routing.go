package testcases

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"k8s.io/client-go/kubernetes"

	"github.com/vllm-project/semantic-router/e2e/pkg/fixtures"
	"github.com/vllm-project/semantic-router/e2e/pkg/helpers"
	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

// The streaming profile's full-duplex gateway sends a request to the full-duplex-selected
// backend only when it carries the x-vsr-route-model header that the Router sets
// once the body is routed, and every other request to full-duplex-default. The
// Router gives full-duplex-provider a provider chat path and credential that
// differ from the client's. Both backends are provider-mocker instances that
// report, per session, the path and a digest of the Authorization header they
// received (tools/test/services/provider-mocker).
const (
	fullDuplexModel        = "full-duplex-provider"
	fullDuplexProviderPath = "/provider/v1/chat/completions"
	fullDuplexProviderAuth = "Bearer e2e-provider-credential"
	fullDuplexClientPath   = "/v1/chat/completions"
	fullDuplexClientAuth   = "Bearer e2e-client-credential"
	fullDuplexSession      = "x-vsr-test-session-id"
	fullDuplexSelected     = "full-duplex-selected"
	fullDuplexDefault      = "full-duplex-default"
)

type fullDuplexGateway struct {
	service           pkgtestcases.ServiceConfig
	backendsNamespace string
}

func init() {
	pkgtestcases.Register("envoy-full-duplex-routing", pkgtestcases.TestCase{
		Description: "Verify raw Envoy FULL_DUPLEX_STREAMED requests reach the backend x-vsr-route-model names with the provider path and credential, their FULL_DUPLEX_STREAMED JSON and SSE responses reach the client whole with the first SSE event before the backend finishes, and an end-of-stream rejection reaches no backend",
		Tags:        []string{"streaming", "gateway", "routing"},
		Fn: fullDuplexRoutingTest(fullDuplexGateway{
			service: pkgtestcases.ServiceConfig{
				LabelSelector: "gateway.envoyproxy.io/owning-gateway-namespace=default,gateway.envoyproxy.io/owning-gateway-name=semantic-router-full-duplex",
				Namespace:     "envoy-gateway-system",
				ServicePort:   "80",
			},
			backendsNamespace: "default",
		}),
	})
}

type fullDuplexRequest struct {
	name    string
	chunks  []string // one chunk is sent with Content-Length, more are chunked
	delay   time.Duration
	trailer bool
	reject  bool // the Router rejects the body at end of stream
	// stream asks for an SSE answer, which the backend holds after its first
	// event until the test has read that event
	stream bool
}

func fullDuplexRequests() []fullDuplexRequest {
	// "urgent" routes to a keyword decision without a response cache in the
	// profile, so every routed request reaches a backend. Digits would trip
	// the streaming profile's PII block.
	body := func(model, n string) []string {
		return []string{
			fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":`, model),
			fmt.Sprintf(`"This is urgent, please answer request %s."}],`, n),
			`"max_tokens":16}`,
		}
	}
	return []fullDuplexRequest{
		{name: "one-write body", chunks: []string{strings.Join(body(fullDuplexModel, "one"), "")}},
		{name: "delayed body", chunks: body(fullDuplexModel, "two"), delay: 500 * time.Millisecond},
		// The backend does not report trailers, so this checks only that a
		// request with trailers is routed.
		{name: "request with trailers", chunks: body(fullDuplexModel, "three"), trailer: true},
		// A model that no provider serves is rejected only once the body is
		// complete, so the Router's immediate response replaces the held reply.
		// This case also passes without the held reply; the three above do not.
		{name: "end-of-stream rejection", chunks: body("full-duplex-unknown", "four"), reject: true},
		// The answer returns in FULL_DUPLEX_STREAMED response bodies, which
		// Envoy rejects unless each body reply is a streamed_response. Its first
		// event must reach the client while the backend still holds the rest.
		{name: "streamed answer", chunks: append(body(fullDuplexModel, "five __mock_held_stream__")[:2], `"stream":true,"max_tokens":16}`), stream: true},
	}
}

func fullDuplexRoutingTest(gateway fullDuplexGateway) func(context.Context, *kubernetes.Clientset, pkgtestcases.TestCaseOptions) error {
	return func(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
		// The gateway controller creates this Service after setup applies the Gateway.
		if _, err := helpers.WaitForServiceByLabelWithReadyPods(
			ctx, client, gateway.service.Namespace, gateway.service.LabelSelector,
			2*time.Minute, 2*time.Second, opts.Verbose, nil,
		); err != nil {
			return err
		}
		opts.ServiceConfig = gateway.service
		session, err := fixtures.OpenServiceSession(ctx, client, opts)
		if err != nil {
			return err
		}
		defer session.Close()
		backends := map[string]*fixtures.ServiceSession{}
		for _, name := range []string{fullDuplexSelected, fullDuplexDefault} {
			backend, err := fixtures.OpenServiceEndpointSession(ctx, client, opts, gateway.backendsNamespace, name, "8000")
			if err != nil {
				return err
			}
			defer backend.Close()
			backends[name] = backend
		}

		httpClient := session.HTTPClient(60 * time.Second)
		runID := time.Now().UnixNano()
		requests := fullDuplexRequests()
		// Every request runs, so a failure reports each request's outcome.
		var failures []error
		for i, request := range requests {
			sessionID := fmt.Sprintf("full-duplex-%d-%d", runID, i)
			if err := checkFullDuplexRequest(ctx, httpClient, session.URL(fullDuplexClientPath), backends, request, sessionID); err != nil {
				failures = append(failures, fmt.Errorf("%s: %w", request.name, err))
			}
		}
		if opts.SetDetails != nil {
			opts.SetDetails(map[string]interface{}{"requests": len(requests), "failed": len(failures)})
		}
		return errors.Join(failures...)
	}
}

func checkFullDuplexRequest(
	ctx context.Context,
	httpClient *http.Client,
	url string,
	backends map[string]*fixtures.ServiceSession,
	request fullDuplexRequest,
	sessionID string,
) error {
	status, contentType, responseBody, err := sendFullDuplexRequest(ctx, httpClient, url, backends[fullDuplexSelected], request, sessionID)
	if err != nil {
		return err
	}
	selected, err := fullDuplexObservation(ctx, backends[fullDuplexSelected], sessionID)
	if err != nil {
		return err
	}
	unrouted, err := fullDuplexObservation(ctx, backends[fullDuplexDefault], sessionID)
	if err != nil {
		return err
	}

	if request.reject {
		// The mocker would accept this body, so a 404 carrying the Router's
		// error envelope is the Router's immediate response.
		if status != http.StatusNotFound || !strings.Contains(responseBody, `"code":"model_not_found"`) {
			return fmt.Errorf("expected the Router's HTTP 404 with code model_not_found, got %d: %s", status, responseBody)
		}
		if selected != nil || unrouted != nil {
			return fmt.Errorf("a rejected request reached a backend (%s %v, %s %v)",
				fullDuplexSelected, selected, fullDuplexDefault, unrouted)
		}
		return nil
	}
	if status != http.StatusOK {
		return fmt.Errorf("expected HTTP 200, got %d: %s", status, responseBody)
	}
	if err := checkFullDuplexAnswer(request, contentType, responseBody); err != nil {
		return err
	}
	if selected == nil {
		return fmt.Errorf("%s never received the request (%s received %v)", fullDuplexSelected, fullDuplexDefault, unrouted)
	}
	if selected.Path != fullDuplexProviderPath || selected.AuthorizationSHA256 != fullDuplexDigest(fullDuplexProviderAuth) {
		return fmt.Errorf("%s received %v, want path %q with the provider credential",
			fullDuplexSelected, selected, fullDuplexProviderPath)
	}
	if unrouted != nil {
		return fmt.Errorf("%s also received the request: %v", fullDuplexDefault, unrouted)
	}
	return nil
}

func sendFullDuplexRequest(
	ctx context.Context,
	httpClient *http.Client,
	url string,
	backend *fixtures.ServiceSession,
	request fullDuplexRequest,
	sessionID string,
) (int, string, string, error) {
	var body io.Reader = strings.NewReader(request.chunks[0])
	if len(request.chunks) > 1 {
		reader, writer := io.Pipe()
		go func() {
			for i, chunk := range request.chunks {
				if i > 0 {
					time.Sleep(request.delay)
				}
				if _, err := io.WriteString(writer, chunk); err != nil {
					return
				}
			}
			writer.Close()
		}()
		body = reader
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, body)
	if err != nil {
		return 0, "", "", err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", fullDuplexClientAuth)
	req.Header.Set(fullDuplexSession, sessionID)
	if request.trailer {
		req.Trailer = http.Header{"X-E2e-Trailer": {"end"}}
	}

	resp, err := httpClient.Do(req)
	if err != nil {
		return 0, "", "", err
	}
	defer resp.Body.Close()
	reader := bufio.NewReader(resp.Body)
	var first string
	if request.stream && resp.StatusCode == http.StatusOK {
		if first, err = readWhileHeld(ctx, backend, reader, sessionID); err != nil {
			return resp.StatusCode, "", "", err
		}
	}
	rest, err := io.ReadAll(reader)
	return resp.StatusCode, resp.Header.Get("Content-Type"), first + string(rest), err
}

// readWhileHeld reads the answer's first event while the backend holds the
// rest of the stream, then releases the backend. A gateway that buffers the
// answer delivers nothing until the release.
func readWhileHeld(ctx context.Context, backend *fixtures.ServiceSession, reader *bufio.Reader, sessionID string) (string, error) {
	first, err := readFirstEvent(reader, 15*time.Second)
	if err != nil {
		return "", fmt.Errorf("no event reached the client while the backend held the stream, so the answer was buffered: %w", err)
	}
	state, err := heldStreamState(ctx, backend, sessionID, "")
	if err != nil {
		return "", fmt.Errorf("read the backend stream state after the first event: %w", err)
	}
	if state != "holding" {
		return "", fmt.Errorf("the backend stream is %q after the first event, want holding", state)
	}
	if _, err = heldStreamState(ctx, backend, sessionID, "/release"); err != nil {
		return "", err
	}
	return first, nil
}

// checkFullDuplexAnswer checks that the answer reached the client whole: one
// JSON object, or an SSE stream with its events and one terminal [DONE].
func checkFullDuplexAnswer(request fullDuplexRequest, contentType, body string) error {
	if !request.stream {
		if !json.Valid([]byte(body)) {
			return fmt.Errorf("expected one JSON answer, got: %s", body)
		}
		return nil
	}
	if !strings.HasPrefix(contentType, "text/event-stream") {
		return fmt.Errorf("expected text/event-stream, got %q: %s", contentType, body)
	}
	events := 0
	for _, line := range strings.Split(body, "\n") {
		if strings.HasPrefix(line, "data: ") && line != "data: [DONE]" {
			events++
		}
	}
	if events < 2 || strings.Count(body, "data: [DONE]") != 1 || !strings.HasSuffix(body, "data: [DONE]\n\n") {
		return fmt.Errorf("expected at least two events and one terminal [DONE], got: %s", body)
	}
	return nil
}

type fullDuplexObserved struct {
	Path                string `json:"path"`
	AuthorizationSHA256 string `json:"authorization_sha256"`
}

func (o *fullDuplexObserved) String() string {
	credential := "another credential"
	switch o.AuthorizationSHA256 {
	case fullDuplexDigest(fullDuplexProviderAuth):
		credential = "the provider credential"
	case fullDuplexDigest(fullDuplexClientAuth):
		credential = "the client credential"
	}
	return fmt.Sprintf("path %q with %s", o.Path, credential)
}

// fullDuplexObservation returns what the backend received for the session, or
// nil when it received nothing.
func fullDuplexObservation(ctx context.Context, backend *fixtures.ServiceSession, sessionID string) (*fullDuplexObserved, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, backend.URL("/debug/last-request"), nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set(fullDuplexSession, sessionID)
	resp, err := backend.HTTPClient(30 * time.Second).Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusNotFound {
		return nil, nil
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("backend observation returned HTTP %d", resp.StatusCode)
	}
	var observed fullDuplexObserved
	if err := json.NewDecoder(resp.Body).Decode(&observed); err != nil {
		return nil, err
	}
	return &observed, nil
}

func fullDuplexDigest(value string) string {
	sum := sha256.Sum256([]byte(value))
	return hex.EncodeToString(sum[:])
}
