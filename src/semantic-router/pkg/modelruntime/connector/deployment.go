package connector

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"net/http"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/principal"
)

// ForDeployment connects to an attached or remote deployment through its
// connection block: its endpoint (whose query every call carries), auth (the
// key read for every call, so a rotated file or variable applies), headers,
// forward_request_headers, timeout_ms, max_retries, tls and limits. defaults
// fill what the deployment leaves unset.
func ForDeployment(deployment config.ModelDeployment, defaults Options) (*Client, error) {
	base, query, err := config.SplitEndpoint(deployment.Endpoint)
	if err != nil {
		return nil, err
	}
	options := defaults
	options.AttemptTimeout = deployment.TimeoutOr(defaults.AttemptTimeout)
	options.MaxRetries = deployment.RetryCount(defaults.MaxRetries)
	options.MaxRequestBytes = deployment.RequestLimitOr(defaults.MaxRequestBytes)
	options.MaxResponseBytes = deployment.ResponseLimitOr(defaults.MaxResponseBytes)
	options.Query = query
	options.HedgeAfter = time.Duration(deployment.HedgeAfterMs) * time.Millisecond
	options.MaxInFlight = deployment.MaxInFlight
	options.MaxInFlightPerKey = deployment.MaxInFlightPerKey
	options.CallKey = DeploymentCallKey(deployment.Auth)
	if deployment.Breaker != nil {
		options.Breaker = BreakerOptions{Failures: deployment.Breaker.Failures, Open: time.Duration(deployment.Breaker.OpenMs) * time.Millisecond}
	}
	if deployment.TLS != nil {
		if options.TLSConfig, err = deployment.TLS.ClientConfig(); err != nil {
			return nil, err
		}
	}
	return New(base, DeploymentAuthorizer(deployment.Auth, deployment.Headers, deployment.ForwardRequestHeaders), options)
}

// DeploymentCallKey names the credential a deployment's call is made with,
// for max_in_flight_per_key: a hash of the request's own credential for a
// delegated deployment, so the key itself is never held, and one name for a
// deployment's own key.
func DeploymentCallKey(auth *config.DeploymentAuth) func(context.Context) string {
	return func(ctx context.Context) string {
		if auth == nil || !auth.Delegated() {
			return "deployment"
		}
		credential, err := principal.Delegated(ctx)
		if err != nil || credential == "" {
			return ""
		}
		sum := sha256.Sum256([]byte(credential))
		return hex.EncodeToString(sum[:16])
	}
}

// DeploymentAuthorizer sets a deployment's headers, then the client's value
// of each header in forward for a call made for a client request that
// carried it, then its credential, in auth.header (default Authorization)
// after auth.prefix (default Bearer). A delegated deployment's credential is
// the one the call's request carries (package principal); a call without one
// is refused before it is sent.
func DeploymentAuthorizer(auth *config.DeploymentAuth, headers map[string]string, forward []string) func(context.Context, *http.Request) error {
	return func(ctx context.Context, request *http.Request) error {
		for name, value := range headers {
			request.Header.Set(name, value)
		}
		for _, name := range forward {
			if value, ok := principal.RequestHeader(ctx, name); ok {
				request.Header.Set(name, value)
			}
		}
		if auth == nil {
			return nil
		}
		if auth.Delegated() {
			credential, err := principal.Delegated(ctx)
			if err != nil {
				return err
			}
			request.Header.Set(auth.HeaderName(), auth.HeaderValue(credential))
			return nil
		}
		key, err := auth.Key()
		if err != nil {
			return fmt.Errorf("credential: %w", err)
		}
		request.Header.Set(auth.HeaderName(), auth.HeaderValue(key))
		return nil
	}
}
