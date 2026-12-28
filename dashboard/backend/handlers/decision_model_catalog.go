package handlers

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"net"
	"net/http"
	"net/url"
	"os"
	"sort"
	"strings"
	"sync"
	"time"

	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/principal"
)

// Credential modes of a deployment an external decision API serves, as the
// Playground needs to know them.
const (
	decisionAuthDelegated = "delegated"
	decisionAuthKey       = "key"
	decisionAuthNone      = "none"
)

// defaultExternalQuestionTypes are the question types an external decision
// API that declares none is tried with.
var defaultExternalQuestionTypes = []string{"choice", "noul", "score"}

// catalogSystemOne holds the System One deployments the active config's model
// catalog declares: an external decision API the Router calls, which the
// Router's runtime diagnostics do not list. The Dashboard calls them itself,
// so a test reaches the API only where this host can.
type catalogSystemOne struct {
	mu          sync.Mutex
	loaded      bool
	hash        [sha256.Size]byte
	deployments []decisionModelDeployment
	catalog     map[string]routerconfig.ModelDeployment
	models      map[string]string
	remote      *modelservice.RemoteSystemOne
	// unknown names the fields of a newer Router's config this build does
	// not know, which the catalog was read without.
	unknown []string
	err     error
}

// DecisionForward sends the Dashboard's tests of external decision APIs
// through a local forward, for a host that reaches only the loopback: each
// deployment's endpoint keeps its path and query and takes URL's scheme and
// host, and each test carries the forward's token in TokenHeader, read at the
// test from TokenFile, or else from the environment variable TokenEnv names.
// The caller's credential still goes in the deployment's own auth header.
type DecisionForward struct {
	URL         string
	TokenFile   string
	TokenEnv    string
	TokenHeader string
}

const defaultDecisionForwardHeaderName = "X-VSR-Forward-Token"

var errDecisionForwardToken = errors.New("decision forward token unreadable")

func (f DecisionForward) enabled() bool {
	return strings.TrimSpace(f.URL) != ""
}

// remote is a client for the catalog's System One deployments sent through
// the forward; its caller closes it.
func (f DecisionForward) remote(catalog map[string]routerconfig.ModelDeployment) (*modelservice.RemoteSystemOne, error) {
	base, err := url.Parse(strings.TrimSpace(f.URL))
	if err != nil || base.Scheme == "" || base.Host == "" {
		return nil, fmt.Errorf("the decision forward URL is not an absolute URL")
	}
	token := ""
	switch {
	case strings.TrimSpace(f.TokenFile) != "":
		data, readErr := os.ReadFile(f.TokenFile)
		if readErr != nil {
			return nil, errDecisionForwardToken
		}
		token = strings.TrimSpace(string(data))
	case strings.TrimSpace(f.TokenEnv) != "":
		if token = strings.TrimSpace(os.Getenv(strings.TrimSpace(f.TokenEnv))); token == "" {
			return nil, errDecisionForwardToken
		}
	}
	header := cmp.Or(strings.TrimSpace(f.TokenHeader), defaultDecisionForwardHeaderName)
	routed := make(map[string]routerconfig.ModelDeployment, len(catalog))
	for name, deployment := range catalog {
		if endpoint, parseErr := url.Parse(deployment.Endpoint); parseErr == nil {
			endpoint.Scheme, endpoint.Host, endpoint.User = base.Scheme, base.Host, nil
			deployment.Endpoint = endpoint.String()
		}
		headers := make(map[string]string, len(deployment.Headers)+1)
		maps.Copy(headers, deployment.Headers)
		if token != "" {
			headers[header] = token
		}
		deployment.Headers = headers
		routed[name] = deployment
	}
	return modelservice.NewRemoteSystemOne(&routerconfig.RouterConfig{InlineModels: routerconfig.InlineModels{ModelDeployments: routed}})
}

var catalogSystemOnes = &catalogSystemOne{}

// load reads the deployments of the config at configPath, once per revision.
func (c *catalogSystemOne) load(configPath string) ([]decisionModelDeployment, *modelservice.RemoteSystemOne, error) {
	if strings.TrimSpace(configPath) == "" {
		return nil, nil, nil
	}
	data, err := readPersistedDashboardConfig(configPath)
	if err != nil {
		return nil, nil, err
	}
	hash := sha256.Sum256(data)
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.loaded && c.hash == hash {
		return c.deployments, c.remote, c.err
	}
	if c.remote != nil {
		_ = c.remote.Close()
	}
	c.loaded, c.hash, c.deployments, c.models, c.remote, c.err = true, hash, nil, nil, nil, nil
	readable, unknown := readableRouterConfig(data)
	c.unknown = unknown
	cfg, err := routerconfig.ParseGlobalYAMLBytesWithoutEnvExpansion(readable)
	if err != nil {
		c.err = err
		return nil, nil, err
	}
	c.deployments = catalogSystemOneDeployments(cfg)
	c.catalog = map[string]routerconfig.ModelDeployment{}
	c.models = map[string]string{}
	for name, deployment := range cfg.ModelDeployments {
		if deployment.IsSystemOne() {
			c.catalog[name] = deployment
		}
		if name != "" && deployment.Model != "" {
			c.models[name] = deployment.Model
		}
	}
	if len(c.deployments) > 0 {
		c.remote, c.err = modelservice.NewRemoteSystemOne(cfg)
	}
	return c.deployments, c.remote, c.err
}

// unknownFields names the fields of the last revision load read that this
// build does not know.
func (c *catalogSystemOne) unknownFields() []string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.unknown
}

// catalogDeployments are the System One deployments of the revision load
// read last.
func (c *catalogSystemOne) catalogDeployments() map[string]routerconfig.ModelDeployment {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.catalog
}

// configuredModels maps every configured deployment alias with a served model
// (both external System One and attached model_runtime deployments) to its
// model name.
func (c *catalogSystemOne) configuredModels(configPath string) map[string]string {
	_, _, _ = c.load(configPath)
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.models
}

func catalogSystemOneDeployments(cfg *routerconfig.RouterConfig) []decisionModelDeployment {
	names := make([]string, 0, len(cfg.ModelDeployments))
	for name, deployment := range cfg.ModelDeployments {
		if deployment.IsSystemOne() {
			names = append(names, name)
		}
	}
	sort.Strings(names)
	deployments := make([]decisionModelDeployment, 0, len(names))
	for _, name := range names {
		deployment := cfg.ModelDeployments[name]
		types := deployment.DeclaredQuestionTypes()
		if len(types) == 0 {
			types = defaultExternalQuestionTypes
		}
		deployments = append(deployments, decisionModelDeployment{
			ID: name, Model: deployment.Model, Ready: true,
			QuestionTypes: append([]string(nil), types...), Surfaces: []string{"decisions"},
			Presets: deployment.DeclaredPresets(), External: true,
			Endpoint: displayEndpoint(deployment.Endpoint), Auth: decisionAuthMode(deployment.Auth),
			Schema: deployment.Schema, CallTimeoutMS: deployment.TimeoutMs,
		})
	}
	return deployments
}

func decisionAuthMode(auth *routerconfig.DeploymentAuth) string {
	switch {
	case auth.Delegated():
		return decisionAuthDelegated
	case auth != nil && (auth.APIKeyEnv != "" || auth.APIKeyFile != ""):
		return decisionAuthKey
	default:
		return decisionAuthNone
	}
}

// displayEndpoint is an endpoint without its user information or query, which
// may carry credentials.
func displayEndpoint(endpoint string) string {
	parsed, err := url.Parse(strings.TrimSpace(endpoint))
	if err != nil || parsed.Host == "" {
		return ""
	}
	return (&url.URL{Scheme: parsed.Scheme, Host: parsed.Host, Path: parsed.Path}).String()
}

// mergeCatalogDeployments adds the catalog's deployments the Router's runtime
// did not list.
func mergeCatalogDeployments(listed, catalog []decisionModelDeployment) []decisionModelDeployment {
	seen := make(map[string]bool, len(listed))
	for _, deployment := range listed {
		seen[deployment.ID] = true
	}
	for _, deployment := range catalog {
		if !seen[deployment.ID] {
			listed = append(listed, deployment)
		}
	}
	return listed
}

// forwardCatalog sends a native System One request to an external decision
// API from this process. A delegated deployment answers with the credential
// the admin gives for this one test, which is never stored or logged.
func (t decisionModelTransport) forwardCatalog(ctx context.Context, w http.ResponseWriter, r *http.Request, selected decisionModelDeployment, body json.RawMessage, credential string) {
	if !callerCanViewConfigSecrets(r) {
		decisionModelError(w, http.StatusForbidden, "admin_required", "Only an admin can call an external decision API from the Dashboard")
		return
	}
	_, remote, err := catalogSystemOnes.load(t.configPath)
	if err != nil || remote == nil || !remote.Serves(selected.ID) {
		decisionModelError(w, http.StatusNotFound, "model_not_found", "The selected deployment is no longer configured")
		return
	}
	if t.forward.enabled() {
		forwarded, forwardErr := t.forward.remote(catalogSystemOnes.catalogDeployments())
		if forwardErr != nil {
			message := "The decision forward is misconfigured: its URL is not an absolute URL"
			if errors.Is(forwardErr, errDecisionForwardToken) {
				message = "The decision forward's token is not available to the Dashboard"
			}
			decisionModelError(w, http.StatusServiceUnavailable, "forward_unavailable", message)
			return
		}
		defer forwarded.Close()
		remote = forwarded
		if parsed, parseErr := url.Parse(t.forward.URL); parseErr == nil {
			selected.Endpoint = (&url.URL{Scheme: parsed.Scheme, Host: parsed.Host}).String()
		}
	}
	credential = strings.TrimSpace(credential)
	if selected.Auth == decisionAuthDelegated && credential == "" {
		decisionModelError(w, http.StatusBadRequest, "credential_required",
			"This deployment answers with the requesting user's credential: give one for this test; it is sent once and never stored")
		return
	}
	callCtx := principal.ForRequest(ctx, credential)
	started := time.Now()
	result, err := remote.Forward(callCtx, selected.ID, body)
	elapsed := time.Since(started)
	timing := fmt.Sprintf("external;dur=%.1f", float64(elapsed.Microseconds())/1000)
	if result.ServerTiming != "" {
		timing += ", " + result.ServerTiming
	}
	w.Header().Set("Server-Timing", timing)
	if len(result.Body) > 0 && json.Valid(result.Body) {
		w.Header().Set("Content-Type", "application/json")
		status := result.Status
		if status == 0 {
			status = http.StatusOK
		}
		w.WriteHeader(status)
		_, _ = w.Write(result.Body)
		return
	}
	code, status, message := externalDecisionFailure(selected, err)
	decisionModelError(w, status, code, message)
}

// externalDecisionFailure explains a call that brought no answer without
// repeating the API's error text, which may echo the request.
func externalDecisionFailure(selected decisionModelDeployment, err error) (string, int, string) {
	host := selected.Endpoint
	if parsed, parseErr := url.Parse(selected.Endpoint); parseErr == nil && parsed.Host != "" {
		host = parsed.Host
	}
	var dnsError *net.DNSError
	var opError *net.OpError
	switch {
	case errors.Is(err, context.DeadlineExceeded):
		return "deadline_exceeded", http.StatusGatewayTimeout, fmt.Sprintf("%s did not answer in time", host)
	case errors.As(err, &dnsError), errors.As(err, &opError):
		return "external_unreachable", http.StatusBadGateway,
			fmt.Sprintf("The Dashboard cannot reach %s from this host; a network policy may block its outbound connections", host)
	case err != nil && strings.Contains(err.Error(), "api_key"):
		return "credential_unavailable", http.StatusServiceUnavailable, "The Dashboard process holds no key for this deployment; test it through a route instead"
	case errors.Is(err, modelservice.ErrRejected):
		return "invalid_request", http.StatusBadRequest, "The decision API rejected the request"
	default:
		return "external_unavailable", http.StatusBadGateway, fmt.Sprintf("%s returned no answer", host)
	}
}
