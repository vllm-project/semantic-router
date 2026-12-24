package router

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/url"
	"os"
	"slices"
	"strings"

	"gopkg.in/yaml.v3"

	"github.com/vllm-project/semantic-router/dashboard/backend/auth"
	"github.com/vllm-project/semantic-router/dashboard/backend/config"
	"github.com/vllm-project/semantic-router/dashboard/backend/middleware"
	"github.com/vllm-project/semantic-router/dashboard/backend/proxy"
	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

const (
	playgroundChatPath             = "/api/router/v1/chat/completions"
	playgroundBodyLimit            = 16 << 20
	playgroundErrorHeader          = "X-VSR-Playground-Error"
	playgroundUpstreamUnauthorized = "upstream-unauthorized"
	playgroundKeyEnvs              = "DASHBOARD_PLAYGROUND_CLIENT_KEY_ENVS"
)

type playgroundDispatchKey struct{}

type playgroundDispatch struct {
	target *url.URL
	key    string
}

type playgroundClientPolicies map[string]*routerconfig.EntrypointClientAuth

// Read the same file once for listener and key selection. The Router continues
// to enforce the policy of its active runtime configuration.
func readPlaygroundGateway(cfg *config.Config) (*url.URL, playgroundClientPolicies, error) {
	data, err := readDynamicRuntimeConfig(cfg.AbsConfigPath)
	if err != nil {
		return nil, nil, err
	}
	target, err := resolveDynamicEnvoyTarget(cfg.EnvoyURL, data)
	if err != nil {
		return nil, nil, err
	}
	var document struct {
		Entrypoints []routerconfig.CanonicalEntrypoint `yaml:"entrypoints"`
	}
	if err := yaml.Unmarshal(data, &document); err != nil {
		return nil, nil, errors.New("runtime entrypoints are unavailable")
	}
	policies := make(playgroundClientPolicies)
	seen := make(map[string]bool)
	for _, entrypoint := range document.Entrypoints {
		if entrypoint.API != "" && entrypoint.API != routerconfig.ChatAPI {
			continue
		}
		for _, name := range entrypoint.ModelNames {
			name = strings.TrimSpace(name)
			if seen[name] {
				return nil, nil, errors.New("runtime entrypoint names are ambiguous")
			}
			seen[name] = true
			if entrypoint.ClientAuth != nil {
				policies[name] = entrypoint.ClientAuth
			}
		}
	}
	return target, policies, nil
}

func readPlaygroundKey(policy *routerconfig.EntrypointClientAuth, allowedEnvs []string) string {
	if policy.Type != routerconfig.ClientAuthBearerAPIKey {
		return ""
	}
	// Dashboard editors can name variables in Router YAML. The Dashboard
	// process owner explicitly grants access to just the client-key variables.
	for _, name := range policy.APIKeyEnvs {
		if !slices.Contains(allowedEnvs, name) {
			continue
		}
		value := os.Getenv(name)
		if value != "" && strings.IndexFunc(value, func(c rune) bool { return c < '!' || c > '~' }) < 0 {
			return value
		}
	}
	return ""
}

func playgroundAllowedKeyEnvs() []string {
	names := strings.Split(os.Getenv(playgroundKeyEnvs), ",")
	for i := range names {
		names[i] = strings.TrimSpace(names[i])
	}
	return names
}

func canUsePlaygroundKeys(r *http.Request) bool {
	principal, ok := auth.AuthFromContext(r)
	return ok && principal.Role == auth.RoleAdmin && principal.Perms[auth.PermInferenceRun] && principal.Perms[auth.PermPlaygroundProtected]
}

func servePlaygroundChat(w http.ResponseWriter, r *http.Request, cfg *config.Config, upstream http.Handler) {
	if middleware.HandleCORSPreflight(w, r) {
		return
	}
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", http.MethodPost)
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}
	var key string
	if cfg.EnvoyURL != "" {
		target, policies, err := readPlaygroundGateway(cfg)
		if err != nil {
			http.Error(w, "The Playground inference gateway is unavailable", http.StatusBadGateway)
			return
		}
		if len(policies) != 0 {
			var proceed bool
			key, proceed = authorizePlaygroundModel(w, r, policies)
			if !proceed {
				return
			}
		}
		r = r.WithContext(context.WithValue(r.Context(), playgroundDispatchKey{}, playgroundDispatch{target: target, key: key}))
	}
	// The proxy dispatch names the Router's inference path, but the caller's
	// request stays as it arrived: the audit entry written after this handler
	// records the path that was requested.
	r = r.Clone(r.Context())
	r.URL.Path = "/v1/chat/completions"
	r.URL.RawPath = ""
	if key != "" {
		proxy.ServeWithLiveAuthorization(w, r, upstream, func(ctx context.Context) error {
			return auth.RevalidateAdminPermission(ctx, auth.PermPlaygroundProtected)
		}, 0)
		return
	}
	if policy, ok := auth.RoutePolicyFromContext(r); ok && policy.ProxyUpstream && policy.Permission == auth.PermInferenceRun {
		proxy.ServeWithLiveAuthorization(w, r, upstream, func(ctx context.Context) error {
			return auth.RevalidateRequest(r.WithContext(ctx))
		}, 0)
		return
	}
	upstream.ServeHTTP(w, r)
}

func authorizePlaygroundModel(w http.ResponseWriter, r *http.Request, policies playgroundClientPolicies) (string, bool) {
	if r.Body == nil || (r.Header.Get("Content-Encoding") != "" && !strings.EqualFold(r.Header.Get("Content-Encoding"), "identity")) {
		http.Error(w, "Playground needs an uncompressed JSON request", http.StatusBadRequest)
		return "", false
	}
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, playgroundBodyLimit))
	if err != nil {
		var tooLarge *http.MaxBytesError
		if errors.As(err, &tooLarge) {
			http.Error(w, "Request body too large", http.StatusRequestEntityTooLarge)
		} else {
			http.Error(w, "Invalid Playground request body", http.StatusBadRequest)
		}
		return "", false
	}
	model, err := playgroundRequestedModel(body)
	if err != nil {
		http.Error(w, "Playground needs an unambiguous model in a JSON request", http.StatusBadRequest)
		return "", false
	}
	r.Body = io.NopCloser(bytes.NewReader(body))
	policy := policies[model]
	if policy == nil {
		return "", true
	}
	if !canUsePlaygroundKeys(r) {
		http.Error(w, "You do not have permission to use this protected model in Playground", http.StatusForbidden)
		return "", false
	}
	key := readPlaygroundKey(policy, playgroundAllowedKeyEnvs())
	if key == "" {
		http.Error(w, "This protected model is unavailable in Playground because its key is not configured", http.StatusServiceUnavailable)
		return "", false
	}
	return key, true
}

// Keep the original body intact for the Router. Read the exact top-level
// model once and reject competing spellings before a key can be attached.
func playgroundRequestedModel(body []byte) (string, error) {
	invalid := errors.New("invalid Playground model")
	if !json.Valid(body) {
		return "", invalid
	}
	decoder := json.NewDecoder(bytes.NewReader(body))
	if token, err := decoder.Token(); err != nil || token != json.Delim('{') {
		return "", invalid
	}
	var model string
	var found bool
	for decoder.More() {
		field, err := decoder.Token()
		if err != nil {
			return "", invalid
		}
		var value json.RawMessage
		if err := decoder.Decode(&value); err != nil {
			return "", invalid
		}
		if name, _ := field.(string); strings.EqualFold(name, "model") {
			if found || name != "model" || json.Unmarshal(value, &model) != nil {
				return "", invalid
			}
			found = true
		}
	}
	return strings.TrimSpace(model), nil
}

// Only the inference proxy marks this response. A Dashboard authentication
// failure occurs before the proxy runs and keeps its normal 401 handling.
func markPlaygroundUpstreamResponse(response *http.Response) {
	response.Header.Del(playgroundErrorHeader)
	response.Header.Del("Set-Cookie")
	if response.StatusCode != http.StatusUnauthorized {
		return
	}
	response.Header.Set(playgroundErrorHeader, playgroundUpstreamUnauthorized)
	response.Header.Set("Cache-Control", "no-store")
	dispatch, _ := response.Request.Context().Value(playgroundDispatchKey{}).(playgroundDispatch)
	if dispatch.key == "" {
		return
	}
	_ = response.Body.Close()
	const message = "The Router rejected authorization for this model."
	response.Body = io.NopCloser(strings.NewReader(message))
	response.ContentLength = int64(len(message))
	response.Trailer = nil
	response.Header = http.Header{
		"Cache-Control": {"no-store"},
		"Content-Type":  {"text/plain; charset=utf-8"},
	}
	response.Header.Set(playgroundErrorHeader, playgroundUpstreamUnauthorized)
}
