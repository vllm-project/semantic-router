package handlers

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/dashboard/backend/routerauth"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/systemone"
)

// vsrRulesTryLimit bounds one try request: the listener's own rules limit,
// with room for JSON escapes.
const vsrRulesTryLimit = 1 << 20

// Rules use management authentication only. Keep client credentials out of
// the payload even if the native inference forwarding contract changes.
type vsrRulesForwardRequest struct {
	Listener string          `json:"listener"`
	Method   string          `json:"method"`
	Path     string          `json:"path"`
	Request  json.RawMessage `json:"request"`
}

// VSRRulesTryHandler forwards a rules request over the authenticated management
// transport. Rules are bound to a listener and carry no model or client key.
func VSRRulesTryHandler(configPath, upstream string, providers ...routerauth.CredentialProvider) http.HandlerFunc {
	transport := decisionModelTransport{upstream: strings.TrimRight(upstream, "/"), client: &http.Client{Timeout: 35 * time.Second, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}}
	if len(providers) > 0 {
		transport.provider = providers[0]
	}
	return func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-store")
		var request struct {
			Listener string          `json:"listener"`
			Request  json.RawMessage `json:"request"`
		}
		decoder := json.NewDecoder(http.MaxBytesReader(w, r.Body, vsrRulesTryLimit))
		decoder.DisallowUnknownFields()
		if err := decoder.Decode(&request); err != nil || request.Listener == "" || !json.Valid(request.Request) {
			decisionModelError(w, http.StatusBadRequest, "invalid_request", "Send {listener, request} with the rules request the plugins send")
			return
		}
		cfg, err := readCanonicalConfigFile(configPath)
		if err != nil {
			decisionModelError(w, http.StatusInternalServerError, "config_unavailable", "Unable to read the config")
			return
		}
		found := false
		for _, listener := range cfg.Listeners {
			if api, ok := listener.APIs["systemone"]; listener.Name == request.Listener && ok && api.VSR != nil && api.VSR.Rules != nil {
				found = true
			}
		}
		if !found {
			decisionModelError(w, http.StatusNotFound, "listener_not_found", "The config has no System One listener of that name that binds vSR rules")
			return
		}
		forwarded := vsrRulesForwardRequest{
			Listener: request.Listener,
			Method:   http.MethodPost,
			Path:     systemone.RulesPath,
			Request:  request.Request,
		}
		var payload bytes.Buffer
		encoder := json.NewEncoder(&payload)
		encoder.SetEscapeHTML(false)
		if encodeErr := encoder.Encode(forwarded); encodeErr != nil {
			decisionModelError(w, http.StatusBadRequest, "invalid_request", "Unable to encode the rules request")
			return
		}
		ctx, cancel := context.WithTimeout(r.Context(), 35*time.Second)
		defer cancel()
		response, data, err := transport.request(ctx, http.MethodPost, systemone.ForwardPath, payload.Bytes())
		if err != nil {
			decisionModelTransportError(w, err)
			return
		}
		if !json.Valid(data) {
			decisionModelError(w, http.StatusBadGateway, "runtime_unavailable", "The Router answered with something other than JSON")
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(response.StatusCode)
		_, _ = w.Write(data)
	}
}
