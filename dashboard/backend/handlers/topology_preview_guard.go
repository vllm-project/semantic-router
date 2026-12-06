package handlers

import (
	"encoding/json"
	"math"
	"net/http"
	"strconv"
	"time"

	dashboardauth "github.com/vllm-project/semantic-router/dashboard/backend/auth"
)

const (
	routingPreviewWindow      = time.Minute
	routingPreviewsPerUser    = 30
	routingPreviewsPerNetwork = 120
	routingPreviewMaxKeys     = 8192
)

// ClientNetworkResolver names the network a request comes from. ok is false
// when that network cannot be told apart from other clients', as behind a
// shared ingress without trusted proxies.
type ClientNetworkResolver interface {
	ClientNetwork(r *http.Request) (string, bool)
}

// GuardRoutingPreview limits routing previews per account and per network. A
// preview calls no model, but the Router still evaluates every signal for it,
// and any signed-up account may ask for one.
func GuardRoutingPreview(networks ClientNetworkResolver, next http.HandlerFunc) http.HandlerFunc {
	return guardRoutingPreview(networks, time.Now, next)
}

func guardRoutingPreview(networks ClientNetworkResolver, now func() time.Time, next http.HandlerFunc) http.HandlerFunc {
	perUser := newWindowRateLimiter(now, routingPreviewWindow, routingPreviewsPerUser, routingPreviewMaxKeys)
	perNetwork := newWindowRateLimiter(now, routingPreviewWindow, routingPreviewsPerNetwork, routingPreviewMaxKeys)
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			user := ""
			if ac, ok := dashboardauth.AuthFromContext(r); ok {
				user = ac.UserID
			}
			allowed, retryAfter := perUser.Allow(user)
			if allowed && networks != nil {
				if network, ok := networks.ClientNetwork(r); ok {
					allowed, retryAfter = perNetwork.Allow(network)
				}
			}
			if !allowed {
				writeRoutingPreviewLimited(w, retryAfter)
				return
			}
		}
		next(w, r)
	}
}

func writeRoutingPreviewLimited(w http.ResponseWriter, retryAfter time.Duration) {
	w.Header().Set("Retry-After", strconv.Itoa(int(math.Ceil(retryAfter.Seconds()))))
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusTooManyRequests)
	_ = json.NewEncoder(w).Encode(map[string]string{
		"error":   "preview_rate_limited",
		"message": "Too many route previews. Wait a minute, then try again.",
	})
}
