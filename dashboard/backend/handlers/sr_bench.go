package handlers

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"time"

	dashboardauth "github.com/vllm-project/semantic-router/dashboard/backend/auth"
	"github.com/vllm-project/semantic-router/dashboard/backend/config"
)

const (
	SRBenchAPIPath          = "/api/sr-bench/v1"
	maxSRBenchRequestBytes  = 8 << 20
	maxSRBenchResponseBytes = 64 << 20
)

// SRBenchHandler is an authenticated transport to the independent sr-bench
// service. It owns no worker, run state, or process lifecycle.
type SRBenchHandler struct {
	origin    *url.URL
	token     string
	readonly  bool
	client    *http.Client
	summaries runSummaryCache
}

func NewSRBenchHandler(origin, token string, readonly bool) (*SRBenchHandler, error) {
	if err := config.ValidateSRBenchConfig(origin, "SR_BENCH_TOKEN"); err != nil {
		return nil, err
	}
	parsed, _ := url.Parse(origin)
	return &SRBenchHandler{
		origin: parsed, token: token, readonly: readonly,
		client: &http.Client{
			Timeout:       30 * time.Second,
			CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
		},
	}, nil
}

func (h *SRBenchHandler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Cache-Control", "private, no-store")
	w.Header().Set("Pragma", "no-cache")
	method, known := srBenchRouteMethod(r.URL.Path)
	if !known || r.URL.RawPath != "" {
		writeSRBenchError(w, http.StatusNotFound, "sr-bench endpoint not found")
		return
	}
	requestMethod := r.Method
	if requestMethod == http.MethodHead {
		requestMethod = http.MethodGet
	}
	if !slices.Contains(strings.Split(method, ", "), requestMethod) {
		w.Header().Set("Allow", strings.ReplaceAll(method, http.MethodGet, "GET, HEAD"))
		writeSRBenchError(w, http.StatusMethodNotAllowed, "Method not allowed")
		return
	}
	actor, ok := dashboardauth.AuthFromContext(r)
	if !ok || actor.UserID == "" {
		writeSRBenchError(w, http.StatusUnauthorized, "Authentication is required")
		return
	}
	if h.readonly && r.Method != http.MethodGet && r.Method != http.MethodHead && !dashboardauth.IsSRBenchComparisonRequest(r.Method, r.URL.Path) {
		writeSRBenchError(w, http.StatusForbidden, "Dashboard is read-only")
		return
	}
	if strings.TrimSpace(h.token) == "" {
		writeSRBenchError(w, http.StatusServiceUnavailable, "sr-bench service authentication is not configured")
		return
	}
	h.forward(w, r, actor)
}

func (h *SRBenchHandler) forward(w http.ResponseWriter, r *http.Request, actor dashboardauth.AuthContext) {
	body, err := io.ReadAll(io.LimitReader(r.Body, maxSRBenchRequestBytes+1))
	if err != nil || len(body) > maxSRBenchRequestBytes {
		writeSRBenchError(w, http.StatusRequestEntityTooLarge, "sr-bench request exceeds the size limit")
		return
	}
	upstream := *h.origin
	upstream.Path = r.URL.Path
	upstream.RawQuery = r.URL.RawQuery
	// Read the GET representation because response validation requires JSON.
	method := r.Method
	if method == http.MethodHead {
		method = http.MethodGet
	}
	request, err := http.NewRequestWithContext(r.Context(), method, upstream.String(), bytes.NewReader(body))
	if err != nil {
		writeSRBenchError(w, http.StatusBadGateway, "sr-bench request could not be forwarded")
		return
	}
	// A fresh header set excludes browser credentials, forged actor headers,
	// forwarding headers, cookies, and caller-selected authorization tokens.
	request.Header.Set("Authorization", "Bearer "+h.token)
	request.Header.Set("Content-Type", "application/json")
	request.Header.Set("Accept", "application/json")
	request.Header.Set("X-SR-Bench-Actor-ID", actor.UserID)
	request.Header.Set("X-SR-Bench-Actor-Role", actor.Role)
	if r.Method != http.MethodGet && r.Method != http.MethodHead && dashboardauth.RejectRevokedMutation(w, r) {
		return
	}
	response, err := h.client.Do(request)
	if err != nil {
		writeSRBenchError(w, http.StatusBadGateway, "sr-bench service is unavailable; saved runs remain owned by the service")
		return
	}
	defer response.Body.Close()
	data, err := io.ReadAll(io.LimitReader(response.Body, maxSRBenchResponseBytes+1))
	if err != nil || len(data) > maxSRBenchResponseBytes || !json.Valid(data) || response.StatusCode >= 300 && response.StatusCode < 400 {
		writeSRBenchError(w, http.StatusBadGateway, "sr-bench service returned an invalid response")
		return
	}
	if method == http.MethodGet && r.URL.Path == SRBenchAPIPath+"/runs" && response.StatusCode == http.StatusOK {
		data = h.enrichRunList(r.Context(), actor, data)
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(response.StatusCode)
	_, _ = w.Write(data)
}

func srBenchRouteMethod(path string) (string, bool) {
	rest := strings.TrimPrefix(path, SRBenchAPIPath)
	if rest == path {
		return "", false
	}
	switch rest {
	case "/health", "/catalog", "/datasets", "/datasets/selection", "/targets", "/replay-options", "/comparison-options", "/dataset-preparations/options":
		return http.MethodGet, true
	case "/workloads/status", "/workloads/targets":
		return http.MethodGet, true
	case "/workloads/projects":
		return "GET, POST", true
	case "/plans", "/comparisons", "/replays", "/datasets/compose":
		return http.MethodPost, true
	case "/runs", "/experiments", "/dataset-preparations":
		return "GET, POST", true
	}
	parts := strings.Split(strings.TrimPrefix(rest, "/"), "/")
	if len(parts) >= 4 && parts[0] == "workloads" && parts[1] == "projects" &&
		strings.HasPrefix(parts[2], "proj-") && validSRBenchHexID(strings.TrimPrefix(parts[2], "proj-"), 32) {
		switch {
		case len(parts) == 4 && parts[3] == "traces":
			return http.MethodGet, true
		case len(parts) == 4 && parts[3] == "iterations":
			return http.MethodGet, true
		case len(parts) == 4 && slices.Contains([]string{"rotate-token", "retention", "delete"}, parts[3]):
			return http.MethodPost, true
		case len(parts) == 4 && parts[3] == "plans":
			return http.MethodPost, true
		case len(parts) == 4 && parts[3] == "runs":
			return "GET, POST", true
		case len(parts) >= 5 && parts[3] == "runs" && strings.HasPrefix(parts[4], "eval-") &&
			validSRBenchHexID(strings.TrimPrefix(parts[4], "eval-"), 32):
			if len(parts) == 5 || len(parts) == 6 && (parts[5] == "report" || parts[5] == "overview") {
				return http.MethodGet, true
			}
			if len(parts) == 7 && parts[5] == "review" {
				return "GET, POST", true
			}
			if len(parts) == 6 && parts[5] == "cancel" {
				return http.MethodPost, true
			}
		case len(parts) == 4 && parts[3] == "datasets":
			return "GET, POST", true
		case len(parts) == 5 && parts[3] == "datasets" && strings.HasPrefix(parts[4], "data-") &&
			validSRBenchHexID(strings.TrimPrefix(parts[4], "data-"), 32):
			return http.MethodGet, true
		case len(parts) == 5 && parts[3] == "imports" && parts[4] == "preview":
			return http.MethodPost, true
		}
	}
	if len(parts) == 2 && parts[0] == "dataset-preparations" &&
		strings.HasPrefix(parts[1], "prep-") && validSRBenchHexID(strings.TrimPrefix(parts[1], "prep-"), 32) {
		return http.MethodGet, true
	}
	if len(parts) >= 2 && parts[0] == "experiments" && validSRBenchExperimentID(parts[1]) {
		if len(parts) == 2 {
			return "GET, DELETE", true
		}
		if len(parts) == 3 && parts[2] == "runs" {
			return "GET, POST", true
		}
		return "", false
	}
	if len(parts) >= 2 && parts[0] == "datasets" && validSRBenchDatasetID(parts[1]) {
		if len(parts) == 2 || len(parts) == 3 && parts[2] == "cases" {
			return http.MethodGet, true
		}
		return "", false
	}
	if len(parts) < 2 || parts[0] != "runs" || !validSRBenchRunID(parts[1]) {
		return "", false
	}
	if len(parts) == 2 {
		return http.MethodGet, true
	}
	if len(parts) == 3 {
		switch parts[2] {
		case "results", "report", "events", "calls":
			return http.MethodGet, true
		case "cancel", "regrade", "export", "recover-plan", "recover", "reconcile-usage", "candidate-plan":
			return http.MethodPost, true
		}
	}
	if len(parts) == 4 && parts[2] == "calls" && validSRBenchRunID(parts[3]) {
		return http.MethodGet, true
	}
	return "", false
}

func validSRBenchDatasetID(value string) bool {
	return validSRBenchHexID(value, 64)
}

func validSRBenchExperimentID(value string) bool {
	return strings.HasPrefix(value, "exp-") && validSRBenchHexID(strings.TrimPrefix(value, "exp-"), 32)
}

func validSRBenchHexID(value string, length int) bool {
	if len(value) != length {
		return false
	}
	for _, char := range value {
		switch {
		case char >= 'a' && char <= 'f', char >= '0' && char <= '9':
		default:
			return false
		}
	}
	return true
}

func validSRBenchRunID(value string) bool {
	if value == "" || len(value) > 128 {
		return false
	}
	for _, char := range value {
		switch {
		case char >= 'a' && char <= 'z', char >= 'A' && char <= 'Z', char >= '0' && char <= '9', char == '-', char == '_':
		default:
			return false
		}
	}
	return true
}

func writeSRBenchError(w http.ResponseWriter, status int, message string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{"error": map[string]string{"message": message}})
}
