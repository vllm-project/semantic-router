package auth

import (
	"encoding/json"
	"errors"
	"log"
	"net/http"
	"strings"
)

func bootstrapCanRegisterHandler(svc *Service) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		// When neither explicit open bootstrap nor dashboard setup mode is active,
		// always report false. This avoids leaking to unauthenticated callers
		// whether a non-bootstrap instance is freshly deployed and claimable.
		if !svc.OpenBootstrapEnabled() {
			respondJSON(w, BootstrapStatusResponse{CanRegister: false})
			return
		}

		canRegister, err := svc.CanBootstrap(r.Context())
		if err != nil {
			log.Printf("failed to check bootstrap status: %v", err)
			http.Error(w, "failed to check bootstrap status", http.StatusInternalServerError)
			return
		}

		respondJSON(w, BootstrapStatusResponse{CanRegister: canRegister})
	}
}

// hashBootstrapPassword is an indirection over Service.HashPassword so tests
// can observe that no bcrypt work happens once the bootstrap window is closed.
var hashBootstrapPassword = func(svc *Service, password string) (string, error) {
	return svc.HashPassword(password)
}

func bootstrapRegisterHandler(svc *Service) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}
		if svc.refusePasswordLogin(w) {
			return
		}

		if !svc.OpenBootstrapEnabled() {
			http.Error(w, "open bootstrap is disabled; provision an admin via DASHBOARD_ADMIN_* or set DASHBOARD_ALLOW_OPEN_BOOTSTRAP=true to enable web-form bootstrap", http.StatusForbidden)
			return
		}

		var req BootstrapRegistrationRequest
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxPublicAuthBodyBytes)).Decode(&req); err != nil {
			http.Error(w, "invalid body", http.StatusBadRequest)
			return
		}
		if strings.TrimSpace(req.Email) == "" || strings.TrimSpace(req.Password) == "" {
			http.Error(w, "email and password are required", http.StatusBadRequest)
			return
		}

		// Fast-reject before the expensive bcrypt hash: once an admin exists this
		// request is certain to fail, and hashing first lets unauthenticated
		// callers burn a full cost-12 bcrypt round per request for as long as the
		// bootstrap endpoint stays enabled. This check is a cheap pre-filter
		// only; BootstrapRegister re-checks under its lock, which remains the
		// correctness gate for concurrent requests.
		canBootstrap, err := svc.CanBootstrap(r.Context())
		if err != nil {
			log.Printf("failed to check bootstrap status: %v", err)
			http.Error(w, "failed to check bootstrap status", http.StatusInternalServerError)
			return
		}
		if !canBootstrap {
			http.Error(w, "bootstrap is disabled", http.StatusConflict)
			return
		}

		hash, err := hashBootstrapPassword(svc, req.Password)
		if err != nil {
			writePasswordHashError(w, err)
			return
		}

		// Atomic check-and-create: only one admin can be created via this path even
		// under concurrent requests (see Service.BootstrapRegister).
		user, err := svc.BootstrapRegister(r.Context(), req.Email, req.Name, hash)
		if errors.Is(err, ErrBootstrapClosed) {
			http.Error(w, "bootstrap is disabled", http.StatusConflict)
			return
		}
		if err != nil {
			log.Printf("bootstrap registration failed: %v", err)
			http.Error(w, "bootstrap registration failed", http.StatusInternalServerError)
			return
		}

		token, err := svc.issueTokenForContext(r.Context(), user)
		if err != nil {
			log.Printf("failed to issue session token: %v", err)
			http.Error(w, "failed to create session", http.StatusInternalServerError)
			return
		}

		perms, err := svc.store.GetEffectivePermissions(r.Context(), user.Role, user.ID)
		if err != nil {
			log.Printf("failed to load permissions: %v", err)
			http.Error(w, "failed to create session", http.StatusInternalServerError)
			return
		}

		setSessionCookies(w, r, svc, token)
		writeAudit(r, svc, "user.bootstrap", "/api/auth/bootstrap/register", "")
		respondJSON(w, LoginResponse{Token: token, User: cloneSessionUser(user, perms)})
	}
}

// maxPublicAuthBodyBytes bounds the body a request without a session may send:
// bootstrap registration, login and invitation acceptance read short strings.
const maxPublicAuthBodyBytes = 8 << 10

func loginHandler(svc *Service) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		if svc.refusePasswordLogin(w) {
			return
		}
		var req LoginRequest
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxPublicAuthBodyBytes)).Decode(&req); err != nil {
			http.Error(w, "invalid body", http.StatusBadRequest)
			return
		}

		email := strings.TrimSpace(req.Email)
		addr, hasAddr := svc.clientAddr(r)
		if !svc.allowLogin(email, addr, hasAddr) {
			w.Header().Set("Retry-After", "600")
			http.Error(w, ErrLoginThrottled.Error(), http.StatusTooManyRequests)
			return
		}
		token, user, err := svc.Login(r.Context(), email, req.Password)
		if err != nil {
			if errors.Is(err, ErrInvalidCredentials) || errors.Is(err, ErrUserNotActive) {
				svc.failLogin(email, addr, hasAddr)
				http.Error(w, err.Error(), http.StatusUnauthorized)
				return
			}
			log.Printf("login store error: %v", err)
			http.Error(w, "authentication failed", http.StatusUnauthorized)
			return
		}

		perms, err := svc.store.GetEffectivePermissions(r.Context(), user.Role, user.ID)
		if err != nil {
			log.Printf("failed to load permissions: %v", err)
			http.Error(w, "failed to create session", http.StatusInternalServerError)
			return
		}

		setSessionCookies(w, r, svc, token)
		respondJSON(w, LoginResponse{Token: token, User: cloneSessionUser(user, perms)})
	}
}

func meHandler(svc *Service) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		ac, ok := AuthFromContext(r)
		if !ok {
			http.Error(w, "Unauthorized", http.StatusUnauthorized)
			return
		}

		user, err := svc.GetByID(r.Context(), ac.UserID)
		if err != nil || user == nil {
			http.Error(w, "Unauthorized", http.StatusUnauthorized)
			return
		}

		respondJSON(w, map[string]any{"user": cloneSessionUser(user, ac.Perms)})
	}
}
