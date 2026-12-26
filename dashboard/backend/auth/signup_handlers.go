package auth

import (
	"encoding/json"
	"errors"
	"log"
	"net/http"
	"net/netip"
	"strconv"
	"strings"
)

const maxSignupBodyBytes = 8 << 10

func (s *Service) clientAddr(r *http.Request) (netip.Addr, bool) {
	s.signup.mu.Lock()
	proxies := s.signup.proxies
	s.signup.mu.Unlock()
	return proxies.ClientAddr(r)
}

// ClientNetwork names the network a request comes from, keyed so that no
// address is kept, for limits that count per network. Without trusted proxies
// it reports false: behind an ingress every client would share one network.
func (s *Service) ClientNetwork(r *http.Request) (string, bool) {
	s.signup.mu.Lock()
	proxies := s.signup.proxies
	s.signup.mu.Unlock()
	if !proxies.Configured() {
		return "", false
	}
	addr, ok := proxies.ClientAddr(r)
	if !ok {
		return "", false
	}
	return s.networkHash(addr), true
}

func writeSignupError(w http.ResponseWriter, status int, code, message string) {
	if status == http.StatusTooManyRequests {
		w.Header().Set("Retry-After", "600")
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]string{"error": code, "message": message})
}

func writeSignupFailure(w http.ResponseWriter, err error) {
	var passwordErr SignupPasswordError
	switch {
	case errors.Is(err, ErrAuditWrite):
		log.Printf("sign-up failed: %v", err)
		writeSignupError(w, http.StatusInternalServerError, "signup_failed", "sign-up failed; try again later")
	case errors.Is(err, ErrSignupClosed):
		writeSignupError(w, http.StatusForbidden, "signup_closed", err.Error())
	case errors.Is(err, ErrSignupEmailTaken):
		writeSignupError(w, http.StatusConflict, "email_taken", err.Error())
	case errors.Is(err, ErrSignupNetworkLimit), errors.Is(err, ErrSignupDailyLimit), errors.Is(err, ErrSignupChallengeRate):
		writeSignupError(w, http.StatusTooManyRequests, "signup_limited", err.Error())
	case errors.Is(err, ErrSignupProof):
		writeSignupError(w, http.StatusBadRequest, "invalid_proof", err.Error())
	case errors.Is(err, ErrSignupDomain), errors.Is(err, ErrInvalidInvitationEmail), errors.Is(err, ErrSignupName):
		writeSignupError(w, http.StatusBadRequest, "invalid_identity", err.Error())
	case errors.As(err, &passwordErr), errors.Is(err, ErrPasswordTooLong), errors.Is(err, ErrPasswordTooShort):
		writeSignupError(w, http.StatusBadRequest, "weak_password", err.Error())
	default:
		log.Printf("sign-up failed: %v", err)
		writeSignupError(w, http.StatusInternalServerError, "signup_failed", "sign-up failed; try again later")
	}
}

// publicSignupHandler serves GET /api/auth/signup/ (what the login page
// offers), POST /api/auth/signup/challenge and POST /api/auth/signup/account.
func publicSignupHandler(svc *Service) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		action := strings.Trim(strings.TrimPrefix(r.URL.Path, "/api/auth/signup"), "/")
		w.Header().Set("Cache-Control", "no-store")
		switch {
		case action == "" && (r.Method == http.MethodGet || r.Method == http.MethodHead):
			respondJSON(w, svc.SignupInfo(r.Context()))
		case r.Method == http.MethodPost && svc.refusePasswordLogin(w):
		case action == "challenge" && r.Method == http.MethodPost:
			addr, ok := svc.clientAddr(r)
			if !ok {
				writeSignupError(w, http.StatusBadRequest, "no_client_address", "the client address is unknown")
				return
			}
			challenge, err := svc.NewSignupChallenge(r.Context(), addr)
			if err != nil {
				writeSignupFailure(w, err)
				return
			}
			respondJSON(w, challenge)
		case action == "account" && r.Method == http.MethodPost:
			addr, ok := svc.clientAddr(r)
			if !ok {
				writeSignupError(w, http.StatusBadRequest, "no_client_address", "the client address is unknown")
				return
			}
			var request SignupRequest
			if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxSignupBodyBytes)).Decode(&request); err != nil {
				writeSignupError(w, http.StatusBadRequest, "invalid_body", "send JSON: {email, name, password, challenge, nonce}")
				return
			}
			token, user, err := svc.SignupWithAudit(r.Context(), request, addr, auditOriginFromRequest(r))
			if err != nil {
				writeSignupFailure(w, err)
				return
			}
			perms, err := svc.store.GetEffectivePermissions(r.Context(), user.Role, user.ID)
			if err != nil {
				writeSignupFailure(w, err)
				return
			}
			setSessionCookies(w, r, svc, token)
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusCreated)
			respondJSON(w, LoginResponse{Token: token, User: cloneSessionUser(user, perms)})
		default:
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		}
	}
}

type signupSettingsResponse struct {
	SignupInfo
	ConfiguredOpen bool `json:"configuredOpen"`
	PerNetworkHour int  `json:"perNetworkHour"`
	PerNetworkDay  int  `json:"perNetworkDay"`
	DailyLimit     int  `json:"dailyLimit"`
}

func adminSignupSettingsHandler(svc *Service) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		ac, ok := AuthFromContext(r)
		if !ok || (!ac.Perms[PermUsersView] && !ac.Perms[PermUsersManage]) {
			http.Error(w, "Forbidden", http.StatusForbidden)
			return
		}
		switch r.Method {
		case http.MethodGet, http.MethodHead:
		case http.MethodPut:
			if !ac.Perms[PermUsersManage] {
				http.Error(w, "Forbidden", http.StatusForbidden)
				return
			}
			var request struct {
				Open *bool `json:"open"`
			}
			if err := json.NewDecoder(r.Body).Decode(&request); err != nil || request.Open == nil {
				http.Error(w, `send JSON: {"open": true|false}`, http.StatusBadRequest)
				return
			}
			if RejectRevokedMutation(w, r) {
				return
			}
			if err := svc.SetSignupOpenAuthorized(r.Context(), ac, *request.Open, auditOriginFromRequest(r)); err != nil {
				if writeAdminMutationAuthorizationError(w, err) {
					return
				}
				log.Printf("failed to store the sign-up setting: %v", err)
				http.Error(w, "failed to store the sign-up setting", http.StatusInternalServerError)
				return
			}
		default:
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}
		config := svc.signupConfig()
		respondJSON(w, signupSettingsResponse{
			SignupInfo: svc.SignupInfo(r.Context()), ConfiguredOpen: config.Open,
			PerNetworkHour: config.PerNetworkHour, PerNetworkDay: config.PerNetworkDay, DailyLimit: config.DailyLimit,
		})
	}
}

func adminSignupsHandler(svc *Service) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		ac, ok := AuthFromContext(r)
		if !ok || (!ac.Perms[PermUsersView] && !ac.Perms[PermUsersManage]) {
			http.Error(w, "Forbidden", http.StatusForbidden)
			return
		}
		switch r.Method {
		case http.MethodGet, http.MethodHead:
			query := r.URL.Query()
			page, _ := strconv.Atoi(query.Get("page"))
			limit, _ := strconv.Atoi(query.Get("limit"))
			list, err := svc.store.ListSignups(r.Context(), query.Get("search"), page, limit)
			if err != nil {
				log.Printf("failed to list sign-ups: %v", err)
				http.Error(w, "failed to list sign-ups", http.StatusInternalServerError)
				return
			}
			respondJSON(w, list)
		case http.MethodDelete:
			if !ac.Perms[PermUsersManage] {
				http.Error(w, "Forbidden", http.StatusForbidden)
				return
			}
			var request struct {
				IDs []string `json:"ids"`
			}
			if err := json.NewDecoder(r.Body).Decode(&request); err != nil || len(request.IDs) == 0 || len(request.IDs) > 200 {
				http.Error(w, `send JSON: {"ids": [1 to 200 account ids]}`, http.StatusBadRequest)
				return
			}
			if RejectRevokedMutation(w, r) {
				return
			}
			removed, err := svc.store.DeleteSignupsAuthorized(r.Context(), ac, request.IDs, auditOriginFromRequest(r))
			if err != nil {
				switch {
				case errors.Is(err, ErrAuditWrite):
					log.Printf("failed to remove sign-ups: %v", err)
					http.Error(w, "failed to remove sign-ups", http.StatusInternalServerError)
				case writeAdminMutationAuthorizationError(w, err):
					return
				case errors.Is(err, ErrSelfDeleteForbidden), errors.Is(err, ErrLastUserManager):
					http.Error(w, err.Error(), http.StatusConflict)
				default:
					log.Printf("failed to remove sign-ups: %v", err)
					http.Error(w, "failed to remove sign-ups", http.StatusInternalServerError)
				}
				return
			}
			respondJSON(w, map[string]int{"removed": removed})
		default:
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		}
	}
}
