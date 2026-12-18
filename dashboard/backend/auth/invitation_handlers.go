package auth

import (
	"encoding/json"
	"errors"
	"log"
	"net/http"
	"strings"
)

type invitationMutationResponse struct {
	Invitation *Invitation `json:"invitation"`
	Token      string      `json:"token,omitempty"`
}

type publicInvitationInfo struct {
	Email         string `json:"email,omitempty"`
	Name          string `json:"name,omitempty"`
	Role          string `json:"role"`
	Kind          string `json:"kind"`
	MaxUses       int    `json:"maxUses"`
	RemainingUses int    `json:"remainingUses"`
	ExpiresAt     int64  `json:"expiresAt"`
}

func adminInvitationsHandler(svc *Service) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		ac, ok := AuthFromContext(r)
		if !ok || !ac.Perms[PermUsersManage] {
			http.Error(w, "Forbidden", http.StatusForbidden)
			return
		}
		switch r.Method {
		case http.MethodGet, http.MethodHead:
			items, err := svc.store.ListInvitations(r.Context())
			if err != nil {
				http.Error(w, "failed to list invitations", http.StatusInternalServerError)
				return
			}
			respondJSON(w, map[string]any{"invitations": items})
		case http.MethodPost:
			var request struct {
				Kind     string `json:"kind"`
				Email    string `json:"email"`
				Name     string `json:"name"`
				Role     string `json:"role"`
				Capacity int    `json:"capacity"`
			}
			if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
				http.Error(w, "invalid body", http.StatusBadRequest)
				return
			}
			if RejectRevokedMutation(w, r) {
				return
			}
			item, token, err := svc.CreateInvitationWithAudit(r.Context(), InvitationSpec{
				Kind: request.Kind, Email: request.Email, Name: request.Name, Role: request.Role, MaxUses: request.Capacity,
			}, ac.UserID, ac, auditOriginFromRequest(r))
			if err != nil {
				if writeAdminMutationAuthorizationError(w, err) {
					return
				}
				if !errors.Is(err, ErrAuditWrite) && (errors.Is(err, ErrInvalidInvitationKind) || errors.Is(err, ErrInvalidInvitationEmail) ||
					errors.Is(err, ErrInvalidInvitationName) || errors.Is(err, ErrInvalidInvitationUses) ||
					errors.Is(err, ErrInvitationUserExists) || errors.Is(err, ErrInvalidRole)) {
					http.Error(w, err.Error(), http.StatusBadRequest)
					return
				}
				log.Printf("failed to create invitation: %v", err)
				http.Error(w, "failed to create invitation", http.StatusInternalServerError)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusCreated)
			respondJSON(w, invitationMutationResponse{Invitation: item, Token: token})
		default:
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		}
	}
}

func adminInvitationItemHandler(svc *Service) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		ac, ok := AuthFromContext(r)
		if !ok || !ac.Perms[PermUsersManage] {
			http.Error(w, "Forbidden", http.StatusForbidden)
			return
		}
		path := strings.Trim(strings.TrimPrefix(r.URL.Path, "/api/admin/invitations/"), "/")
		parts := strings.Split(path, "/")
		if len(parts) == 0 || parts[0] == "" {
			http.Error(w, "invitation id required", http.StatusBadRequest)
			return
		}
		id := parts[0]
		switch {
		case r.Method == http.MethodPost && len(parts) == 2 && parts[1] == "rotate":
			if RejectRevokedMutation(w, r) {
				return
			}
			item, token, err := svc.RotateInvitationWithAudit(r.Context(), id, ac, auditOriginFromRequest(r))
			if err != nil {
				writeInvitationError(w, err)
				return
			}
			respondJSON(w, invitationMutationResponse{Invitation: item, Token: token})
		case r.Method == http.MethodDelete && len(parts) == 1:
			if RejectRevokedMutation(w, r) {
				return
			}
			if err := svc.store.RevokeInvitationWithAudit(r.Context(), id, ac, auditOriginFromRequest(r)); err != nil {
				writeInvitationError(w, err)
				return
			}
			w.WriteHeader(http.StatusNoContent)
		default:
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		}
	}
}

func publicInvitationHandler(svc *Service) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		path := strings.Trim(strings.TrimPrefix(r.URL.Path, "/api/auth/invitations/"), "/")
		parts := strings.Split(path, "/")
		if len(parts) == 0 || parts[0] == "" {
			http.Error(w, "invitation token required", http.StatusBadRequest)
			return
		}
		token := parts[0]
		switch {
		case (r.Method == http.MethodGet || r.Method == http.MethodHead) && len(parts) == 1:
			item, err := svc.InvitationInfo(r.Context(), token)
			if err != nil {
				writeInvitationError(w, err)
				return
			}
			respondJSON(w, publicInvitationInfo{
				Email: item.Email, Name: item.Name, Role: item.Role, Kind: item.Kind,
				MaxUses: item.MaxUses, RemainingUses: item.RemainingUses, ExpiresAt: item.ExpiresAt,
			})
		case r.Method == http.MethodPost && svc.refusePasswordLogin(w):
		case r.Method == http.MethodPost && len(parts) == 2 && parts[1] == "accept":
			var request struct {
				Password string `json:"password"`
				Email    string `json:"email"`
				Name     string `json:"name"`
			}
			if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
				http.Error(w, "invalid body", http.StatusBadRequest)
				return
			}
			signed, user, err := svc.AcceptInvitation(r.Context(), token, request.Email, request.Name, request.Password)
			if err != nil {
				if errors.Is(err, ErrPasswordTooLong) || errors.Is(err, ErrPasswordTooShort) {
					writePasswordHashError(w, err)
					return
				}
				writeInvitationError(w, err)
				return
			}
			perms, err := svc.store.GetEffectivePermissions(r.Context(), user.Role, user.ID)
			if err != nil {
				log.Printf("failed to load permissions after invitation accept: %v", err)
				http.Error(w, "failed to open session", http.StatusInternalServerError)
				return
			}
			setAuthSessionCookie(w, r, signed, svc.ttlDuration)
			respondJSON(w, LoginResponse{Token: signed, User: cloneSessionUser(user, perms)})
		default:
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		}
	}
}

func writeInvitationError(w http.ResponseWriter, err error) {
	if writeAdminMutationAuthorizationError(w, err) {
		return
	}
	if errors.Is(err, ErrAuditWrite) {
		log.Printf("invitation store error: %v", err)
		http.Error(w, "failed to process invitation", http.StatusInternalServerError)
		return
	}
	if errors.Is(err, ErrInvitationUnavailable) {
		http.Error(w, "invitation is no longer available", http.StatusGone)
		return
	}
	if errors.Is(err, ErrInvalidInvitationEmail) || errors.Is(err, ErrInvalidInvitationName) ||
		errors.Is(err, ErrInvitationUserExists) {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	log.Printf("invitation store error: %v", err)
	http.Error(w, "failed to process invitation", http.StatusInternalServerError)
}
