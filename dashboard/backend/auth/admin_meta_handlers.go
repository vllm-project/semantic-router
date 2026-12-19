package auth

import (
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"strings"
)

func adminPermissionsHandler(svc *Service) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		ac, ok := AuthFromContext(r)
		if !ok || !ac.Perms[PermUsersManage] {
			http.Error(w, "Forbidden", http.StatusForbidden)
			return
		}
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		perms, err := svc.store.ListRolePermissions(r.Context())
		if err != nil {
			log.Printf("failed to list role permissions: %v", err)
			http.Error(w, "failed to list permissions", http.StatusInternalServerError)
			return
		}

		respondJSON(w, map[string]any{"rolePermissions": perms, "allPermissions": AllPermissions})
	}
}

func adminAuditLogsHandler(svc *Service) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		ac, ok := AuthFromContext(r)
		if !ok || !ac.Perms[PermUsersManage] {
			http.Error(w, "Forbidden", http.StatusForbidden)
			return
		}
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		legacyResponse := usesLegacyAuditLogResponse(r)
		options, page, err := auditLogOptionsFromRequest(r)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if legacyResponse {
			applyLegacyAuditLogDefaults(r, &options)
		}

		logs, total, err := svc.store.QueryAuditLogs(r.Context(), options)
		if err != nil {
			if errors.Is(err, ErrInvalidAuditLogFilter) {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			log.Printf("failed to query audit logs: %v", err)
			http.Error(w, "failed to query audit logs", http.StatusInternalServerError)
			return
		}

		if legacyResponse {
			respondJSON(w, logs)
			return
		}

		response := AuditLogPageResponse{
			Logs:  logs,
			Total: total,
			Page:  page,
			Limit: options.Limit,
		}
		if r.URL.Query().Get("facets") == "1" {
			facets, err := svc.store.AuditLogFacets(r.Context())
			if err != nil {
				log.Printf("failed to summarize audit logs: %v", err)
				http.Error(w, "failed to query audit logs", http.StatusInternalServerError)
				return
			}
			response.Facets = &facets
		}
		respondJSON(w, response)
	}
}

func adminUserPasswordHandler(svc *Service) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		ac, ok := AuthFromContext(r)
		if !ok || !ac.Perms[PermUsersManage] {
			http.Error(w, "Forbidden", http.StatusForbidden)
			return
		}
		if r.Method != http.MethodPost {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}
		idemKey, keyErr := passwordResetIdempotencyKey(r)
		if keyErr != nil {
			http.Error(w, keyErr.Error(), http.StatusBadRequest)
			return
		}

		var req struct {
			UserID   string `json:"userId"`
			Password string `json:"password"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, "invalid body", http.StatusBadRequest)
			return
		}
		if req.UserID == "" || req.Password == "" {
			http.Error(w, "userId and password are required", http.StatusBadRequest)
			return
		}
		if RejectRevokedMutation(w, r) {
			return
		}

		// The store writes the audit row in the reset transaction, so success
		// is reported only after the hash, the session revocation and the audit
		// row have committed together.
		result, err := svc.ResetPasswordAtomically(r.Context(), ac, req.UserID, req.Password, idemKey, CredentialAuditOrigin{
			Method: r.Method, Path: r.URL.Path, IP: r.RemoteAddr, UserAgent: r.UserAgent(),
		})
		if err != nil {
			writePasswordResetError(w, err)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		if err := json.NewEncoder(w).Encode(map[string]bool{"ok": true, "replayed": result.Replayed}); err != nil {
			recordCredentialTerminalFailure(CredentialActionAdminPasswordReset, credentialFailureResponseWrite)
		}
	}
}

// maxIdempotencyKeyLength caps the Idempotency-Key header in bytes.
const maxIdempotencyKeyLength = 128

var errIdempotencyKeyInvalid = fmt.Errorf(
	"the Idempotency-Key header is required: 1 to %d visible ASCII characters", maxIdempotencyKeyLength)

func passwordResetIdempotencyKey(r *http.Request) (string, error) {
	key := strings.TrimSpace(r.Header.Get("Idempotency-Key"))
	if key == "" || len(key) > maxIdempotencyKeyLength {
		return "", errIdempotencyKeyInvalid
	}
	for i := 0; i < len(key); i++ {
		if key[i] < '!' || key[i] > '~' {
			return "", errIdempotencyKeyInvalid
		}
	}
	return key, nil
}

func writePasswordResetError(w http.ResponseWriter, err error) {
	if writeAdminMutationAuthorizationError(w, err) {
		return
	}
	switch {
	case errors.Is(err, ErrPasswordTooLong), errors.Is(err, ErrPasswordTooShort):
		writePasswordHashError(w, err)
	case errors.Is(err, sql.ErrNoRows):
		http.Error(w, "user not found", http.StatusNotFound)
	case errors.Is(err, ErrCredentialRequestConflict), errors.Is(err, ErrCredentialPasswordMismatch):
		http.Error(w, err.Error(), http.StatusConflict)
	default:
		recordCredentialTerminalFailure(CredentialActionAdminPasswordReset, classifyCredentialFailure(err))
		http.Error(w, "failed to update password", http.StatusInternalServerError)
	}
}
