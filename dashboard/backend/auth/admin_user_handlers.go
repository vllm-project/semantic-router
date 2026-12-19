package auth

import (
	"database/sql"
	"encoding/json"
	"errors"
	"log"
	"net/http"
	"strconv"
	"strings"
)

// ErrLastUserManager is returned by validateRemainingUserManagers when a
// role/status change would leave the system with no active user managers.
var ErrLastUserManager = errors.New("cannot remove the last active user manager")

func adminUsersCollectionHandler(svc *Service) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		ac, ok := AuthFromContext(r)
		if !ok {
			http.Error(w, "Unauthorized", http.StatusUnauthorized)
			return
		}

		canList := ac.Perms[PermUsersManage] || ac.Perms[PermUsersView]
		if !canList {
			http.Error(w, "Forbidden", http.StatusForbidden)
			return
		}

		switch r.Method {
		case http.MethodGet, http.MethodHead:
			handleAdminUsersList(w, r, svc)
		default:
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		}
	}
}

func handleAdminUsersList(w http.ResponseWriter, r *http.Request, svc *Service) {
	page := positiveQueryInt(r, "page", 1, 1_000_000)
	limit := positiveQueryInt(r, "limit", 100, 200)
	options := UserListOptions{
		Status: r.URL.Query().Get("status"),
		Role:   r.URL.Query().Get("role"),
		Query:  r.URL.Query().Get("q"),
		Sort:   r.URL.Query().Get("sort"),
		Order:  r.URL.Query().Get("order"),
		Limit:  limit,
		Offset: (page - 1) * limit,
	}
	users, err := svc.store.ListUsers(r.Context(), options)
	if err != nil {
		log.Printf("failed to list users: %v", err)
		http.Error(w, "failed to list users", http.StatusInternalServerError)
		return
	}
	total, err := svc.store.CountFilteredUsers(r.Context(), options)
	if err != nil {
		log.Printf("failed to count users: %v", err)
		http.Error(w, "failed to list users", http.StatusInternalServerError)
		return
	}
	stats, err := svc.store.UserDirectoryStats(r.Context())
	if err != nil {
		log.Printf("failed to load user stats: %v", err)
		http.Error(w, "failed to list users", http.StatusInternalServerError)
		return
	}

	respondJSON(w, ListUsersResponse{
		Users:      users,
		Total:      total,
		Page:       page,
		Limit:      limit,
		Active:     stats.Active,
		Privileged: stats.Privileged,
	})
}

func positiveQueryInt(r *http.Request, key string, fallback, maximum int) int {
	value, err := strconv.Atoi(r.URL.Query().Get(key))
	if err != nil || value < 1 {
		return fallback
	}
	if value > maximum {
		return maximum
	}
	return value
}

func adminUserItemHandler(svc *Service) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		ac, ok := AuthFromContext(r)
		if !ok {
			http.Error(w, "Unauthorized", http.StatusUnauthorized)
			return
		}

		canView := ac.Perms[PermUsersManage] || ac.Perms[PermUsersView]
		if !canView {
			http.Error(w, "Forbidden", http.StatusForbidden)
			return
		}

		userID := strings.TrimPrefix(r.URL.Path, "/api/admin/users/")
		if userID == "" {
			http.Error(w, "user id required", http.StatusBadRequest)
			return
		}

		switch r.Method {
		case http.MethodGet, http.MethodHead:
			handleAdminUserGet(w, r, svc, userID)
		case http.MethodPatch:
			handleAdminUserPatch(w, r, svc, ac, userID)
		case http.MethodDelete:
			handleAdminUserDelete(w, r, svc, ac, userID)
		default:
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		}
	}
}

func handleAdminUserGet(w http.ResponseWriter, r *http.Request, svc *Service, userID string) {
	user, err := svc.store.GetUserByID(r.Context(), userID)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			http.Error(w, "user not found", http.StatusNotFound)
			return
		}
		log.Printf("failed to load user: %v", err)
		http.Error(w, "failed to load user", http.StatusInternalServerError)
		return
	}

	respondJSON(w, user)
}

func optionalTrimmedString(raw string) *string {
	value := strings.TrimSpace(raw)
	if value == "" {
		return nil
	}

	return &value
}

func handleAdminUserPatch(
	w http.ResponseWriter,
	r *http.Request,
	svc *Service,
	ac AuthContext,
	userID string,
) {
	if !ac.Perms[PermUsersManage] {
		http.Error(w, "Forbidden", http.StatusForbidden)
		return
	}

	var req UpdateUserRequest
	if decodeErr := json.NewDecoder(r.Body).Decode(&req); decodeErr != nil {
		http.Error(w, "invalid body", http.StatusBadRequest)
		return
	}

	patch := UserUpdatePatch{
		Role:   optionalTrimmedString(req.Role),
		Status: optionalTrimmedString(req.Status),
	}

	if RejectRevokedMutation(w, r) {
		return
	}

	user, err := svc.store.PatchUserAuthorized(
		r.Context(),
		ac,
		userID,
		patch,
		auditOriginFromRequest(r),
	)
	if err != nil {
		switch {
		case errors.Is(err, ErrAuditWrite):
			log.Printf("failed to update user: %v", err)
			http.Error(w, "failed to update user", http.StatusInternalServerError)
		case writeAdminMutationAuthorizationError(w, err):
			return
		case errors.Is(err, ErrInvalidRole), errors.Is(err, ErrInvalidUserStatus):
			http.Error(w, err.Error(), http.StatusBadRequest)
		case errors.Is(err, ErrSelfUpdateForbidden), errors.Is(err, ErrLastUserManager):
			http.Error(w, err.Error(), http.StatusConflict)
		case errors.Is(err, sql.ErrNoRows):
			http.Error(w, "user not found", http.StatusNotFound)
		default:
			log.Printf("failed to update user: %v", err)
			http.Error(w, "failed to update user", http.StatusInternalServerError)
		}
		return
	}

	respondJSON(w, user)
}

func handleAdminUserDelete(
	w http.ResponseWriter,
	r *http.Request,
	svc *Service,
	ac AuthContext,
	userID string,
) {
	if !ac.Perms[PermUsersManage] {
		http.Error(w, "Forbidden", http.StatusForbidden)
		return
	}

	if userID == ac.UserID {
		http.Error(w, ErrSelfDeleteForbidden.Error(), http.StatusConflict)
		return
	}

	if RejectRevokedMutation(w, r) {
		return
	}

	err := svc.store.DeleteUserWithAudit(
		r.Context(),
		ac,
		userID,
		auditOriginFromRequest(r),
	)
	if err != nil {
		switch {
		case errors.Is(err, ErrAuditWrite):
			log.Printf("failed to delete user: %v", err)
			http.Error(w, "failed to delete user", http.StatusInternalServerError)
		case writeAdminMutationAuthorizationError(w, err):
			return
		case errors.Is(err, ErrSelfDeleteForbidden), errors.Is(err, ErrLastUserManager):
			http.Error(w, err.Error(), http.StatusConflict)
		case errors.Is(err, sql.ErrNoRows):
			http.Error(w, "user not found", http.StatusNotFound)
		default:
			log.Printf("failed to delete user: %v", err)
			http.Error(w, "failed to delete user", http.StatusInternalServerError)
		}
		return
	}

	w.WriteHeader(http.StatusNoContent)
}
