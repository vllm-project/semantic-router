package auth

import (
	"context"
	"database/sql"
	"errors"
	"net/http"
	"strings"

	"github.com/google/uuid"
)

// OIDCSyncInput describes a verified OIDC identity and mapped dashboard role.
type OIDCSyncInput struct {
	Email  string
	Name   string
	Role   string
	Domain string
}

// OIDCSyncResult describes a committed OIDC account sync transaction.
type OIDCSyncResult struct {
	User    *User
	Outcome string
}

var errOIDCRoleMissing = errors.New("no role for this account")

type oidcRefusalError struct {
	userID  string
	outcome string
	err     error
}

func (e *oidcRefusalError) Error() string {
	return e.err.Error()
}

func (e *oidcRefusalError) Unwrap() error {
	return e.err
}

// SyncOIDCAccount atomically commits the account sync and its auth.oidc.created,
// auth.oidc.linked, or auth.oidc.role_synced audit event.
// As with signup and bootstrap, session issuance follows the commit.
// The OIDC callback records auth.oidc.error if session issuance fails.
func (s *Store) SyncOIDCAccount(
	ctx context.Context,
	input OIDCSyncInput,
	origin AuditOrigin,
) (OIDCSyncResult, error) {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return OIDCSyncResult{}, err
	}
	defer func() { _ = tx.Rollback() }()

	email := strings.ToLower(strings.TrimSpace(input.Email))

	var id, currentRole, status string
	lookupErr := tx.QueryRowContext(
		ctx,
		"SELECT id, role, status FROM users WHERE email = ?",
		email,
	).Scan(&id, &currentRole, &status)

	isNew := errors.Is(lookupErr, sql.ErrNoRows)
	if lookupErr != nil && !isNew {
		return OIDCSyncResult{}, lookupErr
	}

	if !isNew {
		currentRole = canonicalRole(currentRole)
		if status != defaultUserStatusActive {
			return OIDCSyncResult{}, &oidcRefusalError{
				userID:  id,
				outcome: "disabled",
				err:     ErrUserNotActive,
			}
		}
	}

	if input.Role == "" {
		return OIDCSyncResult{}, &oidcRefusalError{
			userID:  id,
			outcome: "role",
			err:     errOIDCRoleMissing,
		}
	}

	role, err := normalizeRole(input.Role)
	if err != nil {
		return OIDCSyncResult{}, err
	}

	now := nowUnix()
	outcome := "created"
	previousRole := ""

	var user *User
	if isNew {
		name := input.Name
		if name == "" {
			name, _, _ = strings.Cut(email, "@")
		}

		id = uuid.NewString()

		err = requireOneAffected(tx.ExecContext(ctx, `
			INSERT INTO users (
				id, email, name, password_hash, role, status,
				created_at, updated_at, last_login_at
			) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
			id, email, name, "", role, defaultUserStatusActive,
			now, now, now,
		))
		if err != nil {
			return OIDCSyncResult{}, err
		}

		user = &User{
			ID:          id,
			Email:       email,
			Name:        name,
			Role:        role,
			Status:      defaultUserStatusActive,
			CreatedAt:   now,
			UpdatedAt:   now,
			LastLoginAt: &now,
		}
	} else {
		outcome = "linked"

		var res sql.Result
		if role != currentRole {
			res, err = tx.ExecContext(
				ctx,
				"UPDATE users SET role = ?, last_login_at = ?, updated_at = ? WHERE id = ?",
				role, now, now, id,
			)
			outcome = "role_synced"
			previousRole = currentRole
		} else {
			res, err = tx.ExecContext(
				ctx,
				"UPDATE users SET last_login_at = ?, updated_at = ? WHERE id = ?",
				now, now, id,
			)
		}
		if err != nil {
			return OIDCSyncResult{}, err
		}

		affected, rowsErr := res.RowsAffected()
		if rowsErr != nil {
			return OIDCSyncResult{}, rowsErr
		}
		if affected != 1 {
			return OIDCSyncResult{}, sql.ErrNoRows
		}

		user, err = getUserByIDTx(ctx, tx, id)
		if err != nil {
			return OIDCSyncResult{}, err
		}
	}

	// Exclude OAuth callback query parameters from audit metadata.
	origin.Path, _, _ = strings.Cut(origin.Path, "?")

	auditRow, err := newMutationAuditLog(
		user.ID,
		"auth.oidc."+outcome,
		oidcCallbackPath,
		http.StatusOK,
		now,
		origin,
		oidcSyncAuditEvent{
			Outcome:      outcome,
			PreviousRole: previousRole,
			Role:         user.Role,
			Domain:       input.Domain,
		},
	)
	if err != nil {
		return OIDCSyncResult{}, err
	}

	if err = insertAuditLogTx(ctx, tx, auditRow); err != nil {
		return OIDCSyncResult{}, err
	}

	if err = tx.Commit(); err != nil {
		return OIDCSyncResult{}, err
	}

	return OIDCSyncResult{
		User:    user,
		Outcome: outcome,
	}, nil
}
