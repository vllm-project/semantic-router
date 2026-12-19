package auth

import (
	"context"
	"net/http"
	"strings"

	"github.com/google/uuid"
)

// BootstrapCreateAdmin atomically creates the initial admin and its audit record.
func (s *Store) BootstrapCreateAdmin(
	ctx context.Context,
	email, name, hash string,
	origin AuditOrigin,
) (*User, error) {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return nil, err
	}
	defer func() { _ = tx.Rollback() }()

	var count int
	err = tx.QueryRowContext(ctx, "SELECT COUNT(*) FROM users").Scan(&count)
	if err != nil {
		return nil, err
	}
	if count > 0 {
		return nil, ErrBootstrapClosed
	}

	id := uuid.NewString()
	email = strings.ToLower(email)
	name = defaultAdminName(name)
	createdAt := nowUnix()

	err = requireOneAffected(tx.ExecContext(ctx, `
		INSERT INTO users (
			id, email, name, password_hash, role, status, created_at, updated_at
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
		id, email, name, hash, RoleAdmin, defaultUserStatusActive, createdAt, createdAt,
	))
	if err != nil {
		return nil, err
	}

	auditRow, err := newMutationAuditLog(
		"",
		"user.bootstrap",
		"/api/auth/bootstrap/register",
		http.StatusOK,
		createdAt,
		origin,
		userBootstrapAuditEvent{
			TargetUserID: id,
			Role:         RoleAdmin,
		},
	)
	if err != nil {
		return nil, err
	}

	if err = insertAuditLogTx(ctx, tx, auditRow); err != nil {
		return nil, err
	}

	if err = tx.Commit(); err != nil {
		return nil, err
	}

	return &User{
		ID:        id,
		Email:     email,
		Name:      name,
		Role:      RoleAdmin,
		Status:    defaultUserStatusActive,
		CreatedAt: createdAt,
		UpdatedAt: createdAt,
	}, nil
}
