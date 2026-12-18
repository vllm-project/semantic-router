package auth

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/google/uuid"
	_ "github.com/mattn/go-sqlite3"
)

const (
	defaultUserStatusActive = "active"
	defaultPageSize         = 100
)

type Store struct {
	db *sql.DB
}

func NewStore(path string) (*Store, error) {
	dir := filepath.Dir(path)
	if dir != "." && dir != "" && dir != "/" {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return nil, fmt.Errorf("create auth db directory: %w", err)
		}
	}
	db, err := sql.Open("sqlite3", path)
	if err != nil {
		return nil, fmt.Errorf("open auth db: %w", err)
	}
	db.SetMaxOpenConns(1)
	db.SetConnMaxLifetime(time.Minute)

	if _, err := db.ExecContext(context.Background(), createUsersSchema); err != nil {
		_ = db.Close()
		return nil, fmt.Errorf("migrate schema: %w", err)
	}
	if err := migrateInvitationSchema(context.Background(), db); err != nil {
		_ = db.Close()
		return nil, fmt.Errorf("migrate invitation schema: %w", err)
	}

	store := &Store{db: db}
	if err := store.normalizeStoredRoles(); err != nil {
		_ = db.Close()
		return nil, err
	}
	if err := store.syncDefaultRolePermissions(); err != nil {
		_ = db.Close()
		return nil, err
	}
	if err := store.PruneInactiveSessions(context.Background(), time.Now()); err != nil {
		_ = db.Close()
		return nil, fmt.Errorf("prune auth sessions: %w", err)
	}

	return store, nil
}

func migrateInvitationSchema(ctx context.Context, db *sql.DB) error {
	rows, err := db.QueryContext(ctx, `PRAGMA table_info(dashboard_invitations)`)
	if err != nil {
		return err
	}
	columns := make(map[string]bool)
	for rows.Next() {
		var cid, notNull, primaryKey int
		var name, columnType string
		var defaultValue any
		if scanErr := rows.Scan(&cid, &name, &columnType, &notNull, &defaultValue, &primaryKey); scanErr != nil {
			_ = rows.Close()
			return scanErr
		}
		columns[name] = true
	}
	if closeErr := rows.Close(); closeErr != nil {
		return closeErr
	}

	additions := []struct {
		name string
		sql  string
	}{
		{name: "kind", sql: `ALTER TABLE dashboard_invitations ADD COLUMN kind TEXT NOT NULL DEFAULT 'personal'`},
		{name: "max_uses", sql: `ALTER TABLE dashboard_invitations ADD COLUMN max_uses INTEGER NOT NULL DEFAULT 1`},
		{name: "used_count", sql: `ALTER TABLE dashboard_invitations ADD COLUMN used_count INTEGER NOT NULL DEFAULT 0`},
	}
	for _, addition := range additions {
		if columns[addition.name] {
			continue
		}
		if _, execErr := db.ExecContext(ctx, addition.sql); execErr != nil {
			return execErr
		}
	}
	_, err = db.ExecContext(ctx, `UPDATE dashboard_invitations SET used_count=1 WHERE status=? AND used_count=0`, InvitationAccepted)
	return err
}

func (s *Store) Close() error {
	if s == nil || s.db == nil {
		return nil
	}
	return s.db.Close()
}

func (s *Store) CountUsers(ctx context.Context) (int, error) {
	var n int
	if err := s.db.QueryRowContext(ctx, `SELECT COUNT(*) FROM users`).Scan(&n); err != nil {
		return 0, err
	}
	return n, nil
}

func (s *Store) CreateUser(ctx context.Context, email, name, hash, role, status string) (*User, error) {
	if status == "" {
		status = defaultUserStatusActive
	}
	if role == "" {
		role = RoleRead
	}
	normalizedRole, err := normalizeRole(role)
	if err != nil {
		return nil, err
	}
	if normalizedRole != "" {
		role = normalizedRole
	}
	id := uuid.NewString()
	createdAt := nowUnix()
	_, err = s.db.ExecContext(ctx, `INSERT INTO users(id, email, name, password_hash, role, status, created_at, updated_at)
		VALUES(?,?,?,?,?,?,?,?)`, id, strings.ToLower(email), name, hash, role, status, createdAt, createdAt)
	if err != nil {
		return nil, err
	}
	return &User{ID: id, Email: strings.ToLower(email), Name: name, Role: role, Status: status, CreatedAt: createdAt, UpdatedAt: createdAt}, nil
}

func (s *Store) GetUserByEmail(ctx context.Context, email string) (id, emailOut, name, role, status string, createdAt, updatedAt int64, lastLogin *int64, hash string, err error) {
	row := s.db.QueryRowContext(
		ctx,
		`SELECT id, email, name, role, status, created_at, updated_at, last_login_at, password_hash FROM users WHERE email = ?`,
		strings.ToLower(email),
	)
	var last sql.NullInt64
	err = row.Scan(&id, &emailOut, &name, &role, &status, &createdAt, &updatedAt, &last, &hash)
	if err != nil {
		return id, emailOut, name, role, status, createdAt, updatedAt, lastLogin, hash, err
	}
	role = canonicalRole(role)
	if last.Valid {
		t := last.Int64
		lastLogin = &t
	}
	return id, emailOut, name, role, status, createdAt, updatedAt, lastLogin, hash, err
}

var (
	// ErrSelfUpdateForbidden indicates an attempted self-demotion or status change.
	ErrSelfUpdateForbidden = errors.New("cannot change your own role or status")

	// ErrSelfDeleteForbidden indicates an attempted deletion of the actor's account.
	ErrSelfDeleteForbidden = errors.New("cannot delete your own account")

	// ErrInvalidUserStatus indicates an unsupported account status.
	ErrInvalidUserStatus = errors.New("status must be active or inactive")
)

const (
	adminUsersAuditResource = "/api/admin/users/"

	getUserByIDQuery = `
		SELECT id, email, name, role, status, created_at, updated_at, last_login_at
		FROM users
		WHERE id = ?
	`
)

// UserUpdatePatch specifies the user fields to change.
// A nil field preserves its value from the transaction's current user record.
type UserUpdatePatch struct {
	Role   *string
	Status *string
}

func (s *Store) GetUserByID(ctx context.Context, userID string) (*User, error) {
	return scanUser(s.db.QueryRowContext(ctx, getUserByIDQuery, userID))
}

func getUserByIDTx(ctx context.Context, tx *sql.Tx, userID string) (*User, error) {
	return scanUser(tx.QueryRowContext(ctx, getUserByIDQuery, userID))
}

func updateUserRoleOrStatusTx(
	ctx context.Context,
	tx *sql.Tx,
	userID, role, status string,
	updatedAt int64,
) error {
	res, err := tx.ExecContext(ctx, `
		UPDATE users
		SET role = ?, status = ?, updated_at = ?
		WHERE id = ?
	`, role, status, updatedAt, userID)
	if err != nil {
		return err
	}

	affected, err := res.RowsAffected()
	if err != nil {
		return err
	}
	if affected == 0 {
		return sql.ErrNoRows
	}

	return nil
}

func deleteUserTx(ctx context.Context, tx *sql.Tx, userID string) error {
	res, err := tx.ExecContext(ctx, `DELETE FROM users WHERE id = ?`, userID)
	if err != nil {
		return err
	}

	affected, err := res.RowsAffected()
	if err != nil {
		return err
	}
	if affected == 0 {
		return sql.ErrNoRows
	}

	return nil
}

func normalizeUserUpdateRole(raw string) (string, error) {
	role := strings.TrimSpace(raw)
	if role == "" {
		return "", ErrInvalidRole
	}

	return normalizeRole(role)
}

func validUserUpdateStatus(status string) bool {
	return status == defaultUserStatusActive || status == "inactive"
}

func resolveUserRoleOrStatus(before *User, role, status string) (string, string, error) {
	if role == "" {
		role = before.Role
	}
	if status == "" {
		status = before.Status
	}

	nextRole, err := normalizeUserUpdateRole(role)
	if err != nil {
		return "", "", err
	}

	nextStatus := strings.TrimSpace(status)
	if !validUserUpdateStatus(nextStatus) {
		return "", "", ErrInvalidUserStatus
	}

	return nextRole, nextStatus, nil
}

func updateUserWithAuditTx(
	ctx context.Context,
	tx *sql.Tx,
	actorID string,
	before *User,
	nextRole, nextStatus string,
	origin AuditOrigin,
) (*User, error) {
	updatedAt := nowUnix()
	updateErr := updateUserRoleOrStatusTx(
		ctx,
		tx,
		before.ID,
		nextRole,
		nextStatus,
		updatedAt,
	)
	if updateErr != nil {
		return nil, updateErr
	}

	after, err := getUserByIDTx(ctx, tx, before.ID)
	if err != nil {
		return nil, err
	}

	logRow, err := newMutationAuditLog(
		actorID,
		"user.update",
		adminUsersAuditResource,
		http.StatusOK,
		updatedAt,
		origin,
		userUpdateAuditEvent{
			TargetUserID:   before.ID,
			PreviousRole:   before.Role,
			Role:           after.Role,
			PreviousStatus: before.Status,
			Status:         after.Status,
		},
	)
	if err != nil {
		return nil, err
	}

	if err = insertAuditLogTx(ctx, tx, logRow); err != nil {
		return nil, err
	}

	return after, nil
}

func deleteUserWithAuditTx(
	ctx context.Context,
	tx *sql.Tx,
	actorID string,
	target *User,
	origin AuditOrigin,
) error {
	deleteErr := deleteUserTx(ctx, tx, target.ID)
	if deleteErr != nil {
		return deleteErr
	}

	logRow, err := newMutationAuditLog(
		actorID,
		"user.delete",
		adminUsersAuditResource,
		http.StatusNoContent,
		nowUnix(),
		origin,
		userDeleteAuditEvent{
			TargetUserID:   target.ID,
			PreviousRole:   target.Role,
			PreviousStatus: target.Status,
		},
	)
	if err != nil {
		return err
	}

	return insertAuditLogTx(ctx, tx, logRow)
}

func requireOneAffected(result sql.Result, err error) error {
	if err != nil {
		return err
	}

	affected, rowsErr := result.RowsAffected()
	if rowsErr != nil {
		return rowsErr
	}
	if affected != 1 {
		return fmt.Errorf("expected 1 affected row, got %d", affected)
	}

	return nil
}

// UpdateUserRoleOrStatus updates a user's role or status without an actor
// permission check or an actor-attributed audit event.
func (s *Store) UpdateUserRoleOrStatus(
	ctx context.Context,
	userID, role, status string,
) (*User, error) {
	var after *User

	mutationErr := s.withAdminMutation(ctx, nil, func(tx *sql.Tx) error {
		before, err := getUserByIDTx(ctx, tx, userID)
		if err != nil {
			return err
		}

		if role == "" && status == "" {
			after = before
			return nil
		}

		nextRole, nextStatus, err := resolveUserRoleOrStatus(before, role, status)
		if err != nil {
			return err
		}

		err = updateUserRoleOrStatusTx(
			ctx,
			tx,
			userID,
			nextRole,
			nextStatus,
			nowUnix(),
		)
		if err != nil {
			return err
		}

		after, err = getUserByIDTx(ctx, tx, userID)
		return err
	})
	if mutationErr != nil {
		return nil, mutationErr
	}

	return after, nil
}

// UpdateUserRoleOrStatusAuthorized checks the actor's permissions and
// atomically commits the role or status update and its audit event.
func (s *Store) UpdateUserRoleOrStatusAuthorized(
	ctx context.Context,
	actor AuthContext,
	userID, role, status string,
) (*User, error) {
	var after *User

	mutationErr := s.withAdminMutation(ctx, &actor, func(tx *sql.Tx) error {
		before, err := getUserByIDTx(ctx, tx, userID)
		if err != nil {
			return err
		}

		nextRole, nextStatus, err := resolveUserRoleOrStatus(before, role, status)
		if err != nil {
			return err
		}

		after, err = updateUserWithAuditTx(
			ctx,
			tx,
			actor.UserID,
			before,
			nextRole,
			nextStatus,
			AuditOrigin{},
		)
		return err
	})
	if mutationErr != nil {
		return nil, mutationErr
	}

	return after, nil
}

// PatchUserAuthorized applies an administrator's partial user update and
// persists its audit event in the same transaction.
func (s *Store) PatchUserAuthorized(
	ctx context.Context,
	actor AuthContext,
	userID string,
	patch UserUpdatePatch,
	origin AuditOrigin,
) (*User, error) {
	if patch.Role != nil {
		role, roleErr := normalizeUserUpdateRole(*patch.Role)
		if roleErr != nil {
			return nil, roleErr
		}
		patch.Role = &role
	}

	if patch.Status != nil {
		status := strings.TrimSpace(*patch.Status)
		if !validUserUpdateStatus(status) {
			return nil, ErrInvalidUserStatus
		}
		patch.Status = &status
	}

	var after *User

	mutationErr := s.withAdminMutation(ctx, &actor, func(tx *sql.Tx) error {
		before, err := getUserByIDTx(ctx, tx, userID)
		if err != nil {
			return err
		}

		// Resolve omitted fields against the current transactional record.
		nextRole := before.Role
		if patch.Role != nil {
			nextRole = *patch.Role
		}

		nextStatus := before.Status
		if patch.Status != nil {
			nextStatus = *patch.Status
		}

		if userID == actor.UserID &&
			(nextRole != before.Role || nextStatus != before.Status) {
			return ErrSelfUpdateForbidden
		}

		err = validateRemainingUserManagersTx(ctx, tx, before, nextRole, nextStatus)
		if err != nil {
			return err
		}

		after, err = updateUserWithAuditTx(
			ctx,
			tx,
			actor.UserID,
			before,
			nextRole,
			nextStatus,
			origin,
		)
		return err
	})
	if mutationErr != nil {
		return nil, mutationErr
	}

	return after, nil
}

// DeleteUser deletes a user without an actor permission check or an
// actor-attributed audit event.
func (s *Store) DeleteUser(ctx context.Context, userID string) error {
	return s.withAdminMutation(ctx, nil, func(tx *sql.Tx) error {
		return deleteUserTx(ctx, tx, userID)
	})
}

// DeleteUserAuthorized checks the actor's permissions and atomically
// commits the user deletion and its audit event.
func (s *Store) DeleteUserAuthorized(
	ctx context.Context,
	actor AuthContext,
	userID string,
) error {
	return s.withAdminMutation(ctx, &actor, func(tx *sql.Tx) error {
		target, err := getUserByIDTx(ctx, tx, userID)
		if err != nil {
			return err
		}

		return deleteUserWithAuditTx(ctx, tx, actor.UserID, target, AuditOrigin{})
	})
}

// DeleteUserWithAudit validates an administrator's deletion request and
// persists the deletion and its audit event in the same transaction.
func (s *Store) DeleteUserWithAudit(
	ctx context.Context,
	actor AuthContext,
	userID string,
	origin AuditOrigin,
) error {
	return s.withAdminMutation(ctx, &actor, func(tx *sql.Tx) error {
		if userID == actor.UserID {
			return ErrSelfDeleteForbidden
		}

		target, err := getUserByIDTx(ctx, tx, userID)
		if err != nil {
			return err
		}

		err = validateRemainingUserManagersTx(ctx, tx, target, target.Role, "inactive")
		if err != nil {
			return err
		}

		return deleteUserWithAuditTx(ctx, tx, actor.UserID, target, origin)
	})
}

func (s *Store) UpdatePassword(ctx context.Context, userID, passwordHash string) error {
	return s.updatePassword(ctx, nil, userID, passwordHash)
}

func (s *Store) UpdatePasswordAuthorized(ctx context.Context, actor AuthContext, userID, passwordHash string) error {
	return s.updatePassword(ctx, &actor, userID, passwordHash)
}

func (s *Store) updatePassword(ctx context.Context, actor *AuthContext, userID, passwordHash string) error {
	return s.withAdminMutation(ctx, actor, func(tx *sql.Tx) error {
		res, err := tx.ExecContext(ctx, `UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?`, passwordHash, nowUnix(), userID)
		if err != nil {
			return err
		}
		affected, _ := res.RowsAffected()
		if affected == 0 {
			return sql.ErrNoRows
		}
		return nil
	})
}

func (s *Store) UpdateLoginTime(ctx context.Context, userID string) error {
	_, err := s.db.ExecContext(ctx, `UPDATE users SET last_login_at = ?, updated_at = ? WHERE id = ?`, nowUnix(), nowUnix(), userID)
	return err
}

func nowUnix() int64 { return time.Now().Unix() }
