package auth

import (
	"context"
	"database/sql"
	"fmt"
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

type userDB interface {
	authExecer
	QueryRowContext(context.Context, string, ...any) *sql.Row
}

func (s *Store) CreateUser(ctx context.Context, email, name, hash, role, status string) (*User, error) {
	return createUser(ctx, s.db, email, name, hash, role, status)
}

func createUser(ctx context.Context, q authExecer, email, name, hash, role, status string) (*User, error) {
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
	normalizedEmail := strings.ToLower(email)
	_, err = q.ExecContext(ctx, `INSERT INTO users(id, email, name, password_hash, role, status, created_at, updated_at)
		VALUES(?,?,?,?,?,?,?,?)`, id, normalizedEmail, name, hash, role, status, createdAt, createdAt)
	if err != nil {
		return nil, err
	}
	return &User{ID: id, Email: normalizedEmail, Name: name, Role: role, Status: status, CreatedAt: createdAt, UpdatedAt: createdAt}, nil
}

func (s *Store) BootstrapCreateAdmin(ctx context.Context, email, name, hash string, origin AuditOrigin) (*User, error) {
	var admin *User
	err := s.withTx(ctx, func(tx *sql.Tx) error {
		var exists bool
		if scanErr := tx.QueryRowContext(ctx, `SELECT EXISTS(SELECT 1 FROM users)`).Scan(&exists); scanErr != nil {
			return scanErr
		}
		if exists {
			return ErrBootstrapClosed
		}
		created, createErr := createUser(ctx, tx, email, name, hash, RoleAdmin, defaultUserStatusActive)
		if createErr != nil {
			return createErr
		}
		admin = created
		return auditTx(ctx, tx, origin, AuditLog{
			Action:   "user.bootstrap",
			Resource: "/api/auth/bootstrap/register",
		}, auditExtra{TargetUserID: created.ID})
	})
	if err != nil {
		return nil, err
	}
	return admin, nil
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

func (s *Store) GetUserByID(ctx context.Context, userID string) (*User, error) {
	return getUserByID(ctx, s.db, userID)
}

func getUserByID(ctx context.Context, q userDB, userID string) (*User, error) {
	row := q.QueryRowContext(ctx, `SELECT id, email, name, role, status, created_at, updated_at, last_login_at FROM users WHERE id = ?`, userID)
	return scanUser(row)
}

func (s *Store) UpdateUserRoleOrStatus(ctx context.Context, userID, role, status string) (*User, error) {
	return s.updateUserRoleOrStatus(ctx, nil, userID, role, status, AuditOrigin{})
}

func (s *Store) UpdateUserRoleOrStatusAuthorized(ctx context.Context, actor AuthContext, userID, role, status string, origin AuditOrigin) (*User, error) {
	return s.updateUserRoleOrStatus(ctx, &actor, userID, role, status, origin)
}

func (s *Store) updateUserRoleOrStatus(ctx context.Context, actor *AuthContext, userID, role, status string, origin AuditOrigin) (*User, error) {
	if role == "" && status == "" {
		return s.GetUserByID(ctx, userID)
	}

	if role != "" {
		normalizedRole, err := normalizeRole(role)
		if err != nil {
			return nil, err
		}
		role = normalizedRole
	}
	err := s.withAdminMutation(ctx, actor, func(tx *sql.Tx) error {
		if updateErr := updateUserRoleOrStatusTx(ctx, tx, userID, role, status); updateErr != nil {
			return updateErr
		}
		return auditAdminTx(ctx, tx, actor, origin, "user.update", "/api/admin/users/", auditExtra{
			TargetUserID: userID,
			Role:         role,
			Status:       status,
		})
	})
	if err != nil {
		return nil, err
	}
	return s.GetUserByID(ctx, userID)
}

func updateUserRoleOrStatusTx(ctx context.Context, tx *sql.Tx, userID, role, status string) error {
	updatedAt := nowUnix()
	var res sql.Result
	var writeErr error
	switch {
	case role != "" && status != "":
		res, writeErr = tx.ExecContext(ctx, `UPDATE users SET role = ?, status = ?, updated_at = ? WHERE id = ?`, role, status, updatedAt, userID)
	case role != "":
		res, writeErr = tx.ExecContext(ctx, `UPDATE users SET role = ?, updated_at = ? WHERE id = ?`, role, updatedAt, userID)
	default:
		res, writeErr = tx.ExecContext(ctx, `UPDATE users SET status = ?, updated_at = ? WHERE id = ?`, status, updatedAt, userID)
	}
	if writeErr != nil {
		return writeErr
	}
	affected, affectedErr := res.RowsAffected()
	if affectedErr != nil {
		return affectedErr
	}
	if affected == 0 {
		return sql.ErrNoRows
	}
	if status != "" && status != defaultUserStatusActive {
		return revokeUserSessionsTx(ctx, tx, userID, updatedAt)
	}
	return nil
}

func (s *Store) DeleteUser(ctx context.Context, userID string) error {
	return s.deleteUser(ctx, nil, userID, AuditOrigin{})
}

func (s *Store) DeleteUserAuthorized(ctx context.Context, actor AuthContext, userID string, origin AuditOrigin) error {
	return s.deleteUser(ctx, &actor, userID, origin)
}

func (s *Store) deleteUser(ctx context.Context, actor *AuthContext, userID string, origin AuditOrigin) error {
	return s.withAdminMutation(ctx, actor, func(tx *sql.Tx) error {
		if deleteErr := deleteUserTx(ctx, tx, userID); deleteErr != nil {
			return deleteErr
		}
		return auditAdminTx(ctx, tx, actor, origin, "user.delete", "/api/admin/users/", auditExtra{TargetUserID: userID})
	})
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
	return updateLoginTime(ctx, s.db, userID)
}

func updateLoginTime(ctx context.Context, q authExecer, userID string) error {
	now := nowUnix()
	_, err := q.ExecContext(ctx, `UPDATE users SET last_login_at = ?, updated_at = ? WHERE id = ?`, now, now, userID)
	return err
}

func nowUnix() int64 { return time.Now().Unix() }
